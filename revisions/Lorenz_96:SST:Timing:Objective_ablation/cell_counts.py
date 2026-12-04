"""R2.4: equal-size uniform and K-means hard Ulam meshes for L63/L96.

Rows represent source cells. Empty source rows are undefined (NaN) and
excluded from probability histograms. Empty cells remain in count histograms.
Saves data for plot_cell_counts.py.
"""

import time
import pickle
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans


# Simulation parameters: Euler integration, raw physical coordinates.
DT = 0.01
TRAJECTORY_LENGTH = int(2e5)
BURN_IN = 0
TRANSITION_LAG_STEPS = 1
PROGRESS_EVERY = 100_000
L63_SIGMA, L63_RHO, L63_BETA = 10.0, 28.0, 8.0 / 3.0
L63_INITIAL_STATE = np.array([0.0, 1.0, 1.05])
L96_DIMENSION = 5
L96_FORCING = 8.0
L96_INITIAL_STATE = np.array([8.01, 8.0, 8.0, 8.0, 8.0])

# K-means automatically uses exactly the uniform grid's total cell count.
# Equal bin counts per coordinate avoid privileging particular coordinates.
L63_UNIFORM_BINS = (4,4,4)  # 64 cells for BOTH meshes.
L96_UNIFORM_BINS = (3,3, 3, 3, 3)  # 243 cells for BOTH meshes.
RANDOM_SEED = 42
KMEANS_N_INIT = 10
KMEANS_MAX_ITER = 300
# None: bounding box of retained data. Otherwise (lower, upper) vectors.
L63_UNIFORM_BOUNDS = None
L96_UNIFORM_BOUNDS = None
MAX_MATRIX_ENTRIES = 10_000_000

OUTPUT_PICKLE = "cell_counts_results/ulam_statistics.pkl"


def vector_field(state, system):
    if system == "Lorenz-63":
        x, y, z = state
        return np.array([L63_SIGMA * (y - x), x * (L63_RHO - z) - y,
                         x * y - L63_BETA * z])
    return ((np.roll(state, -1) - np.roll(state, 2)) * np.roll(state, 1)
            - state + L96_FORCING)


def simulate(system, initial_state):
    trajectory = np.empty((TRAJECTORY_LENGTH, len(initial_state)))
    trajectory[0] = initial_state
    for step in range(1, TRAJECTORY_LENGTH):
        previous = trajectory[step - 1]
        trajectory[step] = previous + DT * vector_field(previous, system)
        if step % PROGRESS_EVERY == 0:
            print(f"[{system}] Euler states: {step:,}/{TRAJECTORY_LENGTH:,}", flush=True)
    if not np.isfinite(trajectory).all():
        raise ValueError(f"{system} simulation diverged; check dt and parameters.")
    return trajectory[BURN_IN:]


def uniform_partition(points, bins, bounds):
    bins = np.asarray(bins, dtype=int)
    lower, upper = (points.min(axis=0), points.max(axis=0)) if bounds is None else bounds
    lower, upper = np.asarray(lower), np.asarray(upper)
    if np.any(upper <= lower) or np.any(points < lower) or np.any(points > upper):
        raise ValueError("Uniform bounds must have positive width and contain the data.")
    indices = np.floor((points - lower) / (upper - lower) * bins).astype(int)
    indices = np.minimum(indices, bins - 1)  # Include the bounding-box maximum.
    return np.ravel_multi_index(indices.T, tuple(bins))


def construct_ulam(labels, n_cells, lag):
    counts = np.bincount(labels[:-lag] * n_cells + labels[lag:],
                         minlength=n_cells**2).reshape(n_cells, n_cells)
    source_counts = counts.sum(axis=1)
    matrix = np.full(counts.shape, np.nan, dtype=float)
    np.divide(counts, source_counts[:, None], out=matrix,
              where=source_counts[:, None] > 0)
    if not np.allclose(matrix[source_counts > 0].sum(axis=1), 1.0):
        raise RuntimeError("Ulam row normalization failed.")
    return {"matrix": matrix, "counts": source_counts}


def describe(system, name, result):
    counts = result["counts"]
    p = result["matrix"][np.isfinite(result["matrix"])]
    print(f"[{system}, {name}] cells={len(counts)}, empty={(counts == 0).sum()}, "
          f"counts min/max={counts.min()}/{counts.max()}, mean={counts.mean():.1f}, "
          f"CV={counts.std()/counts.mean():.3f}")
    print("  Source counts:", counts.tolist())
    print(f"  Defined entries={len(p)}, zeros={(p == 0).sum()}, "
          f"entries near 1/2 (±0.05)={(np.abs(p - 0.5) <= 0.05).sum()}, "
          f"max p(1-p)={np.max(p*(1-p)):.5f}")


def study(system, initial_state, uniform_bins, bounds):
    n_cells = int(np.prod(uniform_bins))
    print(f"\n[{system}] Simulating {TRAJECTORY_LENGTH:,} states; burn-in={BURN_IN:,}.", flush=True)
    points = simulate(system, initial_state)
    print(f"[{system}] BOTH meshes use {n_cells} cells; fitting K-means "
          f"on {len(points):,} points.", flush=True)
    started = time.perf_counter()
    model = KMeans(n_clusters=n_cells, n_init=KMEANS_N_INIT,
                   max_iter=KMEANS_MAX_ITER, random_state=RANDOM_SEED)
    labels = model.fit_predict(points)
    print(f"[{system}] K-means finished in {time.perf_counter()-started:.1f}s.", flush=True)
    kmeans = construct_ulam(labels, n_cells, TRANSITION_LAG_STEPS)
    uniform = construct_ulam(uniform_partition(points, uniform_bins, bounds),
                             n_cells, TRANSITION_LAG_STEPS)
    describe(system, "uniform", uniform)
    describe(system, "K-means", kmeans)
    return {"system": system, "points": points, "centers": model.cluster_centers_,
            "uniform": uniform, "kmeans": kmeans, "n_cells": n_cells}


def main():
    if TRANSITION_LAG_STEPS < 1 or PROGRESS_EVERY < 1:
        raise ValueError("Transition lag and progress interval must be positive.")
    if not 0 <= BURN_IN < TRAJECTORY_LENGTH - TRANSITION_LAG_STEPS:
        raise ValueError("Burn-in must leave enough states for the transition lag.")
    settings = (("Lorenz-63", L63_INITIAL_STATE, L63_UNIFORM_BINS, L63_UNIFORM_BOUNDS),
                ("Lorenz-96 (d=5)", L96_INITIAL_STATE, L96_UNIFORM_BINS, L96_UNIFORM_BOUNDS))
    if L96_DIMENSION != len(L96_INITIAL_STATE):
        raise ValueError("L96 dimension and initial state must agree.")
    for _, initial, bins, _ in settings:
        if len(bins) != len(initial) or any(int(b) != b or b < 1 for b in bins):
            raise ValueError("Specify a positive integer bin count for each coordinate.")
        cells = int(np.prod(bins))
        if not 1 < cells <= TRAJECTORY_LENGTH - BURN_IN:
            raise ValueError("Each mesh needs at least two cells and enough data points.")
        if cells**2 > MAX_MATRIX_ENTRIES:
            raise ValueError("Mesh too large for a dense matrix; reduce uniform bins.")
    results = [study(*setting) for setting in settings]
    saved = {"config": {name: value for name, value in globals().items()
                         if name.isupper()}, "results": results}
    path = Path(OUTPUT_PICKLE)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pkl.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(saved, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)
    print(f"Saved computation data to {path}", flush=True)


if __name__ == "__main__":
    main()
