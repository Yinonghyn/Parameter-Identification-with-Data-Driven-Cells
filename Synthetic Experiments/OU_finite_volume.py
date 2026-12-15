"""Benchmark uniform-grid finite-volume stationary measures of Langevin dynamics.

Run: python OU_finite_volume.py [--no-plots]
For inline figures in IPython/Jupyter, use %matplotlib inline and then
%run lorenz96_finite_volume.py in the same kernel.
Adapted from RHS_Matrix2 and FWD in the upstream example.ipynb:
https://github.com/jrbotvinick/Learning-Dynamics-on-Invariant-Measures/blob/9fbd5bfd6007e2958d711f1542cc1e7cea252fe9/example.ipynb

The stochastic model is dX = -(X - MEAN) dt + sqrt(2D) dW, with independent
Brownian forcing in each coordinate. Its whole-space invariant law is
N(MEAN * ones(d), D * I); the defaults give the standard Gaussian in 2D and 3D.
The finite domain has reflecting walls, so its continuum invariant density is
the Gaussian conditioned on that box. The upwind finite-volume cell masses
approximate this density. Teleportation is disabled by default; enabling it
changes the invariant law by adding uniform resets per Markov step.
The stationary cell masses include boundary cells. The upstream fitting objective separately
masks boundary cells after its solve. Its provisional dt cancels in the
stability rescaling and hence does not appear here.
"""

import argparse
import csv
import multiprocessing as mp
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from threadpoolctl import threadpool_limits

# Experiment settings. Use the same resolutions across dimensions to compare
# the cost of adding a dimension at fixed grid spacing.
DIMENSIONS = (2, 3)
CELLS_PER_AXIS = (20,30,40)
DOMAIN = (-5.0, 5.0)      # Reflecting outer faces; five standard deviations by default.
MEAN = 0.0               # Equilibrium mean in every coordinate.
DIFFUSION = 1.0          # D in D * Laplacian(rho); invariant covariance is D * I.
TELEPORTATION = 0.0      # Keep zero for the Gaussian invariant density.
CFL_FRACTION = 0.5         # Upstream uses half the largest admissible step.
REPEATS = 5                # Fresh process per trial; sample SD uses ddof=1.
SOLVER_THREADS = 1
MAKE_PLOTS = True          # --no-plots also disables figure creation.
PRINT_CELL_MASSES = False  # Also print every grid edge and cell probability.
SAVE_OUTPUTS = False       # Optionally write CSV, NPZ, and figures as well.
OUTPUT_DIR = Path(__file__).resolve().parent / "langevin_finite_volume_results"
FIGURE_DPI = 300
COLORMAP = "viridis"


def assemble_generator(dim, centers, edges, spacing):
    """Column generator Q for cell mass. Only interior faces exchange mass."""
    shape = (len(centers),) * dim
    ids = np.arange(np.prod(shape)).reshape(shape)
    rows, columns, rates = [], [], []
    for axis in range(dim):
        coordinates = [centers] * dim
        coordinates[axis] = edges[1:-1]
        x = np.meshgrid(*coordinates, indexing="ij", sparse=True)
        velocity = MEAN - x[axis]
        left = np.take(ids, np.arange(len(centers) - 1), axis=axis)
        right = np.take(ids, np.arange(1, len(centers)), axis=axis)
        forward = np.maximum(velocity, 0) / spacing + DIFFUSION / spacing**2
        backward = np.maximum(-velocity, 0) / spacing + DIFFUSION / spacing**2
        rows.extend((right.ravel(), left.ravel()))
        columns.extend((left.ravel(), right.ravel()))
        rates.extend(np.broadcast_to(rate, left.shape).ravel() for rate in (forward, backward))
    jumps = sparse.coo_matrix((np.concatenate(rates), (np.concatenate(rows), np.concatenate(columns))),
                              shape=(ids.size, ids.size)).tocsc()
    return jumps - sparse.diags(np.asarray(jumps.sum(axis=0)).ravel(), format="csc")


def solve_case(case):
    dim, n = case
    with threadpool_limits(limits=SOLVER_THREADS):
        start = perf_counter()
        edges = np.linspace(*DOMAIN, n + 1)
        centers = (edges[:-1] + edges[1:]) / 2
        generator = assemble_generator(dim, centers, edges, edges[1] - edges[0])
        cells = n**dim
        dt = CFL_FRACTION / (-generator.diagonal()).max()
        # Equivalent to [I - (1-alpha) M] p = alpha * uniform,
        # where M = I + dt * Q. No dense teleportation matrix is needed.
        system = (TELEPORTATION * sparse.eye(cells, format="csc")
                  - (1 - TELEPORTATION) * dt * generator)
        rhs = np.full(cells, TELEPORTATION / cells)
        if TELEPORTATION > 0:
            mass = spsolve(system, rhs, use_umfpack=False)
        else:
            # Positive diffusion gives a unique stationary law. Fix its scale
            # at the cell closest to the deterministic equilibrium, then normalize.
            center_index = np.argmin(abs(centers - MEAN))
            anchor = np.ravel_multi_index((center_index,) * dim, (n,) * dim)
            keep = np.arange(cells) != anchor
            mass = np.ones(cells)
            mass[keep] = spsolve(system[keep][:, keep], -system[:, anchor].toarray().ravel()[keep],
                                 use_umfpack=False)
            mass /= mass.sum()
        elapsed = perf_counter() - start
        # Fresh worker peak includes Python/SciPy and native sparse LU workspace.
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports KiB. One MB is 1,000,000 bytes.
        peak_bytes = peak if sys.platform == "darwin" else peak * 1024
        peak_mb = peak_bytes / 1_000_000

    if (not np.isfinite(mass).all() or abs(mass.sum() - 1) > 1e-6 or mass.min() < -1e-12):
        raise ArithmeticError(f"Invalid stationary mass for d={dim}, n={n}")
    mass = np.maximum(mass, 0)
    mass /= mass.sum()
    residual = np.linalg.norm(system @ mass - rhs, ord=1)
    if residual > 1e-10:
        raise ArithmeticError(f"Stationarity residual {residual:g} for d={dim}, n={n}")
    return mass.reshape((n,) * dim), elapsed, peak_mb, residual, dt


def plot_measures(measures):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(DIMENSIONS), len(CELLS_PER_AXIS), squeeze=False,
                             figsize=(2.4 * len(CELLS_PER_AXIS) + 1, 2.7 * len(DIMENSIONS)),
                             layout="constrained", sharex=True, sharey=True)
    for dim, row in zip(DIMENSIONS, axes):
        densities = []
        for n in CELLS_PER_AXIS:
            mass = measures[dim, n]
            h = (DOMAIN[1] - DOMAIN[0]) / n
            # Integrate the entire third axis to keep mass one in both displays.
            densities.append((mass if dim == 2 else mass.sum(axis=2)) / h**2)
        vmax = max(density.max() for density in densities)
        for ax, n, density in zip(row, CELLS_PER_AXIS, densities):
            image = ax.imshow(density.T, origin="lower", extent=(*DOMAIN, *DOMAIN),
                              interpolation="nearest", cmap=COLORMAP, vmin=0, vmax=vmax)
            ax.set_title(f"{n}$^{dim}$ cells")
            ax.set_xlabel("$x_1$")
            ax.label_outer()
        row[0].set_ylabel(f"{dim}D\n$x_2$")
        fig.colorbar(image, ax=list(row), shrink=0.78,
                     label="Density" if dim == 2 else "Marginal density")
    fig.suptitle(f"Langevin stationary densities ($D={DIFFUSION:g}$)")
    if SAVE_OUTPUTS:
        for extension in ("pdf", "png"):
            fig.savefig(OUTPUT_DIR / f"stationary_measures.{extension}", dpi=FIGURE_DPI)
    plt.show()
    plt.close(fig)


def plot_cost(rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained", sharex=True)
    metrics = [
        ("mean_seconds", "sd_seconds", "Assembly and solve (s)"),
        ("mean_peak_process_mb", "sd_peak_process_mb", "Peak process memory (MB)"),
    ]
    for ax, (key, sd_key, ylabel) in zip(axes, metrics):
        for dim in DIMENSIONS:
            cases = sorted((r for r in rows if r["dimension"] == dim), key=lambda r: r["cells_per_axis"])
            ax.errorbar([r["cells_per_axis"] for r in cases], [r[key] for r in cases],
                        yerr=[r[sd_key] for r in cases] if REPEATS > 1 else None, capsize=3,
                        marker="o" if dim == 2 else "s", label=f"{dim}D")
        ax.set_xticks(CELLS_PER_AXIS)
        ax.set_xlabel("Cells per axis")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False, title="Mean ± SD" if REPEATS > 1 else None)
    axes[1].set_ylim(bottom=0)
    if SAVE_OUTPUTS:
        for extension in ("pdf", "png"):
            fig.savefig(OUTPUT_DIR / f"benchmark.{extension}", dpi=FIGURE_DPI)
    plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plots", action="store_true", help="Skip all plotting.")
    args = parser.parse_args()
    if (not DIMENSIONS or not set(DIMENSIONS) <= {2, 3} or not CELLS_PER_AXIS
            or any(not isinstance(n, int) or n < 2 for n in CELLS_PER_AXIS)
            or not np.isfinite([*DOMAIN, MEAN, DIFFUSION]).all()
            or DOMAIN[0] >= DOMAIN[1] or DIFFUSION <= 0 or not 0 <= TELEPORTATION < 1
            or not 0 < CFL_FRACTION <= 1 or REPEATS < 1 or SOLVER_THREADS < 1):
        raise ValueError("Check the grid, PDE, regularization, and benchmark settings above.")
    if SAVE_OUTPUTS:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, measures = [], {}
    jobs = [(dim, n) for dim in DIMENSIONS for n in CELLS_PER_AXIS]
    print(f"Langevin (Ornstein-Uhlenbeck)  mean={MEAN:g}  domain={DOMAIN}  D={DIFFUSION:g}  "
          f"noise amplitude={np.sqrt(2 * DIFFUSION):g}  teleportation={TELEPORTATION:g}  "
          f"CFL={CFL_FRACTION:g}\nMean ± sample SD across {REPEATS} trial(s), "
          f"{SOLVER_THREADS} solver thread(s). Memory is peak process RSS.")
    print("Reflecting boundaries: Gaussian invariant density conditioned on the domain"
          if TELEPORTATION == 0 else "Uniform resets modify the Gaussian invariant density.")
    print(f"{'d':>2} {'cells/axis':>10} {'cells':>8} {'time (s)':>23} {'peak (MB)':>18} "
          f"{'Markov step':>12} {'total mass':>12} {'min mass':>12} {'L1 residual':>12}")
    # Small timing cases would otherwise inherit memory from earlier, larger solves.
    with mp.get_context("spawn").Pool(processes=1, maxtasksperchild=1) as pool:
        for dim, n in jobs:
            times, peaks = [], []
            for _ in range(REPEATS):
                mass, seconds, peak, residual, dt = pool.apply(solve_case, ((dim, n),))
                times.append(seconds)
                peaks.append(peak)
            measures[dim, n] = mass
            row = {
                "dimension": dim, "cells_per_axis": n, "cells": n**dim,
                "mean_seconds": float(np.mean(times)),
                "sd_seconds": float(np.std(times, ddof=1)) if REPEATS > 1 else None,
                "mean_peak_process_mb": float(np.mean(peaks)),
                "sd_peak_process_mb": float(np.std(peaks, ddof=1)) if REPEATS > 1 else None,
                "repeats": REPEATS, "solver_threads": SOLVER_THREADS,
                "lower": DOMAIN[0], "upper": DOMAIN[1], "mean": MEAN, "diffusion": DIFFUSION,
                "noise_amplitude": np.sqrt(2 * DIFFUSION), "teleportation": TELEPORTATION,
                "cfl_fraction": CFL_FRACTION, "markov_step": dt, "stationary_residual_l1": residual,
            }
            rows.append(row)
            time_summary = f"{row['mean_seconds']:.6f}"
            peak_summary = f"{row['mean_peak_process_mb']:.1f}"
            if REPEATS > 1:
                time_summary += f" ± {row['sd_seconds']:.6f}"
                peak_summary += f" ± {row['sd_peak_process_mb']:.1f}"
            print(f"{dim:2d} {n:10d} {n**dim:8d} {time_summary:>23} "
                  f"{peak_summary:>18} {dt:12.5g} {mass.sum():12.9f} "
                  f"{mass.min():12.3e} {residual:12.3e}", flush=True)
    edges = {f"edges_n{n}": np.linspace(*DOMAIN, n + 1) for n in CELLS_PER_AXIS}
    if PRINT_CELL_MASSES:
        with np.printoptions(threshold=sys.maxsize):
            for name, values in edges.items():
                print(name, values)
            for (dim, n), mass in measures.items():
                print(f"Cell masses (d={dim}, {n} cells per axis)\n{mass}")
    if SAVE_OUTPUTS:
        with (OUTPUT_DIR / "benchmark.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(OUTPUT_DIR / "cell_masses.npz", **edges,
                            **{f"mass_d{dim}_n{n}": mass for (dim, n), mass in measures.items()})
    if MAKE_PLOTS and not args.no_plots:
        plot_measures(measures)
        plot_cost(rows)


if __name__ == "__main__":
    main()
