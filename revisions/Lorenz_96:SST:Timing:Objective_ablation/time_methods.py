"""R2.7 partial response: CPU forward/backward wall time, not time to accuracy.

Fixed noisy data and initial network; five independently fitted partitions at
each cell count. Frobenius, full and column OT share each partition. No optimizer steps.
The original revision functions/classes are loaded via AST without executing
its training script. Store its source hash for reproducibility.

Timed: five Euler network steps, loss (including matrix assembly and OT solve),
and backward. Excluded: simulation, sampling, K-means, reference matrix/cost
construction, warmups, gradient clearing, diagnostics, saving and plotting.
"""

from pathlib import Path
from datetime import datetime, timezone
import ast
import gc
import hashlib
import pickle
import platform
import time
import traceback
import warnings
import numpy as np
import scipy
from scipy.spatial import cKDTree
import sklearn
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits, threadpool_info
import torch
import torch.nn as nn
import ot


# Fixed problem, shared by EVERY method and repetition.
DATA_SEED = 100000
NETWORK_SEED = 100000
TRAJECTORY_LENGTH = 100000
BURN_IN = 10000
SAMPLE_SIZE = 500
NOISE_LEVEL = 0.5  # Original physical coordinates.
DT = 0.01
PREDICTION_STEPS = 5
SLOPE = 0.1
OT_GEOMETRY = "centroids"  # "centroids" or "kmeans" index distance.

# One measured pass per partition seed and method: five timings per category.
CELL_COUNTS = [25,50,75]
MATRIX_METHODS = ["frobenius", "column_ot", "full_ot"]
PARTITION_SEEDS = [100000, 100001, 100002, 100003, 100004]
WARMUP_PASSES = 1  # Untimed, per configuration; no weights are updated.
CPU_THREADS = 1  # Controls PyTorch and BLAS/OpenMP; report with the results.
ORDER_SEED = 42  # Randomize matrix-method order within each paired partition.
MAX_FULL_COST_GIB = 2.0  # Guard for cost alone; plan and solver need extra memory.
OUTPUT_PICKLE = "time_methods_results/forward_backward_timing.pkl"


def save_checkpoint(path, study):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(study, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def load_pipeline(path):
    source = path.read_text()
    tree = ast.parse(source)
    names = {"Lorenz", "traj", "decay", "w", "Ulam", "build_ot_costs",
             "ColumnOTLoss", "W2Loss", "matching_loss"}
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
             and node.name in names]
    if {node.name for node in nodes} != names:
        raise RuntimeError("Baseline function layout changed; review benchmark compatibility.")
    network = next(node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "net1" for t in node.targets))
    env = dict(np=np, torch=torch, nn=nn, ot=ot, relu=nn.ReLU(),
               start=np.array([0., 1., 1.05]), dt=DT, slope=SLOPE,
               OT_GEOMETRY=OT_GEOMETRY)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    torch.manual_seed(NETWORK_SEED)
    exec(compile(ast.Module(body=[network], type_ignores=[]), str(path), "exec"), env)
    return env, hashlib.sha256(source.encode()).hexdigest()


def pass_once(env):
    model = env["net1"]
    model.zero_grad(set_to_none=True)  # Not part of timed work.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        started = time.perf_counter()
        predicted = env["randpts"]
        for _ in range(PREDICTION_STEPS):
            predicted = predicted + DT * model(predicted)
        loss = env["matching_loss"](predicted)
        loss.backward()
        elapsed = time.perf_counter() - started
    # Reject an invalid/incomplete OT solve, rather than report it as a fast pass.
    if caught:
        raise RuntimeError("Pass emitted warnings: " + "; ".join(str(w.message) for w in caught))
    if not torch.isfinite(loss).item() or any(
        p.grad is None or not torch.isfinite(p.grad).all().item() for p in model.parameters()
    ):
        raise FloatingPointError("Nonfinite loss or gradients in benchmark pass.")
    return elapsed, float(loss.detach())


def measure(env, method, cells, seed):
    record = {"method": method, "n_cells": cells, "partition_seed": seed}
    env["MATCHING_LOSS"] = method
    try:
        for _ in range(WARMUP_PASSES):
            pass_once(env)
        seconds, loss = pass_once(env)
        record.update(status="completed", seconds=seconds, loss=loss)
        print(f"[timing] {method}, cells={cells}, seed={seed}: {seconds:.6f} s", flush=True)
    except Exception:
        record.update(status="failed", error=traceback.format_exc())
        print(record["error"], flush=True)
    return record


def main():
    if (not PARTITION_SEEDS or len(set(PARTITION_SEEDS)) != len(PARTITION_SEEDS)
            or not CELL_COUNTS or len(set(CELL_COUNTS)) != len(CELL_COUNTS)
            or any(not isinstance(n, int) or not 1 <= n <= SAMPLE_SIZE for n in CELL_COUNTS)):
        raise ValueError("Use distinct partition seeds and valid distinct cell counts.")
    if not 0 <= BURN_IN < TRAJECTORY_LENGTH - PREDICTION_STEPS or not 1 <= SAMPLE_SIZE <= TRAJECTORY_LENGTH - BURN_IN - PREDICTION_STEPS:
        raise ValueError("Invalid trajectory, burn-in, prediction lag or sample size.")
    if CPU_THREADS < 1 or WARMUP_PASSES < 0 or OT_GEOMETRY not in {"centroids", "kmeans"}:
        raise ValueError("Invalid thread, warmup or geometry setting.")
    directory = Path(__file__).resolve().parent
    output = directory / OUTPUT_PICKLE
    torch.set_num_threads(CPU_THREADS)
    with threadpool_limits(limits=CPU_THREADS):
        env, source_hash = load_pipeline(directory / "Lorenz_63_matrix_matching.py")
        initial_weights = {k: v.detach().clone() for k, v in env["net1"].state_dict().items()}
        rng = np.random.RandomState(DATA_SEED)
        trajectory = env["traj"](TRAJECTORY_LENGTH)
        trajectory += rng.normal(0, NOISE_LEVEL, trajectory.shape)
        trajectory = trajectory[BURN_IN:]
        indices = rng.choice(len(trajectory) - PREDICTION_STEPS, SAMPLE_SIZE, replace=False)
        points = torch.tensor(trajectory[indices], dtype=torch.float32)
        future = torch.tensor(trajectory[indices + PREDICTION_STEPS], dtype=torch.float32)
        scale = points.abs().max()
        env.update(randpts=points / scale, Trandpts=future / scale)
        env["net1"].train()
        config = {name: globals()[name] for name in (
            "DATA_SEED", "NETWORK_SEED", "TRAJECTORY_LENGTH", "BURN_IN", "SAMPLE_SIZE",
            "NOISE_LEVEL", "DT", "PREDICTION_STEPS", "SLOPE", "OT_GEOMETRY",
            "CELL_COUNTS", "MATRIX_METHODS", "PARTITION_SEEDS", "WARMUP_PASSES", "CPU_THREADS", "ORDER_SEED")}
        study = {"config": config, "baseline_sha256": source_hash, "runs": [], "partitions": [],
                 "created_utc": datetime.now(timezone.utc).isoformat(),
                 "environment": {"platform": platform.platform(), "processor": platform.processor(),
                                 "python": platform.python_version(), "torch": torch.__version__,
                                 "numpy": np.__version__, "scipy": scipy.__version__,
                                 "sklearn": sklearn.__version__, "POT": ot.__version__,
                                 "threadpools": threadpool_info(), "device": "cpu"},
                 "sample_indices": indices, "training_points": env["randpts"].numpy().copy(),
                 "future_points": env["Trandpts"].numpy().copy(), "normalization_scale": float(scale),
                 "network_state": {k: v.numpy().copy() for k, v in initial_weights.items()},
                 "timing_scope": "Network Euler rollout + matching loss + backward; no optimizer update or setup."}
        save_checkpoint(output, study)
        order_rng = np.random.default_rng(ORDER_SEED)
        for seed in PARTITION_SEEDS:
            # Pointwise does not use a partition, so it appears once per repeat.
            study["runs"].append(measure(env, "pointwise", None, seed))
            save_checkpoint(output, study)
            for cells in order_rng.permutation(CELL_COUNTS):
                cells = int(cells)
                print(f"[setup] fitting {cells} cells, partition seed={seed} (untimed)", flush=True)
                try:
                    centers = MiniBatchKMeans(n_clusters=cells, random_state=seed).fit(
                        env["randpts"].numpy()).cluster_centers_
                    env.update(subset_size=cells, Voronoi_centers=torch.tensor(centers), tree=cKDTree(centers))
                    observed = env["Ulam"](env["randpts"], env["Trandpts"])
                    if not torch.isfinite(observed).all().item():
                        raise ValueError("Undefined reference matrix: empty cell or uncovered observed point.")
                    env["U_true_np"] = observed.numpy().copy()
                    env["U_true"] = observed
                    locations = centers if OT_GEOMETRY == "centroids" else np.arange(cells)[:, None]
                    env["CELL_OT_COST"] = ot.dist(locations, locations, metric="sqeuclidean")
                    counts = np.bincount(env["tree"].query(env["randpts"].numpy())[1], minlength=cells)
                    study["partitions"].append({"seed": seed, "n_cells": cells, "centers": centers,
                                                "source_counts": counts})
                except Exception:
                    error = traceback.format_exc()
                    print(error, flush=True)
                    for method in MATRIX_METHODS:
                        study["runs"].append(dict(method=method, n_cells=cells, partition_seed=seed,
                                                  status="failed", error=error))
                    save_checkpoint(output, study)
                    continue
                for method in order_rng.permutation(MATRIX_METHODS):
                    method = str(method)
                    if method == "full_ot":
                        try:
                            gib = cells**4 * 8 / 1024**3
                            print(f"[setup] full OT float64 cost alone: {gib:.3f} GiB; "
                                  "transport plan and solver require additional memory", flush=True)
                            if gib > MAX_FULL_COST_GIB:
                                raise MemoryError("Cost exceeds MAX_FULL_COST_GIB; increase only if memory permits.")
                            _, env["FULL_OT_COST"] = env["build_ot_costs"]()
                        except Exception:
                            study["runs"].append(dict(method=method, n_cells=cells, partition_seed=seed,
                                                      status="failed", error=traceback.format_exc()))
                            save_checkpoint(output, study)
                            continue
                    study["runs"].append(measure(env, method, cells, seed))
                    save_checkpoint(output, study)
                    env.pop("FULL_OT_COST", None)
                    gc.collect()
        assert all(torch.equal(v, initial_weights[k]) for k, v in env["net1"].state_dict().items())
        study["weights_unchanged"] = True
        study["summary"] = []
        for method, cells in [("pointwise", None)] + [(m, c) for m in MATRIX_METHODS for c in CELL_COUNTS]:
            values = [r["seconds"] for r in study["runs"] if r["method"] == method and r["n_cells"] == cells and r["status"] == "completed"]
            mean = float(np.mean(values)) if values else float("nan")
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
            study["summary"].append(dict(method=method, n_cells=cells, n=len(values), mean_seconds=mean, sd_seconds=sd))
            print(f"[summary] {method}, cells={cells}: {len(values)}/{len(PARTITION_SEEDS)} passes; {mean:.6g} ± {sd:.6g} s")
        save_checkpoint(output, study)
        print(f"[done] Saved {output}. These timings do not measure time to convergence.")


if __name__ == "__main__":
    main()
