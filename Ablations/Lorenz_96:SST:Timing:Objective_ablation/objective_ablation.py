"""Paired noise/seed sweep over OT geometries, Frobenius, and pointwise losses.

Uses smooth weights r(d) = log(1 + exp(-SLOPE*d)), normalized per point.
Run this script first, then plot_objective_ablation.py. Each run reuses the
Lorenz_63_matrix_matching.py pipeline. A checkpoint is written after every
run. Every invocation starts fresh and overwrites OUTPUT_PICKLE.
"""

from pathlib import Path
from datetime import datetime, timezone
import gc
import pickle
import runpy
import traceback


# Study settings. Both schemes receive identical seeds at each noise level.
NOISE_LEVELS = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2.0]
TRAINING_SEEDS = [100000, 100001, 100002, 100003, 100004]
OT_GEOMETRIES = ["centroids", "kmeans"]
MATCHING_LOSSES = ["full_ot", "column_ot", "frobenius", "pointwise"]
# Only OT losses sweep geometry; the other losses have no OT ground cost.
WEIGHT_FUNCTION = "softplus"
SLOPE = 0.5  # Inverse smoothing width (epsilon = 1/SLOPE = 2).
STOPPING_CRITERION = "tol"  # "steps" or "tol".
N_ITERS = 50000
LOSS_TOL = 0.05
STOPPING_CHECK_EVERY = 500
TRAJECTORY_LENGTH = 100000
SAMPLE_SIZE = 1000
N_CELLS = 20
DT = 0.01
PREDICTION_STEPS = 5
EVALUATION_TRAJECTORY_LENGTH = 20000
W2_SAMPLE_SIZE = 5000
W2_SAMPLING_SEED = 42
W2_NUM_ITER_MAX = 1000000
PRINT_EVERY = 100
OUTPUT_PICKLE = "objective_ablation_results/matching_loss_noise_sweep2.pkl"


def save_checkpoint(path, study):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(study, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def main():
    directory = Path(__file__).resolve().parent
    output_path = directory / OUTPUT_PICKLE
    baseline_path = directory / "Lorenz_63_matrix_matching.py"
    if len(set(NOISE_LEVELS)) != len(NOISE_LEVELS) or any(x < 0 for x in NOISE_LEVELS):
        raise ValueError("Noise levels must be distinct and nonnegative.")
    if len(set(TRAINING_SEEDS)) != len(TRAINING_SEEDS):
        raise ValueError("Training seeds must be distinct.")
    if not MATCHING_LOSSES or len(set(MATCHING_LOSSES)) != len(MATCHING_LOSSES) or not set(MATCHING_LOSSES) <= {"full_ot", "column_ot", "frobenius", "pointwise"}:
        raise ValueError("MATCHING_LOSSES must contain distinct supported losses.")
    if not OT_GEOMETRIES or len(set(OT_GEOMETRIES)) != len(OT_GEOMETRIES) or not set(OT_GEOMETRIES) <= {"centroids", "kmeans"}:
        raise ValueError("OT_GEOMETRIES must contain distinct supported geometries.")
    methods = [{"matching_loss": loss, "geometry": geometry}
               for loss in MATCHING_LOSSES
               for geometry in (OT_GEOMETRIES if loss in {"full_ot", "column_ot"} else [None])]
    common = {
        "WEIGHT_FUNCTION": WEIGHT_FUNCTION,
        "slope": SLOPE,
        "STOPPING_CRITERION": STOPPING_CRITERION, "N_iters": N_ITERS,
        "LOSS_TOL": LOSS_TOL, "STOPPING_CHECK_EVERY": STOPPING_CHECK_EVERY,
        "traj_length": TRAJECTORY_LENGTH, "sample_size": SAMPLE_SIZE,
        "subset_size": N_CELLS, "dt": DT, "steps": PREDICTION_STEPS,
        "simulation_t": EVALUATION_TRAJECTORY_LENGTH,
        "W2_SAMPLE_SIZE": W2_SAMPLE_SIZE, "W2_SAMPLING_SEED": W2_SAMPLING_SEED,
        "W2_NUM_ITER_MAX": W2_NUM_ITER_MAX, "PRINT_EVERY": PRINT_EVERY,
        "SAVE_RESULTS": False, "SHOW_PLOTS": False,
    }
    config = {"noise_levels": list(NOISE_LEVELS), "training_seeds": list(TRAINING_SEEDS),
              "ot_geometries": list(OT_GEOMETRIES),
              "matching_losses": list(MATCHING_LOSSES), "methods": methods, "common": common}
    study = {"schema_version": 2, "config": config, "runs": [],
             "created_utc": datetime.now(timezone.utc).isoformat()}
    save_checkpoint(output_path, study)
    print(f"[start] Fresh study; overwrote {output_path}", flush=True)
    completed = set()
    total = len(NOISE_LEVELS) * len(TRAINING_SEEDS) * len(methods)
    for noise in NOISE_LEVELS:
        for seed in TRAINING_SEEDS:
            paired_reference = None
            for method in methods:
                loss, geometry = method["matching_loss"], method["geometry"]
                key = (noise, seed, loss, geometry)
                print(f"\n[sweep] {len(study['runs'])+1}/{total}: noise={noise:g}, "
                      f"seed={seed}, loss={loss}, geometry={geometry}", flush=True)
                overrides = dict(common, TRAINING_SEED=seed,
                                 noise_level=noise, MATCHING_LOSS=loss,
                                 OT_GEOMETRY=geometry or "centroids")
                record = {"noise_level": noise, "seed": seed,
                          "matching_loss": loss, "geometry": geometry}
                namespace = None
                try:
                    namespace = runpy.run_path(str(baseline_path),
                                              init_globals={"RUN_CONFIG": overrides})
                    result = namespace["results"]
                    if paired_reference is not None:
                        import numpy as np
                        for field in ("sample_indices", "observed_training_points", "centers"):
                            if not np.array_equal(result[field], paired_reference[field]):
                                raise RuntimeError(f"Paired data/partition differ: {field}")
                    paired_reference = result
                    record.update(status="completed", results=result)
                    completed.add(key)
                except Exception:
                    record.update(status="failed", error=traceback.format_exc())
                    print(record["error"], flush=True)
                study["runs"].append(record)
                study["updated_utc"] = datetime.now(timezone.utc).isoformat()
                save_checkpoint(output_path, study)
                print(f"[checkpoint] {len(completed)}/{total} completed; {output_path}", flush=True)
                namespace = None
                gc.collect()
    print(f"[done] {len(completed)}/{total} runs completed. Plot with plot_objective_ablation.py.")


if __name__ == "__main__":
    main()
