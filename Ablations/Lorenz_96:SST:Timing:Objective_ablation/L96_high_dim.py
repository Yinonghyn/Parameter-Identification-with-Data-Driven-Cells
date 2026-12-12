"""R2.10: Lorenz-96 inversion in d=30, learning damping/forcing only.

Run this file for the damping study: centroid Column OT versus pointwise.
Both methods share noisy observations, sample indices, mesh, and network
initialization. Then run L96_high_dim_plot.py.
Based on Synthetic Experiments/Error Computation/
Lorenz-96-Matrix-Matching.ipynb: odeint data, scalar normalization, KMeans
cells, a three-hidden-layer Tanh network, and Euler predictions. Uses the
smooth weights r_j = log(1 + exp(-distance / epsilon)), normalized per point.
The network supplies the learned velocity components, including damping and
forcing. In first-component mode, the other components use the true dynamics.
In damping mode, a vector-valued H(x) replaces -x + F; the quadratic coupling
is known. Every output of H can depend on every input component.
Every optimizer update uses all observed pairs on a fixed mesh. Matrix matching
uses mean column-wise W2 squared with squared Euclidean distances between
cell centroids in normalized coordinates (exact, unregularized OT).

All settings are below. Results are checkpointed after each trial in one
pickle, including everything needed for convergence and trajectory plots.
Each invocation overwrites the current damping study in L96_high_dim_results.
"""

from datetime import datetime, timezone
from pathlib import Path
import pickle
import time

import numpy as np
import matplotlib.pyplot as plt
import ot
from scipy.integrate import odeint
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
import torch
from torch import nn
from threadpoolctl import threadpool_limits


# Experiment settings
DIMENSION = 30
FORCING = 8.0  # Scalar or a length-DIMENSION array for spatially dependent forcing.
TRAINING_SEEDS = [100000, 100001, 100002, 100003, 100004]
DT = 0.01
TRAJECTORY_LENGTH = int(1e5)
BURN_IN = 1000
NOISE_LEVEL = 0.1  # Gaussian observation-noise standard deviation, physical coordinates.
SAMPLE_SIZE = int(5e3)
EXPERIMENTS = (
   ("damping", ("column_ot", "pointwise")),
)

COMBINED_POINTWISE_WEIGHT = 0.1  # Combined loss = mean column-wise centroid W2 squared + weight * pointwise MSE.
LEARNING_MODE = "damping"  # "full", "first_component", or "damping" (learn H(x) in place of -x + F).
N_CELLS = 100
EPSILON = 1.0  # Smooth weights: log(1 + exp(-distance / epsilon)).
PREDICTION_STEPS = 5
HIDDEN_WIDTH = 200
LEARNING_RATE = 1e-3
N_ITERS = 20000
STOPPING_CRITERION = "tol"  # "steps" runs exactly N_ITERS updates.
LOSS_TOL = 0.05  # Damping and first-component tolerance.
FULL_LOSS_TOL = 0.02  # Full-learning comparison, for all three objectives.
STOPPING_CHECK_EVERY = 500
PRINT_EVERY = 100
PLOT_EVERY = 100
PLOT_TRAJECTORY_LENGTH = 1000
PLOT_COMPONENTS = (0, 1, 2)  # Zero-based component indices; any of the 30 may be shown.
PLOT_FIGURE_SIZE = (7, 5)
PLOT_PHASE_FIGURE_SIZE = (4, 4)
PLOT_DPI = 150
SHOW_PLOTS = True  # Display with plt.show(); no plot images are saved.
EVALUATION_TRAJECTORY_LENGTH = 5000
TRAIN_OT_MAX_ITER = 1_000_000
W2_NUM_ITER_MAX = 1_000_000
CPU_THREADS = 1
OUTPUT_DIRECTORY = "L96_high_dim_results"


def forcing_vector():
    forcing = np.asarray(FORCING, dtype=float)
    if forcing.ndim == 0:
        forcing = np.full(DIMENSION, forcing.item())
    if forcing.shape != (DIMENSION,) or not np.all(np.isfinite(forcing)):
        raise ValueError("FORCING must be a finite scalar or a length-DIMENSION array.")
    return forcing


def L96(x, t):
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + forcing_vector()


def make_model(mode=LEARNING_MODE):
    if mode not in {"full", "first_component", "damping"}:
        raise ValueError("LEARNING_MODE must be full, first_component, or damping.")
    return nn.Sequential(
        nn.Linear(DIMENSION, HIDDEN_WIDTH), nn.Tanh(),
        nn.Linear(HIDDEN_WIDTH, HIDDEN_WIDTH), nn.Tanh(),
        nn.Linear(HIDDEN_WIDTH, HIDDEN_WIDTH), nn.Tanh(),
        nn.Linear(HIDDEN_WIDTH, 1 if mode == "first_component" else DIMENSION),
    )


def velocity(model, points, scale, mode=LEARNING_MODE):
    learned = model(points)
    if mode == "full":
        return learned
    # points = x / scale. The network returns normalized velocities:
    # in damping mode learned = H(x) / scale, with all coordinates as inputs.
    physical = scale * points
    coupling = (
        (torch.roll(physical, -1, dims=1) - torch.roll(physical, 2, dims=1))
        * torch.roll(physical, 1, dims=1)
    ) / scale
    if mode == "damping":
        return coupling + learned
    if mode != "first_component":
        raise ValueError("LEARNING_MODE must be full, first_component, or damping.")
    forcing = torch.as_tensor(forcing_vector(), dtype=points.dtype, device=points.device)
    true_velocity = coupling + (-physical + forcing) / scale
    return torch.cat((learned, true_velocity[:, 1:]), dim=1)


def predict(model, points, scale, mode=LEARNING_MODE):
    for _ in range(PREDICTION_STEPS):
        points = points + DT * velocity(model, points, scale, mode)
    return points


class ColumnW2Squared(torch.autograd.Function):
    """Exact centroid OT with the dual gradient and normalization chain rule."""

    @staticmethod
    def forward(ctx, matrix, reference, cost):
        predicted = matrix.detach().cpu().numpy().astype(np.float64)
        observed = reference.detach().cpu().numpy().astype(np.float64)
        gradient = np.empty_like(predicted)
        losses = []
        for source in range(matrix.shape[1]):
            raw = predicted[:, source]
            total = raw.sum()
            b = raw / total
            a = observed[:, source] / observed[:, source].sum()
            value, log = ot.emd2(a, b, cost, numItermax=TRAIN_OT_MAX_ITER, log=True)
            if log.get("warning") is not None or not np.isfinite(value):
                raise RuntimeError(f"Training OT solve failed: {log.get('warning')}")
            dual = log["v"]
            gradient[:, source] = (dual - np.dot(dual, b)) / total / matrix.shape[1]
            losses.append(value)
        ctx.save_for_backward(torch.as_tensor(gradient, dtype=matrix.dtype, device=matrix.device))
        return matrix.new_tensor(np.mean(losses))

    @staticmethod
    def backward(ctx, grad_output):
        gradient, = ctx.saved_tensors
        return grad_output * gradient, None, None


def run_trial(seed, trajectory_clean, method="column_ot", mode=LEARNING_MODE):
    if method not in {"column_ot", "pointwise", "combined"}:
        raise ValueError(f"Unknown matching loss: {method}")
    loss_tol = FULL_LOSS_TOL if mode == "full" else LOSS_TOL
    torch.manual_seed(seed)
    np.random.seed(seed)
    trajectory = trajectory_clean + np.random.normal(
        0, NOISE_LEVEL, trajectory_clean.shape
    )
    trajectory = trajectory[BURN_IN:]
    # Both endpoints must lie within the saved trajectory.
    indices = np.random.choice(len(trajectory) - PREDICTION_STEPS,
                               size=SAMPLE_SIZE, replace=False)
    observed = trajectory[indices].copy()
    future = trajectory[indices + PREDICTION_STEPS].copy()
    del trajectory
    points = torch.tensor(observed, dtype=torch.float32)
    future_points = torch.tensor(future, dtype=torch.float32)
    scale = torch.max(torch.abs(points)).item()
    points /= scale
    future_points /= scale

    centers_np = MiniBatchKMeans(n_clusters=N_CELLS).fit(points).cluster_centers_
    tree = cKDTree(centers_np)
    centers = torch.tensor(centers_np, dtype=torch.float32)
    source_indices = torch.tensor(tree.query(points.numpy())[1], dtype=torch.long)
    source_counts = torch.bincount(source_indices, minlength=N_CELLS)
    # Source cells are shared by data and model. Drop empty source columns
    # from both matrices, retaining all destination rows and their geometry.
    active_sources = source_counts > 0

    def ulam(destinations):
        weights = torch.nn.functional.softplus(
            -torch.cdist(destinations, centers) / EPSILON
        )
        weights = weights / weights.sum(dim=1, keepdim=True)
        matrix = torch.zeros((N_CELLS, N_CELLS), dtype=points.dtype)
        matrix.index_add_(0, source_indices, weights)
        matrix = matrix[active_sources]
        return (matrix / matrix.sum(dim=1, keepdim=True)).T

    # Destination rows retain all cells, including cells with no source samples.
    locations = centers_np.astype(np.float64)
    centroid_cost = ot.dist(locations, locations, metric="sqeuclidean")
    observed_matrix = ulam(future_points)
    model = make_model(mode)
    initial_model_state = {name: value.detach().numpy().copy()
                           for name, value in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    model.train()

    def matching_loss(predictions):
        if method == "pointwise":
            return torch.mean((predictions - future_points) ** 2)
        matrix_loss = ColumnW2Squared.apply(ulam(predictions), observed_matrix, centroid_cost)
        if method == "column_ot":
            return matrix_loss
        if method == "combined":
            return matrix_loss + COMBINED_POINTWISE_WEIGHT * torch.mean((predictions - future_points) ** 2)
        raise ValueError(f"Unknown matching loss: {method}")

    def full_loss():
        return matching_loss(predict(model, points, scale, mode))

    plot_times = np.arange(PLOT_TRAJECTORY_LENGTH) * DT
    plot_initial = scale * points[0].numpy()
    plot_truth = odeint(L96, plot_initial, plot_times)
    plot_iterations, plot_trajectories = [], []

    def plot_trajectory(iteration):
        with torch.no_grad():
            state = points[:1].clone()
            values = np.empty_like(plot_truth)
            values[0] = scale * state.numpy()[0]
            for index in range(1, PLOT_TRAJECTORY_LENGTH):
                state = state + DT * velocity(model, state, scale, mode)
                values[index] = scale * state.numpy()[0]
        plot_iterations.append(iteration)
        plot_trajectories.append(values)
        if not SHOW_PLOTS:
            return
        fig, axes = plt.subplots(len(PLOT_COMPONENTS), 1, sharex=True,
                                 figsize=PLOT_FIGURE_SIZE, dpi=PLOT_DPI, squeeze=False)
        for ax, component in zip(axes[:, 0], PLOT_COMPONENTS):
            ax.plot(plot_times, plot_truth[:, component], color="black",
                    linewidth=1, label="True")
            ax.plot(plot_times, values[:, component], color="tab:blue",
                    linewidth=1, label="Model")
            ax.set_ylabel(f"$x_{{{component + 1}}}$")
            ax.tick_params(direction="in")
        axes[0, 0].legend(frameon=False, ncol=2)
        axes[0, 0].set_title(f"{method} · Seed {seed} · Iteration {iteration}")
        axes[-1, 0].set_xlabel("Time")
        fig.tight_layout()

        phase_fig, phase_ax = plt.subplots(figsize=PLOT_PHASE_FIGURE_SIZE, dpi=PLOT_DPI)
        phase_ax.plot(plot_truth[:, 0], plot_truth[:, 1], color="black",
                      linewidth=1, label="True")
        phase_ax.plot(values[:, 0], values[:, 1], color="tab:blue",
                      linewidth=1, label="Model")
        phase_ax.set_xlabel("$x_1$")
        phase_ax.set_ylabel("$x_2$")
        phase_ax.set_title(f"{method} · Seed {seed} · Iteration {iteration}")
        phase_ax.set_box_aspect(1)
        phase_ax.set_aspect("equal", adjustable="datalim")
        phase_ax.tick_params(direction="in")
        phase_ax.legend(frameon=False)
        phase_fig.tight_layout()
        plt.show()
        plt.close(fig)
        plt.close(phase_fig)

    plot_trajectory(0)
    training_started = time.perf_counter()
    with torch.no_grad():
        initial_loss = full_loss().item()
    history = []
    stopping_reason = "step_budget"
    for iteration in range(N_ITERS):
        optimizer.zero_grad()
        objective = full_loss()
        # Check the full-data objective before the next update.
        if (STOPPING_CRITERION == "tol" and iteration % STOPPING_CHECK_EVERY == 0
                and objective.item() < loss_tol * initial_loss):
            stopping_reason = "loss_tolerance"
            break
        objective.backward()
        optimizer.step()
        history.append(objective.item())
        if (iteration + 1) % PRINT_EVERY == 0:
            relative_loss = objective.item() / initial_loss if initial_loss != 0 else float("nan")
            print(f"  Iteration {iteration + 1}/{N_ITERS}: update loss={objective.item():.6g}, "
                  f"loss/initial={relative_loss:.6g}", flush=True)
        if (iteration + 1) % PLOT_EVERY == 0:
            plot_trajectory(iteration + 1)
    with torch.no_grad():
        predicted_points = predict(model, points, scale, mode)
        model_matrix = ulam(predicted_points)
        final_loss = matching_loss(predicted_points).item()
    training_seconds = time.perf_counter() - training_started
    if plot_iterations[-1] != len(history):
        plot_trajectory(len(history))

    model.eval()
    with torch.no_grad():
        state = points[:1].clone()
        model_trajectory = np.empty((EVALUATION_TRAJECTORY_LENGTH, DIMENSION))
        model_trajectory[0] = scale * state.numpy()[0]
        for index in range(1, EVALUATION_TRAJECTORY_LENGTH):
            state = state + DT * velocity(model, state, scale, mode)
            model_trajectory[index] = scale * state.numpy()[0]
    ground_truth = odeint(L96, scale * points[0].numpy(),
                         np.arange(EVALUATION_TRAJECTORY_LENGTH) * DT)
    evaluation_points = torch.tensor(ground_truth[:-PREDICTION_STEPS] / scale,
                                     dtype=torch.float32)
    with torch.no_grad():
        evaluation_predictions = scale * predict(model, evaluation_points, scale, mode).numpy()
    rmse = float(np.mean((evaluation_predictions - ground_truth[PREDICTION_STEPS:]) ** 2) ** 0.5)
    masses = np.ones(EVALUATION_TRAJECTORY_LENGTH) / EVALUATION_TRAJECTORY_LENGTH
    cost = ot.dist(ground_truth, model_trajectory, metric="sqeuclidean")
    _, w2_log = ot.emd(masses, masses, cost, numItermax=W2_NUM_ITER_MAX, log=True)
    w2 = float(w2_log["cost"] ** 0.5)
    curve = np.append(history, final_loss)
    print(f"  RMSE={rmse:.6g}, W2={w2:.6g}, updates={len(history)}", flush=True)
    return {
        "seed": seed, "matching_loss": method,
        "learning_mode": mode, "loss_tolerance": loss_tol,
        "ot_geometry": "centroids" if method != "pointwise" else None,
        "ot_ground_cost": "Squared Euclidean distance in normalized coordinates" if method != "pointwise" else None,
        "forcing": forcing_vector().copy(),
        "learned_components": np.array([0]) if mode == "first_component" else np.arange(DIMENSION),
        "loss_history": np.asarray(history),
        "loss_curve": curve, "loss_iterations": np.arange(len(curve)),
        "relative_loss_curve": curve / initial_loss,
        "loss_curve_definition": f"Full-data {method} loss after loss_iterations optimizer updates.",
        "loss_history_definition": (
            "Mean squared prediction error on all observed pairs in normalized coordinates, before each update."
            if method == "pointwise" else
            "Mean column-wise W2 squared with squared normalized centroid distances, before each update."
            if method == "column_ot" else
            f"Mean column-wise centroid W2 squared + {COMBINED_POINTWISE_WEIGHT:g} * normalized pointwise MSE, before each update."
        ),
        "initial_loss": initial_loss, "final_loss": final_loss,
        "optimization_steps": len(history), "stopping_reason": stopping_reason,
        "training_wall_seconds": training_seconds, "L2_error": rmse, "W2_error": w2,
        "W2_converged": w2_log.get("warning") is None,
        "W2_solver_warning": w2_log.get("warning"),
        "model_state_dict": {name: value.detach().numpy().copy()
                             for name, value in model.state_dict().items()},
        "initial_model_state_dict": initial_model_state,
        "normalization_scale": scale, "centers": centers_np,
        "source_counts": source_counts.numpy(),
        "active_source_indices": torch.where(active_sources)[0].numpy(),
        "observed_matrix": observed_matrix.numpy(), "model_matrix": model_matrix.numpy(),
        "sample_indices": indices + BURN_IN,
        "observed_training_points": observed, "observed_future_points": future,
        "clean_training_points": trajectory_clean[indices + BURN_IN].copy(),
        "clean_future_points": trajectory_clean[indices + BURN_IN + PREDICTION_STEPS].copy(),
        "predicted_training_future_points": scale * predicted_points.numpy(),
        "ground_truth_trajectory": ground_truth, "model_trajectory": model_trajectory,
        "evaluation_predictions": evaluation_predictions,
        "training_plot_iterations": np.asarray(plot_iterations),
        "training_plot_times": plot_times, "training_plot_ground_truth": plot_truth,
        "training_plot_model_trajectories": np.asarray(plot_trajectories),
    }


def save_checkpoint(path, study):
    temporary = path.with_suffix(".pkl.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(study, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def run_experiment(mode, methods):
    torch.set_num_threads(CPU_THREADS)
    output = Path(__file__).resolve().parent / OUTPUT_DIRECTORY
    output.mkdir(parents=True, exist_ok=True)
    config = {name: value for name, value in globals().items()
              if name.isupper() and not callable(value)}
    config.update(LEARNING_MODE=mode, MATCHING_LOSSES=methods,
                  LOSS_TOL=FULL_LOSS_TOL if mode == "full" else LOSS_TOL)
    start = forcing_vector().copy()
    start[0] += 0.01
    component_scope = {"full": "all_components", "first_component": "first_component",
                       "damping": "damping"}[mode]
    study = {
        "experiment": f"R2.10: Lorenz-96, {component_scope}, " + ", ".join(methods) + " matching",
        "created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "initial_state": start, "runs": [],
        "metric_definitions": {
            "RMSE": "Coordinate-wise RMSE of steps-ahead Euler predictions on clean data, in physical coordinates.",
            "W2": "Wasserstein-2 distance between full reference/model evaluation trajectories, in physical coordinates.",
        },
        "versions": {"numpy": np.__version__, "torch": torch.__version__, "POT": ot.__version__},
    }
    path = output / f"lorenz96_{component_scope}_comparison.pkl"
    save_checkpoint(path, study)
    with threadpool_limits(limits=CPU_THREADS):
        trajectory_clean = odeint(L96, start, np.arange(TRAJECTORY_LENGTH) * DT)
        np.save(output / "clean_training_trajectory.npy", trajectory_clean)
        study["clean_training_trajectory_file"] = "clean_training_trajectory.npy"
        for trial, seed in enumerate(TRAINING_SEEDS, start=1):
            for method in methods:
                print(f"\n[R2.10] {mode}, {method}, trial {trial}/{len(TRAINING_SEEDS)}, "
                      f"seed={seed}, d={DIMENSION}", flush=True)
                result = run_trial(seed, trajectory_clean, method, mode)
                study["runs"].append({"seed": seed, "matching_loss": method,
                                      "status": "completed", "results": result})
                save_checkpoint(path, study)
                print(f"[saved] {path}", flush=True)
    print("\nFinal errors (mean ± sample SD)")
    for method in methods:
        print(method)
        for key, label in (("L2_error", "RMSE"), ("W2_error", "W2")):
            values = [r["results"][key] for r in study["runs"]
                      if r["matching_loss"] == method
                      and np.isfinite(r["results"][key])
                      and (key != "W2_error" or r["results"]["W2_converged"])]
            mean = np.mean(values) if values else np.nan
            sd = np.std(values, ddof=1) if len(values) > 1 else np.nan
            print(f"  {label}: {mean:.6g} ± {sd:.6g} "
                  f"({len(values)}/{len(TRAINING_SEEDS)} runs)")


def main():
    for mode, methods in EXPERIMENTS:
        run_experiment(mode, methods)


if __name__ == "__main__":
    main()
