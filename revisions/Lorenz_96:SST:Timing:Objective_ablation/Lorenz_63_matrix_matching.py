"""One run of GitHub's Lorenz-63-Matrix-Matching.ipynb.

Source: Yinonghyn/Parameter-Identification-with-Data-Driven-Cells, a36476d,
Synthetic Experiments/Error Computation/Lorenz-63-Matrix-Matching.ipynb.
RUN_CONFIG supplies experiment settings; results is the dictionary used by
the existing sweep scripts. NumPy is seeded as in the GitHub epsilon ablation.
"""

import ot
import pickle
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans
import math
import scipy
from scipy.spatial import cKDTree
from scipy import integrate
from scipy import interpolate
from scipy.spatial import Delaunay
from scipy.spatial import Voronoi
from itertools import product
import torch
import torch.nn as nn
import torch.optim as optim

# Experiment settings
TRAINING_SEED = 100000
OT_GEOMETRY = "centroids"  # "kmeans" (GitHub integer labels) or "centroids".
MATCHING_LOSS = "full_ot"  # "frobenius", "column_ot", "full_ot", or "pointwise".
WEIGHT_FUNCTION = "hat"  # "hat" or "softplus"; sweep scripts can override this.
slope = 0.1  # Inverse width: r(d) = ReLU(1 - slope*d) or log(1 + exp(-slope*d)).
noise_level = 1  # Standard deviation of additive Gaussian measurement noise.
STOPPING_CRITERION = "tol"  # "tol" or "steps".
N_iters = int(1e6)
LOSS_TOL = 0.02  # Stop below this fraction of initial loss (0.02 = 98% reduction).
STOPPING_CHECK_EVERY = 500  # Used only in "tol" mode.
# N_iters is the exact step count in "steps" mode and a cap in "tol" mode.
SAVE_RESULTS = True  # Pickle one results dictionary automatically at the end.
RESULTS_DIRECTORY = "Lorenz_63_matrix_matching_results"  # Relative to this script, or an absolute path.
W2_SAMPLE_SIZE = 5000  # Set to None to use the full evaluation trajectory.
W2_SAMPLING_SEED = 42  # Independent RNG; does not change training randomness.
W2_NUM_ITER_MAX = 1_000_000  # Iteration limit for the final W2 evaluation solver.
# OT losses use squared Euclidean costs: W2 squared, without a square root.
# Column OT averages the per-source-column costs. Frobenius uses the norm.

#settings
start = np.array((0., 1., 1.05))
dt = 0.01
subset_size = 20#50 #cell number
traj_length = int(1e5)#length of trajectory
sample_size = int(500)
epsilon = 1e-4
sampling_time = 1
simulation_t =int(2e4)
steps = 5

PRINT_EVERY = 100
PLOT_EVERY = 500
PLOT_TRAJECTORY_LENGTH = 1000  # Notebook checkpoint rollout length.
PLOT_FIGURE_SIZE = (10, 5)
SHOW_PLOTS = True

# Existing experiment scripts supply overrides through runpy.
if "RUN_CONFIG" in globals():
    globals().update(RUN_CONFIG)
if WEIGHT_FUNCTION not in {"hat", "softplus"}:
    raise ValueError('WEIGHT_FUNCTION must be "hat" or "softplus".')
torch.manual_seed(TRAINING_SEED)
np.random.seed(TRAINING_SEED)

# Define the Lorenz-63 System
def Lorenz(x):
    x = x.T
    dx = 10 * (x[1] - x[0])
    dy = x[0] * (28 - x[2]) - x[1]
    dz = x[0] * x[1] - (8/3) * x[2]
    f = np.array((dx, dy, dz)).T
    return f

 #trajectory simulation (Euler's method)
def traj(length, starts = start, model = Lorenz):
    x = starts
    traj = np.zeros((length,len(starts)))
    traj[0] = np.array(x)
    for timestep in range(length-1):

        x = x + dt * model(x)

        traj[timestep+1] = np.array(x)

    return traj

def invariant_measure(matrix):
    N = len(matrix)
    rhs = (-1) * (epsilon/N) * torch.ones(N)
    rho = torch.linalg.solve(((1 - epsilon) * matrix - torch.eye(N)),rhs)
    return rho


relu = nn.ReLU()
def decay(x):
    # Default also supports the definition-only loader used by time_methods.py.
    if globals().get("WEIGHT_FUNCTION", "hat") == "softplus":
        return torch.nn.functional.softplus(-slope * x)
    return relu(1-slope*x)
def w(xs):
    dists =  torch.cdist(xs, Voronoi_centers, p =2)
    pre_w = decay(dists)
    return  pre_w / torch.sum(pre_w, dim=1,keepdim = True)


def Ulam(points,Tpoints):
    mat = torch.zeros((subset_size, subset_size))
    #before normalization
    with torch.no_grad():
          randpts_idxs = torch.tensor(tree.query(points.detach().numpy())[1], dtype=torch.int)
    weights = w(Tpoints)
    mat.index_add_(0, randpts_idxs, weights)
    mat = (mat.T)/mat.sum(dim = 1)
    return mat

class W2Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U_net):
        # Save input for backward
        U_net_np = U_net.detach().numpy()

        # Normalize inputs to sum to 1
        a = U_true_np.flatten()
        b = U_net_np.flatten()
        a = a / np.sum(a)
        b = b / np.sum(b)

        _, log = ot.emd(a, b, FULL_OT_COST, log=True)

        cost, grad = log['cost'], log['v']
        loss = cost
        grad_tensor = torch.tensor(grad, dtype=U_net.dtype).reshape_as(U_net)
        ctx.save_for_backward(grad_tensor)
        return torch.tensor(loss, dtype=U_net.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        grad_tensor, = ctx.saved_tensors  # Unpack gradient
        return grad_output * grad_tensor.reshape(subset_size, subset_size) / subset_size


def build_ot_costs():
    """GitHub label costs, or centroid costs for the geometry ablation."""
    if OT_GEOMETRY == "kmeans":
        locations = np.arange(subset_size).reshape(-1, 1)
    else:
        locations = Voronoi_centers.detach().cpu().numpy()
    cell_cost = ot.dist(locations, locations, metric="sqeuclidean")
    # U[destination, source] flattens with source changing fastest.
    source, destination = np.meshgrid(np.arange(subset_size), np.arange(subset_size))
    pairs = np.concatenate(
        [locations[source.ravel()], locations[destination.ravel()]], axis=1
    )
    full_cost = ot.dist(pairs, pairs, metric="sqeuclidean")
    return cell_cost, full_cost


class ColumnOTLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U_net):
        predicted = U_net.detach().cpu().numpy()
        gradient = np.empty_like(predicted)
        losses = []
        for source in range(subset_size):
            a = U_true_np[:, source]
            raw_b = predicted[:, source]
            total = raw_b.sum()
            b = raw_b / total
            _, log = ot.emd(a / a.sum(), b, CELL_OT_COST, log=True)
            losses.append(log["cost"])
            dual = log["v"]
            # Chain rule through column normalization and averaging.
            gradient[:, source] = (dual - np.dot(dual, b)) / total / subset_size
        ctx.save_for_backward(torch.as_tensor(gradient, dtype=U_net.dtype, device=U_net.device))
        return U_net.new_tensor(np.mean(losses))

    @staticmethod
    def backward(ctx, grad_output):
        gradient, = ctx.saved_tensors
        return grad_output * gradient


def matching_loss(predicted_points):
    if MATCHING_LOSS == "pointwise":
        return torch.mean((predicted_points - Trandpts) ** 2)
    matrix = Ulam(randpts, predicted_points)
    if MATCHING_LOSS == "frobenius":
        return torch.linalg.matrix_norm(matrix - U_true, ord="fro")
    if MATCHING_LOSS == "column_ot":
        return ColumnOTLoss.apply(matrix)
    return W2Loss.apply(matrix)



trajectory_clean = traj(traj_length)

trajectory = trajectory_clean + np.random.normal(0,noise_level,((traj_length,3)))#loooooooong trajectory
trajectory = trajectory[int(1e4):]
rand_idxs = np.random.choice(len(trajectory) - steps, size=sample_size, replace=False)
observed = trajectory[rand_idxs]
randpts = torch.tensor(trajectory[rand_idxs],dtype = torch.float)
Trandpts = torch.tensor(trajectory[rand_idxs+steps],dtype = torch.float)

#normalization
M_scale = torch.max(torch.abs(randpts))
randpts /= M_scale
Trandpts /= M_scale

#Voronoi cell center
Voronoi_centers = MiniBatchKMeans(n_clusters=subset_size).fit(randpts).cluster_centers_

tree = cKDTree(Voronoi_centers)
Voronoi_centers = torch.tensor(Voronoi_centers,dtype = torch.float)
U_true = Ulam(randpts,Trandpts)
U_true_np = U_true.detach().cpu().numpy()
CELL_OT_COST, FULL_OT_COST = build_ot_costs()

# Cache the clean reference once, using the same starting point as the model,
# as in Plot-Lorenz-63-Matrix-Matching.ipynb. Plot in physical coordinates.
plot_scale = M_scale.item()
if SHOW_PLOTS:
    plot_ground_truth = traj(
        PLOT_TRAJECTORY_LENGTH, plot_scale * randpts[0].detach().numpy()
    )


def plot_training_trajectory(model, label, loss):
    """Notebook-style x-z comparison at a training checkpoint."""
    if not SHOW_PLOTS:
        return
    x1 = randpts[0].detach().clone().reshape(1, 3)
    values = np.empty((PLOT_TRAJECTORY_LENGTH, 3))
    values[0] = x1.numpy().flatten()
    with torch.no_grad():
        for timestep in range(1, PLOT_TRAJECTORY_LENGTH):
            x1 = x1 + dt * model(x1)
            values[timestep] = x1.numpy().flatten()
    values *= plot_scale

    fig, axes = plt.subplots(1, 2, figsize=PLOT_FIGURE_SIZE)
    axes[0].plot(plot_ground_truth[:, 0], plot_ground_truth[:, 2],
                 linewidth=0.6, zorder=1, c="black", label="Ground Truth")
    axes[0].scatter(observed[:, 0], observed[:, 2], s=1, c="tomato",
                    alpha=1, label="Training samples", zorder=2)
    axes[0].set_title("Ground Truth and Training samples")
    axes[0].legend(loc="upper left")
    axes[1].plot(values[:, 0], values[:, 2], linewidth=0.6)
    axes[1].set_title(f"{MATCHING_LOSS} ({label}, loss={loss:.3e})")

    xlim, ylim = axes[0].get_xlim(), axes[0].get_ylim()
    for ax in axes:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("x")
        ax.set_ylabel("z")
        ax.set_aspect("equal")
    fig.tight_layout()
    plt.show()
    plt.close(fig)


net1 = nn.Sequential(
nn.Linear(3, 100),
nn.Tanh(),
nn.Linear(100, 100),
nn.Tanh(),
nn.Linear(100, 100),
nn.Tanh(),
nn.Linear(100, 3)
)

optimizer1 = optim.Adam(net1.parameters(), lr=1e-3)
net1.train()
loss1 = []

# Store the first loss
initial_loss_started = time.perf_counter()
net1_randpts = randpts.clone()  # safe copy, avoid modifying original tensor
for _ in range(steps):
    V_field = net1(net1_randpts)
    net1_randpts = net1_randpts + dt * V_field  # out-of-place update
initial_L1 = matching_loss(net1_randpts)
initial_loss_value = initial_L1.item()
initial_loss_seconds = time.perf_counter() - initial_loss_started
plot_training_trajectory(net1, "initial", initial_L1.item())
training_started = time.perf_counter()
optimizer_seconds = 0.0
stopping_reason = "step_budget"

for i in range(N_iters):
    step_started = time.perf_counter()
    optimizer1.zero_grad()
    net1_randpts = randpts

    for _ in range(steps):
        V_field = net1(net1_randpts)
        net1_randpts = net1_randpts + dt * V_field

# Compute loss
    L1 = matching_loss(net1_randpts)

    # GitHub checks the current loss before taking the next optimizer step.
    if STOPPING_CRITERION == "tol" and i % STOPPING_CHECK_EVERY == 0:
        if L1.item() < LOSS_TOL * initial_loss_value:
            optimizer_seconds += time.perf_counter() - step_started
            stopping_reason = "loss_tolerance"
            break
    L1.backward()
    optimizer1.step()
    optimizer_seconds += time.perf_counter() - step_started
    loss1.append(L1.item())
    if (i + 1) % PLOT_EVERY == 0:
        plot_training_trajectory(net1, f"iteration {i + 1}", L1.item())
    if (i + 1) % PRINT_EVERY == 0:
        print(f'Iteration {i + 1}, Loss ({MATCHING_LOSS}): {L1.item()}', flush=True)

training_wall_seconds_including_plots = time.perf_counter() - training_started
# One final loss for the existing experiment result dictionary.
final_loss_started = time.perf_counter()
with torch.no_grad():
    final_points = randpts
    for _ in range(steps):
        final_points = final_points + dt * net1(final_points)
    final_loss = matching_loss(final_points).item()
final_loss_seconds = time.perf_counter() - final_loss_started
training_wall_seconds = initial_loss_seconds + optimizer_seconds + final_loss_seconds
loss_fraction_remaining = final_loss / initial_loss_value if initial_loss_value != 0 else float('nan')
loss_reduction_fraction = 1.0 - loss_fraction_remaining

# Notebook evaluation: physical-coordinate long-time W2 and steps-ahead RMSE.
with torch.no_grad():
    x1 = randpts[0].clone().reshape(1, 3)
    vals1 = [x1.numpy().flatten()]
    for _ in range(simulation_t-1):
        V_field = net1(x1)
        x1 = x1 + dt * V_field
        vals1.append(x1.numpy().flatten())
    vals1 = np.array(vals1)
subvals1 = plot_scale * vals1
GT = traj(simulation_t, plot_scale * randpts[0].numpy())

if SHOW_PLOTS:
    fig, axes = plt.subplots(1, 2, figsize=PLOT_FIGURE_SIZE)
    axes[0].plot(GT[:, 0], GT[:, 2], linewidth=0.6, c='black')
    axes[0].set_title('Ground Truth')
    axes[1].plot(subvals1[:, 0], subvals1[:, 2], linewidth=0.6)
    axes[1].set_title(f'Model ({MATCHING_LOSS})')
    xlim, ylim = axes[0].get_xlim(), axes[0].get_ylim()
    for ax in axes:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel('x')
        ax.set_ylabel('z')
        ax.set_aspect('equal')
    fig.tight_layout()
    plt.show()
    plt.close(fig)

GTpts = torch.tensor((GT / plot_scale)[:-steps], dtype=torch.float)
GTTpts = GT[steps:]
with torch.no_grad():
    net1pts = GTpts
    for _ in range(steps):
        net1pts = net1pts + dt * net1(net1pts)
cost1L = float(np.mean((plot_scale * net1pts.numpy() - GTTpts) ** 2) ** 0.5)

# GitHub's W2 evaluation, with optional subsampling for the existing sweeps.
if W2_SAMPLE_SIZE is None:
    w2_gt_indices = np.arange(simulation_t)
    w2_model_indices = np.arange(simulation_t)
else:
    w2_rng = np.random.default_rng(W2_SAMPLING_SEED)
    w2_gt_indices = w2_rng.choice(simulation_t, size=W2_SAMPLE_SIZE, replace=False)
    w2_model_indices = w2_rng.choice(simulation_t, size=W2_SAMPLE_SIZE, replace=False)
a = np.ones(len(w2_gt_indices)) / len(w2_gt_indices)
b = np.ones(len(w2_model_indices)) / len(w2_model_indices)
M1 = ot.dist(GT[w2_gt_indices], subvals1[w2_model_indices])
_, w2_log = ot.emd(a, b, M1, numItermax=W2_NUM_ITER_MAX, log=True)
cost1W = float(w2_log['cost'] ** 0.5)
del M1, _
print(f'W2 ({MATCHING_LOSS}): {cost1W}, RMSE: {cost1L}', flush=True)

results = {
    'config': {
        'training_seed': TRAINING_SEED, 'ot_geometry': OT_GEOMETRY,
        'matching_loss': MATCHING_LOSS, 'slope': slope, 'noise_level': noise_level,
        'weight_function': WEIGHT_FUNCTION,
        'dt': dt, 'start': start.copy(), 'subset_size': subset_size,
        'traj_length': traj_length, 'burn_in': int(1e4), 'sample_size': sample_size,
        'steps': steps, 'N_iters': N_iters, 'simulation_t': simulation_t,
        'W2_sample_size': len(w2_gt_indices), 'W2_sampling_seed': W2_SAMPLING_SEED,
        'W2_numItermax': W2_NUM_ITER_MAX,
        'learning_rate': 1e-3, 'stopping_criterion': STOPPING_CRITERION,
        'stopping_fraction': LOSS_TOL,
        'stopping_check_every': STOPPING_CHECK_EVERY, 'PRINT_EVERY': PRINT_EVERY,
        'PLOT_EVERY': PLOT_EVERY, 'PLOT_TRAJECTORY_LENGTH': PLOT_TRAJECTORY_LENGTH,
    },
    'L2_error': cost1L, 'W2_error': cost1W,
    'W2_converged': w2_log.get('warning') is None,
    'W2_solver_warning': w2_log.get('warning'),
    'W2_ground_truth_indices': w2_gt_indices,
    'W2_model_indices': w2_model_indices,
    'loss_history': np.asarray(loss1), 'initial_loss': initial_loss_value,
    'final_loss': final_loss, 'loss_reduction_fraction': loss_reduction_fraction,
    'loss_fraction_remaining': loss_fraction_remaining,
    'optimization_steps': len(loss1), 'stopping_reason': stopping_reason,
    'training_wall_seconds': training_wall_seconds,
    'iterations': len(loss1), 'optimizer_seconds': optimizer_seconds,
    'training_wall_seconds_including_plots': training_wall_seconds_including_plots,
    'model_state_dict': {name: value.detach().cpu().numpy().copy()
                         for name, value in net1.state_dict().items()},
    'normalization_scale': plot_scale,
    'centers': Voronoi_centers.numpy().copy(), 'observed_matrix': U_true_np.copy(),
    'sample_indices': rand_idxs.copy(), 'observed_training_points': observed.copy(),
    'observed_future_points': plot_scale * Trandpts.numpy(),
    'ground_truth_trajectory': GT, 'model_trajectory': subvals1,
    'versions': {'numpy': np.__version__, 'torch': torch.__version__, 'POT': ot.__version__},
}
if SAVE_RESULTS:
    output_directory = Path(RESULTS_DIRECTORY)
    if not output_directory.is_absolute():
        output_directory = Path(__file__).resolve().parent / output_directory
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / 'latest.pkl'
    temporary = output_path.with_suffix('.pkl.tmp')
    with temporary.open('wb') as handle:
        pickle.dump(results, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(output_path)
    print(f'[results] saved {output_path}', flush=True)

