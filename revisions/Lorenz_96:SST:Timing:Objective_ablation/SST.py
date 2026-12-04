import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt 
import numpy.ma as ma

import torch
import torch.nn as nn
import torch.optim as optim

import scipy
from scipy.spatial import cKDTree

from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler, MaxAbsScaler
import ot
import time
import pickle
import secrets
from pathlib import Path
from datetime import datetime, timezone

import os
from IPython.display import Image, HTML

############# Import dataset and split into train/test sets
############# The following dataset can be downloaded from "https://psl.noaa.gov/thredds/catalog/Datasets/noaa.oisst.v2/new/catalog.html"
dataset = nc.Dataset(Path(__file__).resolve().parent / 'sst.oisst.mon.mean.1982.nc')
print(dataset.variables.keys())
sst = dataset.variables['sst'][:]
mask = sst.mask[0]
values = sst.data
states =[]
for i in range(len(values)):
    states.append(values[i][~mask])
states = np.array(states)

#Experiment parameters
######################
subset_size = 30
slope = 0.5  #0.005
epsilon = 1e-4 #teleportation
dt = 0.01
percent = 0.005
sample_size = 448
NOISE_LEVEL = 0.1  # Gaussian std as a fraction of each clean training POD mode's std.
nstep = 5
N_iters = 20000
TRIAL_SEEDS = secrets.SystemRandom().sample(range(2**32), 10)  # Fresh, distinct seeds each run; saved in results.
SHOW_PLOTS = True  # Results are saved for a separate plotting file.
SHOW_DATA_PLOTS = True  # Opening SST and train/test POD plots.
OUTPUT_DIR = Path(__file__).resolve().parent / "SST_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PICKLE = OUTPUT_DIR / "sst_trials.pkl"
############### Form POD for dimension reduction of full state which has dimension ~45,000.
Nmodes = 4 #number of POD modes (this is the state dimension we perform estimation in)

def Snap_POD(DATA,Nmodes):
    S = DATA.T
    Sbar = np.mean(S,axis = 1).reshape(len(S),1)
    X = S - Sbar
    C = X.T.dot(X)
    Lambda,W = np.linalg.eig(C)
    idx = np.argsort(Lambda)[::-1]
    W = W[:,idx]
    Lambda = Lambda[idx]
    W = W[:,:Nmodes]
    Lambdapow = Lambda[:Nmodes]**(-1/2)
    Lambdapow = np.diag(Lambdapow)
    modes = (X.dot(W)).dot(Lambdapow)
    coeffs = modes.T.dot(X)
    return modes, coeffs.T, Sbar

def Reconstruct_POD(modes,coeffs, mean):
    return (modes.dot(coeffs.T) +  mean).T

def Remap(reconstructed):
    full = np.zeros((len(reconstructed),180,360))
    ixs = np.where(mask == False)
    for i in range(len(reconstructed)):
            full[i][ixs[0],ixs[1]] = reconstructed[i]
    return ma.array(full,mask = sst.mask[:len(reconstructed)])

def rollout(net,X):
    for _ in range(nstep):
        X = net(X)*dt + X
    return X
    
def invariant_measure(matrix):
    N = len(matrix)
    rhs = (-1) * (epsilon/N) * torch.ones(N)
    rho = torch.linalg.solve(((1 - epsilon) * matrix - torch.eye(N)),rhs)
    return rho
    
# Fit the POD mean and basis using only the training transition endpoints.
states_train = states[:sample_size+1]
modes, _, mean = Snap_POD(states_train,Nmodes)
coeffs = (modes.T.dot(states.T - mean)).T  # Project all states using the fixed training mean and basis.
reconstructed = Reconstruct_POD(modes,coeffs,mean) #this is how you reconstruct the full state based on coeffs 
remapped = Remap(reconstructed) #this is how you map back to the "world-map" view for plotting purposes

if SHOW_DATA_PLOTS:
    plt.title('Original')
    plt.imshow(sst[235],origin = 'lower')
    plt.show()
    plt.title('POD Reduced')
    plt.imshow(remapped[235],origin = 'lower')
    plt.show()

trajectory = coeffs


# Include both endpoints of the 448 training transitions; no test months.
training_coeffs = coeffs[:sample_size+1]
noise_std = NOISE_LEVEL * np.std(training_coeffs, axis=0)

# Preview the exact noisy training sequence used by the first trial.
if SHOW_DATA_PLOTS:
    preview_rng = np.random.default_rng(TRIAL_SEEDS[0])
    preview_noisy = training_coeffs + preview_rng.normal(size=training_coeffs.shape) * noise_std
    time_variable = dataset.variables['time']
    time_dates = nc.num2date(time_variable[:], time_variable.units)
    dates = np.array([datetime(d.year, d.month, d.day) for d in time_dates])
    split_date = dates[sample_size] + (dates[sample_size+1] - dates[sample_size])/2
    fig, axes = plt.subplots(Nmodes, 1, figsize=(12, 9), sharex=True)
    for mode, ax in enumerate(np.atleast_1d(axes)):
        ax.axvspan(dates[0], split_date, color='tab:orange', alpha=0.08)
        ax.axvspan(split_date, dates[-1], color='tab:blue', alpha=0.08)
        ax.plot(dates[:sample_size+1], training_coeffs[:, mode], color='0.4',
                linewidth=0.8, label='Clean training reference')
        ax.plot(dates[:sample_size+1], preview_noisy[:, mode], '.', color='tab:orange',
                markersize=2.5, label='Noisy training data')
        ax.plot(dates[sample_size+1:], coeffs[sample_size+1:, mode], color='tab:blue',
                linewidth=1.1, label='Clean testing data')
        ax.axvline(split_date, color='black', linestyle='--', linewidth=1,
                   label='Train/test boundary')
        ax.set_ylabel(f'POD {mode+1}')
        ax.grid(alpha=0.2)
    axes[0].legend(loc='upper left', ncol=2, fontsize=8)
    axes[-1].set_xlabel('Date')
    fig.suptitle(f'Training / testing split in unscaled POD coordinates — seed {TRIAL_SEEDS[0]}\n'
                 f'Training noise std: {100*NOISE_LEVEL:g}% of each training mode std')
    fig.autofmt_xdate()
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUTPUT_DIR / 'training_test_split.png', dpi=200)
    plt.show()

relu = nn.ReLU()

def decay(x):
    return torch.log(1+torch.exp(-x*slope))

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
    row_sums = mat.sum(dim=1)
    normalized_mat = torch.where(row_sums == 0, mat, (mat.T / row_sums))
    return normalized_mat



class ColumnOTLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U_net):
        predicted = U_net.detach().cpu().numpy().astype(np.float64)
        gradient = np.empty_like(predicted)
        losses = []
        for source in range(subset_size):
            a = U_true_np[:, source].astype(np.float64)
            raw_b = predicted[:, source]
            total = raw_b.sum()
            if a.sum() <= 0 or total <= 0:
                raise ValueError("Column OT requires nonempty source columns.")
            b = raw_b / total
            value, log = ot.emd2(a / a.sum(), b, CELL_OT_COST, log=True)
            if log.get("warning") is not None:
                raise RuntimeError(log["warning"])
            losses.append(value)
            dual = log["v"]
            # Chain rule through column normalization and averaging.
            gradient[:, source] = (dual - np.dot(dual, b)) / total / subset_size
        ctx.save_for_backward(torch.tensor(gradient, dtype=U_net.dtype, device=U_net.device))
        return U_net.new_tensor(np.mean(losses))

    @staticmethod
    def backward(ctx, grad_output):
        gradient, = ctx.saved_tensors
        return grad_output * gradient


# Shared clean reference data for plotting; noisy data/scalers are saved per trial.
results = {
    "config": {"seeds": TRIAL_SEEDS, "subset_size": subset_size, "slope": slope,
               "epsilon": epsilon, "dt": dt, "percent": percent,
               "sample_size": sample_size, "nstep": nstep, "Nmodes": Nmodes,
               "N_iters": N_iters, "noise_level": NOISE_LEVEL, "torch_threads": torch.get_num_threads()},
    "reference": {"coeffs": coeffs, "test_coeffs": coeffs[sample_size+1:],
                  "test_indices": np.arange(sample_size+1, len(coeffs)),
                  "modes": modes, "mean": mean, "mask": mask},
    "definitions": {
        "loss_curve": "Full-data loss after loss_iterations Adam updates, including initial and final states.",
        "w2": "W2 between empirical autonomous forecast and reference distributions in unscaled POD coordinates.",
        "one_step_rmse": "RMSE across test transitions and POD components, using observed source states and unscaled POD coordinates.",
        "sst_mae_map": "Per-pixel time mean absolute error of one autonomous forecast against the POD-reconstructed reference; includes shared initial state.",
        "noise": "Independent Gaussian noise in unscaled POD coordinates; std is noise_level times each clean training mode std. One noisy sequence and scaler shared by all methods within a trial. Test data remain clean.",
        "initialization": "All three networks use the same seed within each trial; the seed also controls the shared k-means partition."},
    "trials": []}


def save_results():
    temporary = OUTPUT_PICKLE.with_suffix(".pkl.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(results, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(OUTPUT_PICKLE)


print(f"Saving ten-trial results to {OUTPUT_PICKLE}", flush=True)
save_results()
for trial_index, seed in enumerate(TRIAL_SEEDS):
    print(f"Trial {trial_index+1}/{len(TRIAL_SEEDS)}, seed={seed}", flush=True)
    np.random.seed(seed)
    trial = {"seed": seed, "complete": False, "methods": {}}
    results["trials"].append(trial)
    # Noise is added once per monthly state, so overlapping transition endpoints agree.
    noise_rng = np.random.default_rng(seed)
    noisy_coeffs = training_coeffs + noise_rng.normal(size=training_coeffs.shape) * noise_std
    scaler = StandardScaler()
    scaled_coeffs = scaler.fit_transform(noisy_coeffs)
    randpts = torch.tensor(scaled_coeffs[:sample_size], dtype=torch.float32)
    Trandpts = torch.tensor(scaled_coeffs[1:sample_size+1], dtype=torch.float32)
    trial["noisy_training_coeffs"] = noisy_coeffs
    trial["noise_std"] = noise_std.copy()
    trial["scaler_mean"] = scaler.mean_.copy()
    trial["scaler_scale"] = scaler.scale_.copy()
    #### Create cells 
    Voronoi_centers = MiniBatchKMeans(n_clusters=subset_size).fit(randpts).cluster_centers_
    tree = cKDTree(Voronoi_centers)
    CELL_OT_COST = ot.dist(Voronoi_centers.astype(np.float64),
                           Voronoi_centers.astype(np.float64), metric="sqeuclidean")
    Voronoi_centers = torch.tensor(Voronoi_centers,dtype = torch.float)
    U_true = Ulam(randpts,Trandpts)
    U_true_np = U_true.detach().cpu().numpy()
    trial["centers"] = Voronoi_centers.numpy().copy()
    trial["reference_matrix"] = U_true_np.copy()


    #### Initialize network
    training_started = time.perf_counter()
    torch.manual_seed(seed)
    net1 = nn.Sequential(
                nn.Linear(4, 100),
                nn.Tanh(),
                nn.Linear(100, 100),
                nn.Tanh(),
                nn.Linear(100, 4))

    optimizer1 = optim.Adam(net1.parameters(),lr = 1e-3)
    net1.train()
    loss1 = []
    net1_randpts = randpts.clone()  # safe copy, avoid modifying original tensor

    net1_randpts = rollout(net1,net1_randpts)  # out-of-place update
    U_net = Ulam(randpts, net1_randpts)
    initial_L1 = ColumnOTLoss.apply(U_net).item()


    ######## Train matrix matching
    for i in range(N_iters):
        # Zero gradients for each optimizer
        optimizer1.zero_grad()
        # Update for net1 (Ulam)
        net1_randpts = randpts
        V_field = net1(net1_randpts)
        net1_randpts = rollout(net1,net1_randpts)  
        U_net = Ulam(randpts, net1_randpts)
        L1 = ColumnOTLoss.apply(U_net)
        if L1.item() <= initial_L1*percent:
            print(f"Early stopping at iteration {i}, Loss: {L1.item()}")
            break
        L1.backward()
        optimizer1.step()
        loss1.append(L1.item())  # Directly use .item() for scalar value

        if i % 500 == 0:
            print(f'Iteration {i}, Loss(Ulam): {L1.item()}')
            if SHOW_PLOTS and i % 2000 == 0:
                x1 = randpts[0].clone().detach().reshape(1, 4)
                vals1 = [x1.detach().numpy().flatten()]  # ensure all entries are numpy arrays

                for _ in range(50):
                    x1 = rollout(net1,x1)
                    vals1.append(x1.detach().numpy().flatten())  # now all elements are uniform shape/type
                vals1 = np.array(vals1)
                fig, ax = plt.subplots(figsize=(10, 2), dpi=300)

                coeff_idx = 0
                ax.plot(randpts[:50,0], ".-", label="Ground Truth", c="black")
                ax.plot(vals1[:50,0], ".-", label="Trajectory Simulation")
             
                ax.legend(loc="best")

                #axes[-1].set_xlabel("Month(t)")

                plt.tight_layout()
                plt.show()

        
        

    training_seconds1 = time.perf_counter() - training_started
    with torch.no_grad():
        final_L1 = ColumnOTLoss.apply(Ulam(randpts, rollout(net1, randpts))).item()
    trial["methods"]["column_ot"] = {
        "initial_loss": initial_L1, "final_loss": final_L1,
        "loss_threshold": initial_L1*percent,
        "loss_history": np.asarray(loss1),
        "loss_curve": np.append(loss1, final_L1),
        "loss_iterations": np.arange(len(loss1)+1),
        "optimization_steps": len(loss1),
        "stopping_reason": "loss_tolerance" if len(loss1) < N_iters else "step_budget",
        "training_seconds": training_seconds1,
        "state_dict": {name: value.detach().cpu().numpy().copy()
                       for name, value in net1.state_dict().items()}}
    save_results()

    training_started = time.perf_counter()
    torch.manual_seed(seed)
    net2 = nn.Sequential(
                nn.Linear(4, 100),
                nn.Tanh(),
                nn.Linear(100, 100),
                nn.Tanh(),
                nn.Linear(100, 4))

    optimizer2 = optim.Adam(net2.parameters(),lr = 1e-3)
    net2.train()
    loss2 = []
    net2_randpts = randpts.clone()  # safe copy, avoid modifying original tensor


    im_true = invariant_measure(U_true)
    net2_randpts = rollout(net2,net2_randpts)
    U_net = Ulam(randpts, net2_randpts)
    im_net = invariant_measure(U_net)
    initial_L2 =  torch.linalg.norm(im_net - im_true, dtype=torch.float32).item()

    ######## Train measure matching
    for i in range(N_iters):
        # Zero gradients for each optimizer
        optimizer2.zero_grad()
        net2_randpts = randpts
        net2_randpts = rollout(net2,net2_randpts)
    
        U_net = Ulam(randpts, net2_randpts)
        im_net = invariant_measure(U_net)
        L2 =  torch.linalg.norm(im_net - im_true, dtype=torch.float32)
        if L2.item() <= initial_L2*percent:
            print(f"Early stopping at iteration {i}, Loss: {L2.item()}")
            break
        L2.backward()
        optimizer2.step()
        loss2.append(L2.item())

        if i % 500 == 0:
            print(f'Iteration {i}, Loss(measure): {L2.item()}')
            if SHOW_PLOTS and i % 2000 == 0:
                x1 = randpts[0].clone().detach().reshape(1, 4)
                vals1 = [x1.detach().numpy().flatten()]  # ensure all entries are numpy arrays

                for _ in range(50):
                    x1 = rollout(net2,x1)
                    vals1.append(x1.detach().numpy().flatten())  # now all elements are uniform shape/type
                vals1 = np.array(vals1)
                fig, ax = plt.subplots(figsize=(10, 2), dpi=300)

                coeff_idx = 0
                ax.plot(randpts[:50,0], ".-", label="Ground Truth", c="black")
                ax.plot(vals1[:50,0], ".-", label="Trajectory Simulation")
             
                ax.legend(loc="best")

                #axes[-1].set_xlabel("Month(t)")

                plt.tight_layout()
                plt.show()

        
     
        
     
        
    training_seconds2 = time.perf_counter() - training_started
    with torch.no_grad():
        final_L2 = torch.linalg.norm(invariant_measure(Ulam(randpts, rollout(net2, randpts))) - im_true).item()
    trial["methods"]["measure"] = {
        "initial_loss": initial_L2, "final_loss": final_L2,
        "loss_threshold": initial_L2*percent,
        "loss_history": np.asarray(loss2),
        "loss_curve": np.append(loss2, final_L2),
        "loss_iterations": np.arange(len(loss2)+1),
        "optimization_steps": len(loss2),
        "stopping_reason": "loss_tolerance" if len(loss2) < N_iters else "step_budget",
        "training_seconds": training_seconds2,
        "state_dict": {name: value.detach().cpu().numpy().copy()
                       for name, value in net2.state_dict().items()}}
    save_results()

    training_started = time.perf_counter()
    torch.manual_seed(seed)
    net3 = nn.Sequential(
                nn.Linear(4, 100),
                nn.Tanh(),
                nn.Linear(100, 100),
                nn.Tanh(),
                nn.Linear(100, 4))

    optimizer3 = optim.Adam(net3.parameters(),lr = 1e-3)
    net3.train()
    loss3 = []
    net3_randpts = randpts.clone()  # safe copy, avoid modifying original tensor


    net3_randpts = rollout(net3,net3_randpts)
    initial_L3 = torch.mean((net3_randpts - Trandpts)**2).item()

    ######## Train pointwise matching
    for i in range(N_iters):
        # Zero gradients for each optimizer
        optimizer3.zero_grad()
        net3_randpts = randpts
        net3_randpts = rollout(net3,net3_randpts)
    
        L3 = torch.mean((net3_randpts - Trandpts)**2)
        if L3.item() <= initial_L3*percent:
            print(f"Early stopping at iteration {i}, Loss: {L3.item()}")
            break
        L3.backward()
        optimizer3.step()
        loss3.append(L3.item())

        if i % 500 == 0:
            print(f'Iteration {i}, Loss(pointwise): {L3.item()}')
            if SHOW_PLOTS and i % 2000 == 0:
                x1 = randpts[0].clone().detach().reshape(1, 4)
                vals1 = [x1.detach().numpy().flatten()]  # ensure all entries are numpy arrays

                for _ in range(50):
                    x1 = rollout(net3,x1)
                    vals1.append(x1.detach().numpy().flatten())  # now all elements are uniform shape/type
                vals1 = np.array(vals1)
                fig, ax = plt.subplots(figsize=(10, 2), dpi=300)

                coeff_idx = 0
                ax.plot(randpts[:50,0], ".-", label="Ground Truth", c="black")
                ax.plot(vals1[:50,0], ".-", label="Trajectory Simulation")
             
                ax.legend(loc="best")

                #axes[-1].set_xlabel("Month(t)")

                plt.tight_layout()
                plt.show()

        
     
        
     
        
    training_seconds3 = time.perf_counter() - training_started
    with torch.no_grad():
        final_L3 = torch.mean((rollout(net3, randpts) - Trandpts)**2).item()
    trial["methods"]["pointwise"] = {
        "initial_loss": initial_L3, "final_loss": final_L3,
        "loss_threshold": initial_L3*percent,
        "loss_history": np.asarray(loss3),
        "loss_curve": np.append(loss3, final_L3),
        "loss_iterations": np.arange(len(loss3)+1),
        "optimization_steps": len(loss3),
        "stopping_reason": "loss_tolerance" if len(loss3) < N_iters else "step_budget",
        "training_seconds": training_seconds3,
        "state_dict": {name: value.detach().cpu().numpy().copy()
                       for name, value in net3.state_dict().items()}}
    save_results()

    ##### Evaluate the performance of the trained networks 
    x1 = torch.tensor(scaler.transform(coeffs[sample_size+1].reshape(1,-1)),dtype = torch.float).clone().detach().reshape(1, 4)
    vals1 = []
    for _ in range(len(coeffs)-1-sample_size):
        vals1.append(x1.detach().numpy().flatten())  # now all elements are uniform shape/type
        x1 = rollout(net1,x1)

    predicted_coeffs = scaler.inverse_transform(vals1)  

    x2 = torch.tensor(scaler.transform(coeffs[sample_size+1].reshape(1,-1)),dtype = torch.float).clone().detach().reshape(1, 4)
    vals2 = []
    for _ in range(len(coeffs)-1-sample_size):
        vals2.append(x2.detach().numpy().flatten())  # now all elements are uniform shape/type
        x2 = rollout(net2,x2)


    predicted_coeffs2 = scaler.inverse_transform(vals2)  


    x3 = torch.tensor(scaler.transform(coeffs[sample_size+1].reshape(1,-1)),dtype = torch.float).clone().detach().reshape(1, 4)
    vals3 = []
    for _ in range(len(coeffs)-1-sample_size):
        vals3.append(x3.detach().numpy().flatten())  # now all elements are uniform shape/type
        x3 = rollout(net3,x3)


    predicted_coeffs3 = scaler.inverse_transform(vals3)  


    net1coeffs = scaler.inverse_transform(rollout(net1,torch.tensor(scaler.transform(coeffs[sample_size:]),dtype = torch.float)).detach().numpy())
    net2coeffs = scaler.inverse_transform(rollout(net2,torch.tensor(scaler.transform(coeffs[sample_size:]),dtype = torch.float)).detach().numpy())
    net3coeffs = scaler.inverse_transform(rollout(net3,torch.tensor(scaler.transform(coeffs[sample_size:]),dtype = torch.float)).detach().numpy())


    a, b = np.ones((len(coeffs)-sample_size-1,)) / (len(coeffs)-sample_size-1), np.ones((len(coeffs)-sample_size-1,)) / (len(coeffs)-sample_size-1)
    M1, M2 = ot.dist(coeffs[sample_size+1:], predicted_coeffs),ot.dist(coeffs[sample_size+1:], predicted_coeffs2)##
    _,G01 = ot.emd(a, b, M1,log = True)
    _,G02 = ot.emd(a, b, M2,log = True)
    M3 = ot.dist(coeffs[sample_size+1:], predicted_coeffs3)
    _,G03 = ot.emd(a, b, M3,log = True)
        #W2 ERRORS
    cost1W,cost2W = G01['cost']**(1/2),G02['cost']**(1/2)
    cost3W = G03['cost']**(1/2)

    cost1L = np.mean((net1coeffs[:-1]-coeffs[sample_size+1:])**2)**(1/2)
    cost2L = np.mean((net2coeffs[:-1]-coeffs[sample_size+1:])**2)**(1/2)
    cost3L = np.mean((net3coeffs[:-1]-coeffs[sample_size+1:])**2)**(1/2)


    print('COSTS (matrix, measure, pointwise W2; matrix, measure, pointwise RMSE):',
          cost1W, cost2W, cost3W, cost1L, cost2L, cost3L)


    reconstructed1 = Reconstruct_POD(modes,predicted_coeffs,mean) #this is how you reconstruct the full state based on coeffs 
    remapped1 = Remap(reconstructed1)
    reconstructed2 = Reconstruct_POD(modes,predicted_coeffs2,mean)
    remapped2 = Remap(reconstructed2)
    reconstructed3 = Reconstruct_POD(modes,predicted_coeffs3,mean)
    remapped3 = Remap(reconstructed3)

    recon = Reconstruct_POD(modes,coeffs[sample_size+1:],mean)
    remapped = Remap(recon)



    # Store each trial separately; a plotting file can average maps/metrics over seeds.
    for method, predicted, one_step, w2_error, rmse_error, predicted_map in (
            ("column_ot", predicted_coeffs, net1coeffs, cost1W, cost1L, remapped1),
            ("measure", predicted_coeffs2, net2coeffs, cost2W, cost2L, remapped2),
            ("pointwise", predicted_coeffs3, net3coeffs, cost3W, cost3L, remapped3)):
        trial["methods"][method].update({
            "predicted_coeffs": predicted,
            "one_step_coeffs": one_step[:-1],
            "w2": float(w2_error), "one_step_rmse": float(rmse_error),
            "sst_mae_map": ma.mean(abs(remapped - predicted_map), axis=0).filled(np.nan)})
    trial["complete"] = True
    save_results()
    print(f"Saved trial {trial_index+1}/{len(TRIAL_SEEDS)} to {OUTPUT_PICKLE}", flush=True)

    if SHOW_PLOTS:
        ylabels = ["First POD coefficient", "Second POD coefficient", "Third POD coefficient"]

        fig, axes = plt.subplots(3, 1, figsize=(10, 6), dpi=300, sharex=True)

        for i, ax in enumerate(axes):
            coeff_idx = i
            ax.plot(coeffs[sample_size+1:sample_size+51, coeff_idx], ".-", label="Ground Truth", c="black")
            ax.plot(predicted_coeffs[:50, coeff_idx], ".-", label="Matrix Matching")
            ax.plot(predicted_coeffs2[:50, coeff_idx], ".-", label="Measure Matching")
            ax.plot(predicted_coeffs3[:50, coeff_idx], ".-", label="Pointwise Matching")
            ax.set_ylabel(ylabels[i])
            if i == 0:
                ax.set_ylim(coeffs[:,coeff_idx].min()-400,coeffs[:,coeff_idx].max()+400)
            if i == 1 or i == 2:
                ax.set_ylim(coeffs[:,coeff_idx].min()-200,coeffs[:,coeff_idx].max()+200)
            if i == 0:
                ax.legend(loc="best")

        axes[-1].set_xlabel("Month (t)")

        plt.tight_layout()
        plt.show()


        lon_min, lon_max = -180, 180
        lat_min, lat_max = -90, 90
        extent = [lon_min, lon_max, lat_min, lat_max]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=300,
                                 gridspec_kw={'width_ratios': [1, 1, 1], 'wspace': 0.1})

        # First image
        im1 = axes[0].imshow(np.mean(abs(remapped - remapped1), axis=0),
                             origin='lower',  extent=extent,vmin=0, vmax=np.max(np.mean(abs(remapped - remapped2), axis=0))/2,cmap='plasma')
        axes[0].set_title("Markov Matrix Matching")#XXX Matching
        axes[0].set_xlabel("Longitude")
        axes[0].set_ylabel("Latitude")

        # Second image
        im2 = axes[1].imshow(np.mean(abs(remapped - remapped2), axis=0),
                             origin='lower',  extent=extent,vmin=0, vmax=np.max(np.mean(abs(remapped - remapped2), axis=0))/2,cmap='plasma')
        axes[1].set_title("Invariant Measure Matching")
        axes[1].set_xlabel("Longitude")
        #axes[1].set_ylabel("Latitude")

        # Third image
        im3 = axes[2].imshow(np.mean(abs(remapped - remapped3), axis=0),
                             origin='lower', extent=extent,vmin=0, vmax=np.max(np.mean(abs(remapped - remapped2), axis=0))/2,cmap='plasma')
        axes[2].set_title("Pointwise Matching")
        axes[2].set_xlabel("Longitude")

        # Add an axis for the colorbar beside the last plot
        cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.5])  # [left, bottom, width, height]
        cbar = fig.colorbar(im2, cax=cbar_ax)
        cbar.set_label("Mean Absolute Difference")

        plt.tight_layout(rect=[0, 0, 0.9, 1])  # Leave room on the right for colorbar
        plt.show()


    plt.close("all")
