# Parameter-Identification-with-Data-Driven-Cells

Python code for the paper

> Yinong Huang, Jonah Botvinick-Greenhouse, and Yunan Yang.
> *Data-Adaptive Learning of Dynamical Systems by Matching Transfer Operators and Invariant Measures.*

The method learns a vector field by matching **transition statistics** instead of trajectories. It builds a data-adaptive Voronoi mesh (k-means), forms a regularized (partition-of-unity) Ulam matrix that is differentiable in the model parameters, and trains with one of two objectives:

- **Invariant-measure matching**, Eq. (10): compare dominant left eigenvectors of the transition matrices.
- **Markov-matrix matching**, Eqs. (8)–(9): compare full transition matrices (Frobenius, full OT, or row-wise OT).

Both are compared against the pointwise one-step loss, Eq. (33), and against SINDy.

---

## Repository layout

```
.
├── weight_Lorenz63.ipynb            # weights and regularized Ulam matrices
├── Synthetic Experiments/           # Lorenz-63 / Lorenz-96 experiments
│   ├── Noise-free Benchmark/
│   ├── Comparison with Pointwise and SINDy/
│   └── Error Computation/
├── Sea Surface Temperature/         # NOAA SST application
│   └── SST_Matrix_Measure_Comparison.py
├── LICENSE
└── README.md
```

---

## Where to find each figure and table

> **Note on file names.** The table gives the folder, and the file name where it is known, for each result.
> Entries marked ⚠️ should be checked against the repository and filled in with the exact script or notebook name before this README is committed.

### Section 3: Method

| Paper item | Description | Code |
|---|---|---|
| **Figure 1** | Soft-assignment weight function ψ_j^(ε) on the 50-cell Lorenz-63 Voronoi mesh for ε = 1, 0.2, 0.1 (Eq. 6) | `weight_Lorenz63.ipynb` |
| **Figure 2** | Regularized Markov matrices for ε = 2, 0.5, 0.2 (N = 70,000, Δt = 0.005, 50 cells) | `weight_Lorenz63.ipynb` |

### Section 4–5.2: Mesh construction

| Paper item | Description | Code |
|---|---|---|
| **Table 1** | Cost of a uniform-mesh invariant-measure computation for the OU process (d = 2, 3), PDE-based method of [17] | ⚠️ *not in the top-level listing; add path or note that it comes from the code of [17]* |
| **Figure 3** | Uniform vs. data-adaptive mesh on the transformed cat map, Eq. (34): (a) densities, (b) convergence, (c) efficiency | ⚠️ *add path* |
| **Figure 4** | Points-per-cell histograms, uniform vs. k-means mesh, Lorenz-63 (n = 64) and Lorenz-96 (n = 243) | ⚠️ *add path* |

### Section 5.3: Invariant-measure matching (`Synthetic Experiments/`)

| Paper item | Description | Code |
|---|---|---|
| **Figure 5** | Clean-data reconstruction, Lorenz-63 (learn ẋ) and Lorenz-96 d = 5 (learn forcing F) | `Noise-free Benchmark/` (invariant-measure scripts) |
| **Figures 6, 7** | Noisy, sparse data: measure matching vs. pointwise, Lorenz-63 (σ = 0.25, N = 500) and Lorenz-96 (σ = 0.2, N = 5·10³) | `Comparison with Pointwise and SINDy/` (invariant-measure scripts) |
| **Table 2** | RMSE and W₂ over 10 random initializations, measure vs. pointwise (Figs. 6–7) | `Error Computation/` (invariant-measure scripts) |

### Section 5.4: Markov-matrix matching (`Synthetic Experiments/`)

| Paper item | Description | Code |
|---|---|---|
| **Figure 8** | Clean-data reconstruction, Lorenz-63 (full-matrix W₂) and Lorenz-96 d = 5 (row-wise W₂) | `Noise-free Benchmark/` (Markov-matrix scripts) |
| **Figure 9** | Time per forward–backward pass: pointwise, Frobenius, row OT, full OT with 25/50/75 cells | ⚠️ *add path (likely a timing script or notebook)* |
| **Figure 10** | Noisy Lorenz-63 trajectory (σ = 0.3): matrix matching vs. pointwise vs. SINDy | `Comparison with Pointwise and SINDy/` |
| **Figure 11** | Noisy Lorenz-96 d = 5 (σ = 0.05): matrix matching vs. pointwise vs. SINDy | `Comparison with Pointwise and SINDy/` |
| **Figure 12** | Sparse noisy Lorenz-63 (N = 500, σ = 0.5): matrix matching vs. pointwise | `Comparison with Pointwise and SINDy/` |
| **Figure 13** | Sparse noisy Lorenz-96 d = 5 (N = 5·10³, σ = 0.2): matrix matching vs. pointwise | `Comparison with Pointwise and SINDy/` |
| **Figure 14** | Lorenz-96 d = 30, noisy data: (a) simulated trajectories, (b) learned damping function −xᵢ + 8 | `Comparison with Pointwise and SINDy/` ⚠️ *confirm d = 30 script name* |
| **Table 3** | RMSE and W₂ over 10 random initializations: Lorenz-63 (Fig. 12), Lorenz-96 d = 5 (Fig. 13), Lorenz-96 d = 30 (Fig. 14) | `Error Computation/` |
| **Figure 15** | RMSE vs. noise level σ for Frobenius / full-OT / row-OT (cell-index and cell-center costs) and pointwise | ⚠️ *add path (ablation; possibly under `Error Computation/`)* |
| **Figure 16** | RMSE vs. ε, unstructured vs. uniform mesh, with pointwise baseline | ⚠️ *add path (ablation; possibly under `Error Computation/`)* |

### Section 5.5: NOAA sea surface temperature (`Sea Surface Temperature/`)

| Paper item | Description | Code |
|---|---|---|
| **Table 4** | One-step POD RMSE, POD W₂, and one-step SST RMSE (°C) for matrix matching, pointwise matching, and seasonal climatology over 10 noisy trials | `SST_Matrix_Measure_Comparison.py` |
| **Figure 17** | Autonomous rollout of the four POD coefficients over the 50-month test period (seed with lowest POD W₂) | `SST_Matrix_Measure_Comparison.py` |

---

## Experiment settings used in the paper

These are the settings behind the figures, for checking that a script reproduces a given result. "Weights" is the choice of r_j: (5) is softplus, (6) is the hat function.

| Experiment | System | Objective | N | Cells n | Weights, ε | Noise σ | Figure |
|---|---|---|---|---|---|---|---|
| Clean | Lorenz-63 | Measure (learn ẋ) | 10⁴ | 10² | (6), 0.5 | none | 5a |
| Clean | Lorenz-96 d=5 | Measure (learn F) | 10⁴ | 5·10² | (6), 0.5 | none | 5b |
| Noisy | Lorenz-63 | Measure | 500 | 20 | (5), 1 | 0.25 | 6 |
| Noisy | Lorenz-96 d=5 | Measure | 5·10³ | 2·10² | (6), 20 | 0.2 | 7 |
| Clean | Lorenz-63 | Matrix (full W₂) | 10⁴ | 10² | (6), 0.5 | none | 8a |
| Clean | Lorenz-96 d=5 | Matrix (row W₂) | 10⁴ | 2·10² | (6), 0.5 | none | 8b |
| Noisy | Lorenz-63 | Matrix (W₂) | 5·10³ | 50 | (5), 0.25 | 0.3 | 10 |
| Noisy | Lorenz-96 d=5 | Matrix (row W₂) | 5·10³ | 2·10² | (6), 10 | 0.05 | 11 |
| Sparse | Lorenz-63 | Matrix (full W₂) | 500 | 20 | (5), 0.25 | 0.5 | 12 |
| Sparse | Lorenz-96 d=5 | Matrix | 5·10³ | 10² | (6), 10 | 0.2 | 13 |
| Sparse | Lorenz-96 d=30 | Matrix (row W₂, centroid cost) | 5·10³ | 10² | (5), 1 | 0.1 | 14 |
| Ablation | Lorenz-63 | Matrix, several objectives | 10³ | 20 | (5), 2 | 0–2 | 15 |
| Ablation | Lorenz-63 | Matrix, ε sweep | as Fig. 12 | 20 | (5), 0.01–2 | as Fig. 12 | 16 |
| SST | 4 POD modes | Matrix (row W₂, centroid cost) | 449 months | 30 | (5), 2 | 10% of coefficient std | 17, Table 4 |

Common training details: fully connected tanh network (three hidden layers of 100 nodes unless stated; two hidden layers for SST), Adam with learning rate 10⁻³, and training stopped once the loss falls below a fixed fraction of its initial value, so that objectives are compared at a similar level of convergence.

---

## Dependencies

Python 3 with NumPy, SciPy, scikit-learn (k-means / MiniBatch k-means), PyTorch, and a Wasserstein / optimal-transport library, plus Matplotlib for the figures. SINDy comparisons use the original formulation of [1]. Check the imports at the top of each script for the exact packages.

## Data

- Lorenz-63 and Lorenz-96 data are generated inside the scripts.
- The SST experiment uses the NOAA SST analysis of Reynolds et al. (2002), reduced to four POD modes. The first 449 monthly snapshots are used for training and the next 50 for testing.

## Citation

```bibtex
@article{huang2026dataadaptive,
  title   = {Data-Adaptive Learning of Dynamical Systems by Matching Transfer Operators and Invariant Measures},
  author  = {Huang, Yinong and Botvinick-Greenhouse, Jonah and Yang, Yunan},
  year    = {2026}
}
```

## License

MIT, see `LICENSE`.
