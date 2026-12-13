# Data-Adaptive Learning of Dynamical Systems by Matching Transfer Operators and Invariant Measures

**Yinong Huang, Jonah Botvinick-Greenhouse, and Yunan Yang**

This repository contains the Python code for the paper. We use k-means clustering to partition observed states into Voronoi cells, then learn a vector field by matching either the invariant measure over the cells or the Markov matrix of transitions between them.

## Repository structure

- **[Synthetic Experiments](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Synthetic%20Experiments)** contains the Lorenz-63 and five-dimensional Lorenz-96 notebooks.
  - **[Noise-free Benchmark](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Synthetic%20Experiments/Noise-free%20Benchmark)** reconstructs both systems from clean trajectories using invariant measure and Markov matrix matching (Figures 5 and 8).
  - **[Comparison with Pointwise and SINDy](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Synthetic%20Experiments/Comparison%20with%20Pointwise%20and%20SINDy)** compares matrix matching, pointwise matching, and SINDy on noisy trajectories (Figures 10 and 11).
  - **[Error Computation](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Synthetic%20Experiments/Error%20Computation)** plots reconstructions from sparse, noisy data (Figures 6, 7, 12, and 13) and computes RMSE and W₂ across trials (Tables 2 and 3).
- **[Ablations](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Ablations)** includes the Lorenz-63 notebook that varies ε on uniform and adaptive meshes (Figure 16).
  - **[Lorenz_96:SST:Timing:Objective_ablation](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation)** contains scripts for mesh and timing benchmarks, 30-dimensional Lorenz-96, the loss comparison, and NOAA SST forecasting (Figures 4, 9, 14, 15, and 17).
- **[Sea Surface Temperature](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Sea%20Surface%20Temperature)** contains a separate comparison of matrix and invariant measure matching on SST data, along with two animations. For Figure 17 and Table 4, use the [SST scripts under Ablations](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation).
- **[Old Experiments](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Old%20Experiments)** archives earlier Lorenz-63 notebooks for reconstruction and sensitivity studies.

[Figures](#figures) · [Tables](#tables) · [Reproduction notes](#reproduction-notes) · [NOAA data](#noaa-data)

## Figures

Figure numbers follow the revised manuscript. Run each notebook through the indicated plotting cell, counting from **1** and including empty cells. For each script pair, the arrow (→) points from the experiment to the script that plots its results.

| Figure | Experiment | Code and plot location |
|:---|:---|:---|
| **1** | Lorenz-63 weights on a fixed 50-cell Voronoi mesh | [weight_Lorenz63.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/weight_Lorenz63.ipynb), cell 13 (`slopes_to_plot`) |
| **2** | Regularized Markov matrices for three values of ε | [weight_Lorenz63.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/weight_Lorenz63.ipynb), cell 15. See the [panel settings](#reproduction-notes). |
| **3a–c** | Density, convergence, and runtime for the transformed Arnold cat map | No code in this repository. See §5.2, Eq. (34). |
| **4** | Samples per cell on uniform and adaptive meshes for Lorenz-63 and Lorenz-96 | [cell_counts.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/cell_counts.py) → [plot_cell_counts.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/plot_cell_counts.py), first plot |
| **5a** | Clean Lorenz-63, invariant measure matching | [Plot-Clean_L63.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Noise-free%20Benchmark/Plot-Clean_L63.ipynb), cell 14 |
| **5b** | Clean Lorenz-96, invariant measure matching | [Plot-Clean_L96.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Noise-free%20Benchmark/Plot-Clean_L96.ipynb), cell 13 |
| **6** | Sparse, noisy Lorenz-63, measure vs. pointwise matching | [Plot-Lorenz-63-Measure-Matching-softplus.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Plot-Lorenz-63-Measure-Matching-softplus.ipynb), cell 14 |
| **7** | Sparse, noisy Lorenz-96, measure vs. pointwise matching | [Plot-Lorenz-96-Measure-Matching.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Plot-Lorenz-96-Measure-Matching.ipynb), cell 16 |
| **8a** | Clean Lorenz-63, Markov matrix matching | [Plot-Clean_L63.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Noise-free%20Benchmark/Plot-Clean_L63.ipynb), cell 15 |
| **8b** | Clean Lorenz-96, Markov matrix matching | [Plot-Clean_L96.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Noise-free%20Benchmark/Plot-Clean_L96.ipynb), cell 14 |
| **9** | Time per forward and backward pass for four Lorenz-63 training losses | [time_methods.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/time_methods.py) → [plot_timing.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/plot_timing.py) |
| **10** | Matrix, pointwise, and SINDy reconstructions from a noisy Lorenz-63 trajectory | [L63-Comparison.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Comparison%20with%20Pointwise%20and%20SINDy/L63-Comparison.ipynb), cell 17 |
| **11** | Matrix, pointwise, and SINDy reconstructions from a noisy Lorenz-96 trajectory | [L96-Comparison.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Comparison%20with%20Pointwise%20and%20SINDy/L96-Comparison.ipynb), cell 15 |
| **12** | Sparse, noisy Lorenz-63, matrix vs. pointwise matching | [Plot-Lorenz-63-Matrix-Matching-softplus.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Plot-Lorenz-63-Matrix-Matching-softplus.ipynb), cell 14 or 15 |
| **13** | Sparse, noisy Lorenz-96, matrix vs. pointwise matching | [Plot-Lorenz-96-Matrix-Matching.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Plot-Lorenz-96-Matrix-Matching.ipynb), cell 15 |
| **14a–b** | Lorenz-96 in 30 dimensions, with short trajectories in (a) and damping cross sections in (b) | [L96_high_dim.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/L96_high_dim.py) → [L96_high_dim_plot.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/L96_high_dim_plot.py). Use `trajectory_heatmap` (a) and `damping_cross_section` (b). |
| **15** | Lorenz-63 RMSE vs. noise level for six training objectives | [objective_ablation.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/objective_ablation.py) → [plot_objective_ablation.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/plot_objective_ablation.py), `objective_comparison` |
| **16** | Lorenz-63 RMSE vs. ε for adaptive and uniform meshes, with a pointwise baseline | [Lorenz63mat_Epsilon_Ablation_softplus.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz63mat_Epsilon_Ablation_softplus.ipynb), cell 17 (`metric = 1`) |
| **17** | NOAA sea surface temperature (SST) forecasts for the first four POD coefficients | [SST.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/SST.py) → [SST_plot.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/SST_plot.py), `trajectory_forecast` |

## Tables

The `Plot-` notebooks show representative runs. For Tables 2 and 3, use the files below to compute the mean and standard deviation of one-step RMSE and long-time Wasserstein distance (W₂) across trials.

| Table | Experiment | Code |
|:---|:---|:---|
| **1** | Ornstein–Uhlenbeck process in two and three dimensions, runtime and peak memory | [OU_finite_volume.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/OU_finite_volume.py) with `--no-plots` |
| **2** | Lorenz-63 (Fig. 6) | [Lorenz-63-Measure-Matching-softplus.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Lorenz-63-Measure-Matching-softplus.ipynb) |
| **2** | Lorenz-96 (Fig. 7) | [Lorenz-96-Measure-Matching.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Lorenz-96-Measure-Matching.ipynb) |
| **3** | Lorenz-63 (Fig. 12) | [Lorenz-63-Matrix-Matching-softplus.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Lorenz-63-Matrix-Matching-softplus.ipynb) |
| **3** | Lorenz-96, dimension 5 (Fig. 13) | [Lorenz-96-Matrix-Matching.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Lorenz-96-Matrix-Matching.ipynb) |
| **3** | Lorenz-96, dimension 30 (Fig. 14) | [L96_high_dim.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/L96_high_dim.py), final error summary |
| **4** | SST and POD forecast errors (Fig. 17) | [SST.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/SST.py) → [SST_plot.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/SST_plot.py) with `PRINT_ERROR_STATS = True` |

## Reproduction notes

The [experiment scripts](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation) read and write results relative to their own directory. Keep [Lorenz_63_matrix_matching.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/Lorenz_63_matrix_matching.py) in that folder. Figures 9 and 15 use it automatically. In these experiments, source cells index the columns, so `column_ot` implements the paper's row-wise optimal transport (OT) loss.

| Result | What to check |
|:---|:---|
| **Figs. 1–2** | The notebook uses α = 1/ε. Cell 13 plots slopes `[1, 5, 10]` for Fig. 1. In cell 15, set `slopes = [0.5, 2, 5]` and change the subplot grid from 1 × 4 to 1 × 3 for Fig. 2. Reuse the same partition for all three panels. |
| **Figs. 5–7 and Table 2** | The measure-matching notebooks train with `W2Loss.apply(im_net)`. Section 5.1 describes a Euclidean loss on the invariant measures. |
| **Figs. 5b and 8b** | For the paper's clean Lorenz-96 runs, set `N_iters = 5000` and use `subset_size = 500` for Fig. 5b or `200` for Fig. 8b. The notebook defaults to 200 cells and 10,000 iterations. |
| **Fig. 8a** | The clean Lorenz-63 notebook uses `ColumnOTLoss`. Section 5.4.1 specifies full-matrix OT. |
| **Fig. 11** | The paper stops at 5% of the initial loss. The notebook uses 2.5% in both training loops. |
| **Tables 2–3** | Both Lorenz-96 error notebooks contain interrupted runs. Rerun them before reading the statistics. For the 30-dimensional row of Table 3, use ten seeds in `TRAINING_SEEDS`. The script defaults to five. |
| **Fig. 15** | Set `N_ITERS = 20000` in `objective_ablation.py` for the paper's iteration cap. The script defaults to 50,000. |

## NOAA data

Figure 17 and Table 4 use the NOAA SST analysis of Reynolds et al. (2002), reduced to four modes by proper orthogonal decomposition (POD). Place the external file `sst.oisst.mon.mean.1982.nc` next to [SST.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/SST.py) and [SST_plot.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/SST_plot.py).

Use the first 449 months for training and the next 50 for testing. `SST.py` treats every month after month 449 as test data, so the manuscript's split requires 499 months in the input file.

`SST_plot.py` compares matrix matching, pointwise matching, and seasonal climatology. Figure 17 shows each method's trial with the lowest POD W₂. Table 4 summarizes all ten trials. [SST_Matrix_Measure_Comparison.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Sea%20Surface%20Temperature/SST_Matrix_Measure_Comparison.py) compares matrix and measure matching in a different experiment.
