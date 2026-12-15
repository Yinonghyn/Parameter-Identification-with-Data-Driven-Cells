# Data-Adaptive Learning of Dynamical Systems by Matching Transfer Operators and Invariant Measures

**Yinong Huang, Jonah Botvinick-Greenhouse, and Yunan Yang**

This repository contains the Python code for the paper. We use k-means clustering to partition observed states into Voronoi cells, then learn a vector field by matching either the invariant measure over the cells or the Markov matrix of transitions between them.

## Folders

- **[Synthetic Experiments](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Synthetic%20Experiments)** covers mesh benchmarks and Lorenz experiments with [clean data](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Synthetic%20Experiments/Noise-free%20Benchmark), [comparisons with SINDy](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Synthetic%20Experiments/Comparison%20with%20Pointwise%20and%20SINDy), and [error estimates](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Synthetic%20Experiments/Error%20Computation).
- **[Ablations](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Ablations)** compares [training objectives and runtimes](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation) and tests how mesh choice and ε affect Lorenz-63 reconstruction.
- **[Sea Surface Temperature](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Sea%20Surface%20Temperature)** compares matrix matching, pointwise matching, and seasonal climatology on NOAA data.
- **[Old Experiments](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/tree/main/Old%20Experiments)** archives earlier Lorenz-63 notebooks.

## Figures

Figure 5 uses invariant measure matching and Figure 8 uses matrix matching.

| Figure | Experiment | Files |
|---|---|---|
| 1–2 | Lorenz-63 cell weights and transition matrices | [weight_Lorenz63.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/101e4990cec5870972ac06fbac7046e119e097da/weight_Lorenz63.ipynb) (archived) |
| 3 | Transformed Arnold cat map | Code not included |
| 4 | Cell counts on uniform and adaptive meshes | [cell_counts.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/cell_counts.py) → [plot_cell_counts.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/plot_cell_counts.py) |
| 5a, 8a | Lorenz-63, clean data | [Plot-Clean_L63.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Noise-free%20Benchmark/Plot-Clean_L63.ipynb) |
| 5b, 8b | Lorenz-96, clean data | [Plot-Clean_L96.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Noise-free%20Benchmark/Plot-Clean_L96.ipynb) |
| 6 | Lorenz-63, measure vs. pointwise matching | [Plot-Lorenz-63-Measure-Matching-softplus.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Plot-Lorenz-63-Measure-Matching-softplus.ipynb) |
| 7 | Lorenz-96, measure vs. pointwise matching | [Plot-Lorenz-96-Measure-Matching.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Plot-Lorenz-96-Measure-Matching.ipynb) |
| 9 | Lorenz-63 forward and backward pass timing | [time_methods.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/time_methods.py) → [plot_timing.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/plot_timing.py) |
| 10 | Noisy Lorenz-63 with SINDy and pointwise baselines | [L63-Comparison.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Comparison%20with%20Pointwise%20and%20SINDy/L63-Comparison.ipynb) |
| 11 | Noisy Lorenz-96 with SINDy and pointwise baselines | [L96-Comparison.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Comparison%20with%20Pointwise%20and%20SINDy/L96-Comparison.ipynb) |
| 12 | Lorenz-63, matrix vs. pointwise matching | [Plot-Lorenz-63-Matrix-Matching-softplus.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Plot-Lorenz-63-Matrix-Matching-softplus.ipynb) |
| 13 | Lorenz-96, matrix vs. pointwise matching | [Plot-Lorenz-96-Matrix-Matching.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Plot-Lorenz-96-Matrix-Matching.ipynb) |
| 14 | Lorenz-96 trajectories and damping in 30 dimensions | [L96_high_dim.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/L96_high_dim.py) → [L96_high_dim_plot.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/L96_high_dim_plot.py) |
| 15 | Lorenz-63 RMSE vs. noise for six objectives | [objective_ablation.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/objective_ablation.py) → [plot_objective_ablation.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz_96%3ASST%3ATiming%3AObjective_ablation/plot_objective_ablation.py) |
| 16 | Lorenz-63 RMSE vs. ε by mesh type | [Lorenz63mat_Epsilon_Ablation_softplus.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Ablations/Lorenz63mat_Epsilon_Ablation_softplus.ipynb) |
| 17 | NOAA sea surface temperature forecasts | [SST.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Sea%20Surface%20Temperature/SST.py) → [SST_plot.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Sea%20Surface%20Temperature/SST_plot.py) |

## Tables

Tables 2 and 3 report one-step RMSE and long-time Wasserstein distance (W₂).

| Table | Experiment | Files |
|---|---|---|
| 1 | Ornstein–Uhlenbeck runtime and memory use | [OU_finite_volume.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/OU_finite_volume.py) |
| 2 | Lorenz-63, measure matching | [Lorenz-63-Measure-Matching-softplus.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Lorenz-63-Measure-Matching-softplus.ipynb) |
| 2 | Lorenz-96, measure matching | [Lorenz-96-Measure-Matching.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Lorenz-96-Measure-Matching.ipynb) |
| 3 | Lorenz-63, matrix matching | [Lorenz-63-Matrix-Matching-softplus.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Lorenz-63-Matrix-Matching-softplus.ipynb) |
| 3 | Lorenz-96, 5 dimensions | [Lorenz-96-Matrix-Matching.ipynb](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/Error%20Computation/Lorenz-96-Matrix-Matching.ipynb) |
| 3 | Lorenz-96, 30 dimensions | [L96_high_dim.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Synthetic%20Experiments/L96_high_dim.py) |
| 4 | NOAA forecast errors | [SST.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Sea%20Surface%20Temperature/SST.py) → [SST_plot.py](https://github.com/Yinonghyn/Parameter-Identification-with-Data-Driven-Cells/blob/main/Sea%20Surface%20Temperature/SST_plot.py) |
