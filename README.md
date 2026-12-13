# Parameter-Identification-with-Data-Driven-Cells

This repository contains Python code based on our work *Data-Adaptive Learning of Dynamical Systems by Matching Transfer Operators and Invariant Measures*. We learn a vector field by matching transition statistics rather than trajectories: a data-adaptive Voronoi mesh is built by k-means clustering, a regularized (partition-of-unity) Ulam matrix is formed so that it is differentiable in the model parameters, and the model is trained by matching either invariant measures or full Markov transition matrices. We include code to reproduce the figures and tables in the paper on the Lorenz-63 and Lorenz-96 systems and the NOAA sea surface temperature (SST) example.

- `weight_Lorenz63.ipynb`: Visualizes the partition-of-unity weights on a Voronoi mesh of the Lorenz-63 attractor (**Figure 1**) and the resulting regularized Markov matrices for different values of ε (**Figure 2**).
- `Synthetic Experiments`: Contains the experiments on the Lorenz-63 and Lorenz-96 systems.
  * `Noise-free Benchmark`: Reconstructs the dynamics from clean data using invariant measure matching (**Figure 5**) and Markov matrix matching (**Figure 8**).
  * `Comparison with Pointwise and SINDy`: Visual comparison of our approach with the pointwise one-step loss and SINDy on noisy and sparsely sampled data. This reproduces the invariant measure results in **Figures 6 and 7** and the Markov matrix results in **Figures 10 to 13**. The Lorenz-96 experiment with d = 30, in which we learn the damping term, corresponds to **Figure 14**.
  * `Error Computation`: Repeats the noisy experiments over 10 random neural network initializations and reports the one-step RMSE and the Wasserstein-2 error. This produces **Table 2** (invariant measure matching versus pointwise) and **Table 3** (Markov matrix matching versus pointwise).
- `Sea Surface Temperature`: Contains the application to the NOAA SST dataset.
  * `SST_Matrix_Measure_Comparison.py`: Reduces the SST fields to four POD modes, adds noise to the training coefficients, and predicts the SST evolution using Markov matrix matching and invariant measure matching, compared with pointwise matching and a seasonal climatology baseline. This produces **Figure 17** and **Table 4**.

<!-- TODO: fill in the exact scripts/notebooks for the items below, then delete this comment.
- Table 1 (cost of uniform meshes for the OU process), Figure 3 (uniform vs. data-adaptive mesh, cat map), Figure 4 (points-per-cell histograms for Lorenz-63/96): ______
- Figure 9 (wall-clock time of Frobenius / row OT / full OT losses): ______
- Figure 15 (RMSE vs. noise level for different matrix objectives), Figure 16 (RMSE vs. ε, unstructured vs. uniform mesh): ______
-->

The code in this repository can be used to reproduce the following comparison for reconstructing the Lorenz-63 system from noisy, sparsely sampled data (**Figure 12**).

<!-- Add image: ![lorenz](path/to/figure_12.png) -->

The following visualizes the regularized Markov matrices for different values of the weighting parameter ε (**Figure 2**).

<!-- Add image: ![matrices](path/to/figure_2.png) -->

The SST data are from the NOAA SST analysis of Reynolds et al. (2002). We use the first 449 monthly snapshots for training and the following 50 months for testing. For more details on the experimental setup (number of samples, number of cells, weighting parameter ε, and noise level for each experiment), please refer to the paper.
