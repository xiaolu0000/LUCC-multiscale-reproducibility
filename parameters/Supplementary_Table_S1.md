# Supplementary Table S1. Model parameters

| Component | Parameter | Setting in source code |
|---|---|---|
| Preprocessing | Input raster nominal resolution | 30 m (filename) |
| Preprocessing | Coarse window | 99 × 99 pixels |
| Preprocessing | Intermediate window | 33 × 33 pixels |
| Preprocessing | Training stride | 99 pixels |
| Preprocessing | Application stride | 33 pixels |
| Preprocessing | Input bands | 17 |
| Preprocessing | Missing-value code | -999 |
| Random forest | Predictor bands | 1–15 |
| Random forest | Label band | 17 (1-based) |
| Random forest | Number of trees | 150 |
| Random forest | Train/test split | 80/20 (proportional stratified random sampling by land-use class) |
| Random forest | Random state (split, subsampling and estimator) | 42 |
| Random forest | Training subset cap | 4,000,000 (main invocation); 800,000 (function default) |
| Random forest | Subsampling | Proportional stratified random sampling within the training set, without replacement; at least one sample per class |
| Random forest | Invalid label | -999 |
| t-SNE | Input dimensions | 15 |
| t-SNE | Output dimensions | 2 |
| t-SNE | Perplexity | min(30, N − 1) |
| t-SNE | Iterations | 1,000 |
| t-SNE | Random state | 42 |
| Spatial matching | Stratification intervals | (0.999, 1.585); (1.586, 2.197); (2.198, 2.995); (2.996, 4.086); (4.087, 5.549); (5.500, 8.000) |
| Spatial matching | Nearest neighbors | 3 |
| Spatial matching | Feature space | Original 15-dimensional features |
| Spatial matching | Distance metric | Euclidean |
| Spatial matching | Inverse-distance epsilon | 10⁻⁸ |
| Proportion allocation | Cells per intermediate window | 1,089 |
| CA | Land-use classes | 7 |
| CA | Neighborhood (batch invocation) | 5 × 5 |
| CA | Iterations (batch invocation) | 100 |
| CA | Neighborhood coefficients | 0.5, 0.4, 0.4, 0.4, 0.5, 0.5, 1.0 |
| CA | Inertia acceleration rate (default) | 0.1 |
| CA | Initial inertia (single-run routine) | 1, 1, 1, 1, 1, 1, 1 |
| CA | CuPy random seed | 100 |
| CA | Batch workers (main invocation) | 3 |
| CA | Transition matrix | [7 × 7 matrix](CA_transition_matrix.csv) |
| Markov | Observed years | 2010, 2020 |
| Markov | Projection year | 2030 |
| Accuracy | Overall accuracy | Correct pixels / valid pixels |
| Accuracy | Kappa | (p₀ − pₑ) / (1 − pₑ) |
| Accuracy | Strict multiclass FoM (FOM.py) | B / (A + B + C + D) |
| Accuracy | Binary change FoM (FOM.py) | (B + C) / (A + B + C + D) |
| Accuracy | FoM components | A: missed change; B: correct target class; C: wrong target class; D: false change |
| Accuracy | Raster evaluation mask | Positive finite class codes, excluding raster NoData |
| Accuracy | Proportion-based mcFoM (McFoM.py) | B / (A + B + C + D) |

Settings reflect the source code, not independently verified experimental runs.
