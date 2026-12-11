# Multi-scale land-use change modelling considering scale sensitivity

## Source code

- [01 Preprocessing](src/01_preprocessing)
- [02 Multiscale matching and CA](src/02_multiscale_matching_and_CA)
- [03 Random forest](src/03_random_forest)
- [04 Accuracy assessment](src/04_accuracy)
- [05 Raster tools](src/05_raster_tools)

## Configuration and parameters

- [Path and parameter settings](config/paths.example.json)
- [Environment](environment.example.yml)
- [Model parameters (Table S1)](parameters/Supplementary_Table_S1.md)
- [CA transition matrix](parameters/CA_transition_matrix.csv)

The scripts use their own input/output paths; the example JSON is a reference. Step_08 requires a CUDA-compatible CuPy installation; the mask extraction script requires ArcPy.
