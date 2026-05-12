# Highway Conflict Modeling with Neural Spatio-Temporal Point Processes

## Overview

This repository provides an implementation for modeling highway traffic conflicts using a neural spatio-temporal point process framework.

Our code is developed based on the original implementation of **Neural Spatio-Temporal Point Processes**. We modify and extend the original framework to analyze the spatio-temporal evolution of traffic conflict risks in highway ramp areas.

In this study, we focus on two representative highway regions:

- **Highway merging zone**
- **Highway diverging zone**

For each region, traffic conflicts are identified using three surrogate safety measures (SSMs):

- **ACT**
- **PSD**
- **DRAC**

Each SSM is evaluated under three different threshold settings. Therefore, the complete experimental setting includes:

```text
2 highway regions × 3 surrogate safety measures × 3 thresholds = 18 models
```

The goal of this project is to model both the temporal occurrence pattern and the spatial distribution of highway traffic conflicts. The trained models can be used to estimate temporal intensity functions and spatial conflict risk density fields.

---

## Acknowledgement

This repository is built upon the codebase of **Neural Spatio-Temporal Point Processes**. We sincerely acknowledge the authors of the original work for providing the foundation for this implementation.

Our modifications mainly focus on adapting the framework to highway traffic conflict data, including conflict sequences collected from highway merging and diverging zones under different surrogate safety measures and threshold settings.

---

## Experimental Settings

The experiments are conducted on two highway regions:

1. **Merging zone**
2. **Diverging zone**

For each region, three surrogate safety measures are used to identify traffic conflicts:

1. **ACT**
2. **PSD**
3. **DRAC**

For each surrogate safety measure, three threshold values are considered. As a result, the model is trained under 18 different configurations:

```text
2 highway regions × 3 surrogate safety measures × 3 thresholds = 18 models
```

Each configuration corresponds to one `.npz` data file and one trained model.

An example data file is:

```bash
Data/Highway_merging_ACT_2.npz
```

where:

- `Highway` indicates highway conflict data;
- `merging` indicates the highway merging zone;
- `ACT` indicates the surrogate safety measure;
- `2` indicates the selected threshold.

---

## Requirements

The code is implemented in Python and relies on PyTorch and several scientific computing libraries.

A typical environment includes:

```text
Python
PyTorch
NumPy
SciPy
Matplotlib
Jupyter Notebook
```

Some data loading and batching functions rely on compiled extension modules. Therefore, the extension modules must be compiled before training.

---

## Running Instructions

Please follow the steps below to run the complete workflow.

### Step 1: Compile Extension Modules

Before training the models, first compile the required extension modules:

```bash
python setup.py build_ext --inplace
```

This step is necessary because some functions used for data loading and batch construction depend on compiled C/Cython extensions.

If this step is skipped, the program may raise an error similar to:

```text
ImportError: Please run `python setup.py build_ext --inplace`
```

---

### Step 2: Train All Models

After compiling the extension modules, grant execution permission to the model training script:

```bash
chmod +x run_all_model.sh
```

Then run:

```bash
./run_all_model.sh
```

This script trains all 18 models corresponding to different combinations of:

- Highway region;
- Surrogate safety measure;
- Threshold value.

Specifically, the 18 models come from:

```text
2 highway regions × 3 surrogate safety measures × 3 thresholds = 18 models
```

After the training process is completed, the trained models will be saved and can be used for temporal intensity computation and spatial density visualization.

---

### Step 3: Compute Temporal Intensity Functions

After all models have been trained, grant execution permission to the intensity computation script:

```bash
chmod +x run_all_intensity.sh
```

Then run:

```bash
./run_all_intensity.sh
```

This script computes and saves the learned temporal intensity functions for the trained models.

The temporal intensity function describes how the probability of future conflict occurrence evolves over time, conditioned on the historical conflict sequence.

---

## Intensity Computation Arguments

The script for computing temporal intensity functions supports several command-line arguments.

```python
def parse_args():
    parser = argparse.ArgumentParser(description="Compute and save intensity_all_all")

    parser.add_argument(
        "--name_data",
        type=str,
        default="ACT_3s",
        help="Name of the dataset, e.g., ACT_3s"
    )

    parser.add_argument(
        "--data_path",
        type=str,
        default="/home/wangtao/下载/NSTPP/Data/Highway_A_3.npz",
        help="Path to the input npz data file"
    )

    parser.add_argument(
        "--time_range",
        type=float,
        default=30,
        help="Time range for intensity computation. Default is 30"
    )

    parser.add_argument(
        "--dt",
        type=float,
        default=0.03,
        help="Time step for numerical computation. Default is 0.03"
    )

    return parser.parse_args()
```

The meaning of each argument is described below.

### `--name_data`

This argument specifies the name of the dataset or experimental configuration.

Example:

```bash
--name_data ACT_3s
```

### `--data_path`

This argument specifies the path to the input `.npz` data file.

Example:

```bash
--data_path /home/wangtao/下载/NSTPP/Data/Highway_merging_ACT_2.npz
```

Please make sure that the specified `.npz` file exists. Otherwise, the program may raise a `FileNotFoundError`.

### `--time_range`

This argument specifies the time range used for temporal intensity computation.

Default value:

```bash
--time_range 30
```

### `--dt`

This argument specifies the time step used for numerical computation.

Default value:

```bash
--dt 0.03
```

The value of `--dt` has a significant influence on the running speed.

A smaller `dt` means a finer temporal resolution, which can produce a smoother and more detailed intensity curve. However, it also increases the number of time steps and therefore leads to higher computational cost.

In other words:

```text
smaller dt  → finer temporal granularity  → slower computation
larger dt   → coarser temporal granularity → faster computation
```

Users may adjust `dt` according to the desired balance between computational efficiency and temporal resolution.

---

## Visualization

Two Jupyter notebooks are provided for visualizing the learned spatio-temporal conflict risk patterns.

### Temporal Intensity Visualization

```bash
time_intensity.ipynb
```

This notebook is used to visualize the learned temporal intensity function.

The temporal intensity function reflects how the risk of future conflict occurrence changes over time after previous conflict events. It can be used to analyze temporal excitation, decay patterns, and the evolution of conflict occurrence risk.

### Spatial Density Visualization

```bash
space_density.ipynb
```

This notebook is used to visualize the learned spatial density function.

The spatial density function describes the spatial distribution of conflict risk over the highway region. It can be used to examine where future conflicts are more likely to occur.

---

## Complete Example Workflow

A complete workflow is shown below.

```bash
# Step 1: Compile extension modules
python setup.py build_ext --inplace

# Step 2: Train all 18 models
chmod +x run_all_model.sh
./run_all_model.sh

# Step 3: Compute temporal intensity functions
chmod +x run_all_intensity.sh
./run_all_intensity.sh
```

After completing these steps, the learned temporal intensity functions and spatial density fields can be analyzed using:

```bash
time_intensity.ipynb
space_density.ipynb
```

---

## Data Format

The data are stored in `.npz` format.

Each `.npz` file corresponds to a specific experimental configuration, including:

- Highway region;
- Surrogate safety measure;
- Threshold value.

The naming convention generally follows the pattern:

```bash
Highway_<region>_<SSM>_<threshold>.npz
```

where:

- `<region>` can be `merging` or `diverging`;
- `<SSM>` can be `ACT`, `PSD`, or `DRAC`;
- `<threshold>` represents the threshold used to identify conflicts.

Example:

```bash
Data/Highway_merging_ACT_2.npz
```

---

## Notes

1. Please make sure that the data path specified in the running script is correct.
2. If the program raises a `FileNotFoundError`, check whether the `.npz` file exists and whether the path is correctly specified.
3. If the program raises an `ImportError` related to compiled extensions, run:

```bash
python setup.py build_ext --inplace
```

4. The parameter `--dt` directly affects the computational cost of intensity estimation. A smaller value provides finer temporal granularity but requires more computation time.
5. The notebooks `time_intensity.ipynb` and `space_density.ipynb` are used for visualizing the temporal intensity function and spatial density function, respectively.

---

## Summary

This project extends the Neural Spatio-Temporal Point Process framework to highway traffic conflict modeling. It supports the modeling and visualization of conflict risks in both highway merging and diverging zones under different surrogate safety measures and thresholds.

The complete workflow includes:

```text
compile extensions → train 18 models → compute intensity functions → visualize temporal and spatial risk patterns
```

The trained model can be used to analyze when and where future highway traffic conflicts are more likely to occur.
