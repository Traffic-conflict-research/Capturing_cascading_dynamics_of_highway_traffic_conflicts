# Highway Conflict Modeling with Spatio-Temporal Point Processes

## Overview

This repository is developed based on the work **Neural Spatio-Temporal Point Processes**. We extend and adapt the original framework for highway traffic conflict modeling, with a particular focus on capturing the spatio-temporal evolution of conflict risks in highway ramp areas.

Specifically, this project considers two representative highway regions:

- **Merging zone**
- **Diverging zone**

For each region, traffic conflicts are identified using three surrogate safety measures (SSMs):

- **ACT**
- **PSD**
- **DRAC**

Each SSM is evaluated under three different thresholds. Therefore, a total of:

\[
2 \times 3 \times 3 = 18
\]

models are trained in this study.

## Acknowledgement

Our code is built upon and modified from the implementation of **Neural Spatio-Temporal Point Processes**. We sincerely acknowledge the authors of the original work for providing the foundation for this implementation.

## Project Structure

The main workflow includes three steps:

1. Compile the required extension modules.
2. Train all spatio-temporal point process models.
3. Compute and visualize the learned intensity and density functions.

## Compilation

Before running the training scripts, please compile the required extension modules:

```bash
python setup.py build_ext --inplace
