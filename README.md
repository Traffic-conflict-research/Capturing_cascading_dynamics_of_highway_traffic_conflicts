# Highway Conflict Modeling with Neural Spatio-Temporal Point Processes

## Overview

This repository provides an implementation for modeling highway traffic conflicts using a neural spatio-temporal point process framework.

Our code is developed based on the original implementation of **Neural Spatio-Temporal Point Processes**. We modify and extend the original framework to analyze the spatio-temporal evolution of traffic conflict risks in highway ramp areas.

In this study, we focus on two representative highway regions:

- **Merging zone**
- **Diverging zone**

For each region, traffic conflicts are identified using three surrogate safety measures (SSMs):

- **ACT**
- **PSD**
- **DRAC**

Each SSM is evaluated under three different threshold settings. Therefore, the complete experimental setting includes:

\[
2 \times 3 \times 3 = 18
\]

trained models in total.

The goal of this project is to model both the temporal occurrence pattern and the spatial distribution of highway traffic conflicts. The learned model can be used to estimate temporal intensity functions and spatial conflict risk density fields.

---

## Acknowledgement

This repository is built upon the codebase of **Neural Spatio-Temporal Point Processes**. We sincerely acknowledge the authors of the original work for providing the foundation for this implementation.

Our modifications mainly focus on adapting the framework to highway traffic conflict data, including conflict sequences collected from highway merging and diverging zones under different surrogate safety measures and threshold settings.

---

## Experimental Settings

The experiments are conducted on two highway regions:

1. **Highway merging zone**
2. **Highway diverging zone**

For each region, three surrogate safety measures are used to identify traffic conflicts:

1. **ACT**
2. **PSD**
3. **DRAC**

For each surrogate safety measure, three thresholds are considered. As a result, the model is trained under 18 different configurations:

```text
2 highway regions × 3 surrogate safety measures × 3 thresholds = 18 models
