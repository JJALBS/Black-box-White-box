# White, Grey, and Black Box Model Comparison for a Water Tank System

This project compares white-box, grey-box, and black-box modelling approaches for predicting the liquid height response of a water tank system.

## Overview

The project uses experimental water tank data to estimate and evaluate three model types:

1. **White-box model**: a first-principles differential model based on the physical tank dynamics.
2. **Grey-box model**: a structured linear state-space model with partially known system structure.
3. **Black-box model**: a learned linear state-space model with minimal prior structural assumptions.

The comparison focuses on reconstruction, same-run future forecasting, and out-of-range prediction performance.

## Repository Structure

```text
.
├── data/                                           # Experimental water tank trial data
├── environment.yaml                               # Conda environment specification
├── experiment_model.py                            # Model implementations
└── first_principle_black_box_model_comparison.ipynb # Main experiment notebook
```

## Main Files

- `first_principle_black_box_model_comparison.ipynb`: main notebook for data preparation, model fitting, prediction, and performance comparison.
- `experiment_model.py`: contains the white-box, grey-box, and black-box model classes.
- `data/`: contains the recorded experimental trial data used in the notebook.
- `environment.yaml`: defines the Conda environment required to run the project.

## Environment Setup

Create the Conda environment from the project root directory:

```bash
conda env create -f environment.yaml
```

Activate the environment:

```bash
conda activate black_white_model_comparison
```

Launch Jupyter:

```bash
jupyter lab
```

Then open and run:

```text
first_principle_black_box_model_comparison.ipynb
```

## Notes

This repository is intended as a compact modelling study comparing different levels of prior knowledge in system identification for a water tank system.
