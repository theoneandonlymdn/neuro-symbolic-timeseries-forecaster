# 📘 Neuro-Symbolic Time Series Forecasting  
### *Implementation & experiments for my Master Thesis*  
**Hybrid Neuro-Symbolic Time Series Forecasting for Interpretability and Accuracy**

---

## 📌 Overview

This repository contains the implementation and experimental framework used for my master thesis:

The project combines **three components**:

1. **VQ-VAE** — for symbolic encoding of univariate time series  
2. **Decision Tree** — for interpretable symbolic rule prediction  
3. **Residual MLP** — for boosting performance by predicting residual errors

These components form a **neuro-symbolic forecasting pipeline** combining interpretability (via symbolic rules) and accuracy (via residual modeling).

The repository contains **Jupyter notebooks** used to train, evaluate, and inspect each part of the system.

---

## 📁 Project Structure

```text
src/neuro_symbolic_forecast/
    models/          # VQ-VAE, Decision Tree, Residual model
    training/        # Trainers, optimization loops, hyperparameter search
    pipeline/        # Integral functions to use in end-to-end forecasting pipelines
    utils/           # Helpers, seeding, metrics, window sampling, etc.
    viz/             # Plotting & visualization utilities

notebooks/
    traffic_data_train_system.ipynb     # Example on traning components on traffic dataset
    inspect_rules.ipynb                 # Example on inspecting rules generated from a trainind decision tree
    inspect_vqvae_.ipynb                # Example on inspecting a trained vq_vae
    inspect_residual_boosting.ipynb     # Example on inspecting the behaviour of residual boosting in this system
    evaluate_baselines.ipynb            # Example on evaluation against baseline models

data/
    dataset files go here`
```


## 🛠️ Installation

### 1. Create and activate a conda environment

```bash
conda create -n neuroforecast python=3.11
conda activate neuroforecast
conda install numpy pandas scikit-learn pytorch matplotlib
```
### 2. Install this package in editable mode
From project root (where `pyproject.toml` is located):

```bash
pip install -e .
```

This makes the package available as:

```python
import neuro_symbolic_forecast
```

throughout notebooks and scripts.

## 📥 Dataset

Place the dataset files under a folder, e.g.:
```
datasets/
    traffic_data.csv
    ...

```

and then use this path while loading data.