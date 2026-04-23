# Palmer Penguins Species Classification using PyCaret & AutoKeras

**Course:** 24679 — Deploying AI/ML Systems | Carnegie Mellon University

---

## Overview

A multi-class classification project that predicts **penguin species** (Adelie, Chinstrap, Gentoo) from morphological measurements using two AutoML frameworks — **PyCaret** (compares 14+ models automatically) and **AutoKeras** (neural architecture search). The Extra Trees Classifier, selected by PyCaret, achieved **98.63% test accuracy**.

---

## Results

### AutoML Model Comparison & Confusion Matrix

![Model Comparison](screenshots/model_comparison.png)

### Feature Analysis

![Feature Analysis](screenshots/feature_analysis.png)

---

## Model Leaderboard (PyCaret, 10-Fold Stratified CV)

| Rank | Model | Accuracy | AUC | F1 |
|------|-------|----------|-----|----|
| 1 | QDA | 99.41% | 1.000 | 99.37% |
| 2 | LDA | 98.82% | 1.000 | 98.76% |
| 3 | Logistic Regression | 98.24% | 0.9996 | 98.07% |
| **→4** | **Extra Trees (Selected)** | **98.24%** | **0.9990** | **98.15%** |
| 5 | Random Forest | 97.61% | 0.9968 | 97.60% |

**Selected model:** Extra Trees Classifier (tuned: `max_depth=6`, `max_features='log2'`, `n_estimators=190`)

**Final test performance:**
- Accuracy: **98.63%**
- AUC: **99.98%**
- Cross-validation F1: **97.52%**

---

## Features

| Feature | Range |
|---------|-------|
| Bill length (mm) | 33–58 |
| Bill depth (mm) | 13–21 |
| Flipper length (mm) | 174–231 |
| Body mass (g) | 2,850–6,000 |

**Preprocessing pipeline:** type inference → missing value imputation → dummy encoding → multicollinearity removal → normalization → transformation

---

## Interactive Predictor (Gradio)

A Gradio GUI with 4 sliders lets you adjust bill length, bill depth, flipper length, and body mass to get an instant species prediction — no code needed.

---

## Files

```
Palmer Penguins classification using PyCaret and Autokeras/
├── 24679_HW2_AUTOML_pycaret.ipynb      # PyCaret AutoML notebook
├── 24679_HW2_AUTOML_AutoKeras.ipynb    # AutoKeras neural search notebook
├── penguins-clean-train.csv            # Training dataset
├── penguinspred.pkl                    # Saved PyCaret model + pipeline
├── screenshots/                        # Output visualizations
└── HW2_AUTOML_aravi2_description.pdf   # Project report
```

---

## Setup

```bash
pip install pycaret autokeras gradio
```

Open either notebook in **Google Colab** (GPU recommended for AutoKeras) and run all cells.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| AutoML | PyCaret (scikit-learn backend) |
| Neural Architecture Search | AutoKeras (Keras/TensorFlow) |
| Interactive UI | Gradio |
| Dataset | Palmer Penguins (Adelie / Chinstrap / Gentoo) |
