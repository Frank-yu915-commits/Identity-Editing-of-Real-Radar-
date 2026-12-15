# Identity-Editing-of-Real-Radar

Hello, congrats, you found my repo! 👋

## Overview

In this project, I compare **cross-subject generalisation performance** under a **LOSO (Leave-One-Subject-Out)** protocol.

For the downstream task, I plan to measure performance and the **probability of being judged as the source or the target identity** on extra fixed subjects, including:

- Subjects from **ambient datasets**
- Subjects from the **same dataset** that were never used in the LOSO split
- **Synthetic identities**

## Usage

### 1. Training

In `sage_in_all.py`, call `train_model` with your settings, for example:

```python
train_model(fold=7, model_path="/path/to/your/model", ...)
```

Then run:

```bash
python sage_in_all.py
```

### 2. Evaluation

```bash
python eval_all_methods.py
```

### 3. Plotting

```bash
python plot_all_methods.py
```


# SAGE Results

## Table 1. Ablation: editing quality

| Variant | Removal, edit ↓ | Transfer ratio (≈ 1) | Action kept ↑ |
|---|:---:|:---:|:---:|
| *Real recordings (reference)* | *0.59*¹ | *1.00* | *0.60* |
| SAGE (original: sim + orth) | 0.22 ± 0.22 | 1.19 | 0.54 |
| SAGE w/o sim | 0.23 ± 0.23 | 1.13 | 0.55 |
| **SAGE w/o sim, w/o orth (proposed)** | **0.17 ± 0.16** | **1.30** | **0.61** |

¹ *(footnote text not included in the source image)*

## Table 2. Comparison with baselines

| Method | MMD² → held-out ↓ | MMD² → others | FID → held-out ↓ | FID → others | MAE | Temporal ratio (→ 1) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| *Real held-out → others (reference)* | – | *0.225 ± 0.095* | – | – | – | *1.00* |
| Simulated input (no model) | 0.940 ± 0.290 | 0.663 ± 0.241 | 2205 ± 2064 | 2100 ± 1888 | 0.280 | 1.36 ± 0.78 |
| Transformer | 1.055 ± 0.254 | 0.856 ± 0.137 | 69.0 ± 34.0 | 71.5 ± 20.5 | 0.130 | 0.09 ± 0.04 |
| Transformer + action | 1.068 ± 0.263 | 0.850 ± 0.185 | 75.8 ± 37.6 | 78.7 ± 32.9 | 0.131 | 0.08 ± 0.03 |
| Diffusion (fold 7 only) | 1.179 | 1.076 | 777.3 | 789.1 | 0.153 | 0.60 |
| Diffusion + action | 1.317 ± 0.178 | 1.037 ± 0.079 | 606.0 ± 159.0 | 605.7 ± 140.8 | 0.149 | 0.66 ± 0.17 |
| SAGE (sim + orth) | 0.295 ± 0.161 | 0.131 ± 0.077 | 13.0 ± 4.3 | 7.9 ± 4.8 | 0.176 | 1.20 ± 0.53 |
| SAGE w/o sim | 0.293 ± 0.169 | 0.147 ± 0.078 | 11.1 ± 4.1 | 8.2 ± 4.6 | 0.173 | 1.16 ± 0.57 |
| **SAGE w/o sim, w/o orth (proposed)** | **0.295 ± 0.158** | **0.137 ± 0.069** | **11.3 ± 4.4** | **7.7 ± 3.9** | **0.173** | **1.16 ± 0.57** |

## Table 3. Effect of the orthogonality constraint

### A. Embedding separation

| Fold | Mean cos, orth | Mean cos, none | Closest pair, orth | Closest pair, none |
|:---:|:---:|:---:|:---:|:---:|
| 1 | −0.025 | −0.070 | 0.174 | 0.178 |
| 2 | −0.025 | −0.062 | 0.202 | 0.204 |
| 3 | −0.021 | −0.070 | 0.274 | 0.439 |
| 4 | −0.032 | −0.065 | 0.300 | 0.310 |
| 5 | −0.026 | −0.070 | 0.188 | 0.243 |
| 7 | −0.025 | −0.052 | 0.175 | 0.295 |
| 9 | −0.017 | −0.031 | 0.175 | 0.410 |
| **Mean** | **−0.024** | **−0.060** | **0.21** | **0.30** |

*Cosine similarity between subject embeddings after the projection; lower = more separated.*

### B. Effect on results

| Measure | Orth | None |
|---|:---:|:---:|
| MMD² → held-out ↓ | 0.292 | 0.293 |
| Removal, edit ↓ | 0.23 | 0.17 |
| Transfer ratio (≈ 1) | 1.13 | 1.30 |
| Action kept ↑ | 0.55 | 0.61 |

*Removal over evaluable folds; differences within run-to-run noise (≈ ±0.1).*
