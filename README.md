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

# 4. Model Architecture

![Major design of the architecture, including the ](/image.png)

Our model follows the flow-matching framework, which underlies trecent state-of-the-art image generators. Whereas recent flow-matching models typically adopt a Diffusion Transformer (DiT) backbone, we use a U-Net, which we found more stable for learning the latent representation of Doppler spectrograms. The U-Net has three resolution levels, and the deepest level has 256 channels. At the bottleneck, we split these 256 channels into two branches: an identity branch, which encodes subject-specific characteristics, and a content branch, which encodes the action. Each branch is modulated by adaptive layer normalization (AdaLN) conditioned on both the timestep and its corresponding embedding: the identity embedding for the identity branch and the action embedding for the content branch. We train the network with the conditional optimal-transport (OT) probability path, regressing the velocity field, and generate samples by integrating the learned velocity field from noise to data.



# Experiments

## Data & Training

All experiments use leave-one-subject-out (LOSO) cross-validation over seven subjects. In each fold, one subject is held out completely: the generator and the identity and action probes are trained only on the other six. Subjects 8 and 10 are the same person and have only two recordings, so they are never trained on; they are kept as an extra unseen test subject, together with Midas S1.

| Dataset | Subject | Environment | No. recordings | Activities (A1–A6) | Role in fixed split | Held out in LOSO |
|---|:---:|---|:---:|:---:|:---:|:---:|
| RT-Pose | S1 | Indoor (Lab) | 5 | 0 / 0 / 1 / 2 / 1 / 1 | Train (LOSO)| ✓ |
| RT-Pose | S2 | Indoor (Lab) | 6 | 0 / 2 / 0 / 2 / 0 / 2 | Train (LOSO)| ✓ |
| RT-Pose | S3 | Indoor (Lab) | 9 | 2 / 4 / 0 / 1 / 2 / 0 | Train (LOSO)| ✓ |
| RT-Pose | S4 | Outdoor (Roof) | 1 | 0 / 0 / 0 / 1 / 0 / 0 | Train (LOSO)| ✓ |
| RT-Pose | S5 | Outdoor (Roof) | 6 | 4 / 1 / 1 / 0 / 0 / 0 | Train (LOSO)| ✓ |
| RT-Pose | S6 | Indoor (Studio) | 2 | 0 / 0 / 0 / 0 / 0 / 2 | Train LOSO| ✓ |
| RT-Pose | S7 | Indoor (Studio) | 9 | 1 / 3 / 0 / 1 / 2 / 2 | **Downstream Test** | ✓ |
| RT-Pose | S8 | Indoor (Studio) | 2 | 0 / 0 / 0 / 0 / 2 / 0 | **Downstream Test** | ✓ |
| Midas | S1 | Indoor (Lab) | 1 | 0 / 0 / 0 / 1 / 0 / 0 | **Downstream Test** | — |
| **Total (train, LOSO split)** | **6 subjects / 8 in total** | **3 environments** | **36** | **7 / 10 / 2 / 8 / 5 / 7** | | |




### TI (IWR6843) dataset

All experiments use leave-one-subject-out (LOSO) cross-validation over all ten subjects. In each fold, one subject is held out completely: the generator and the identity and action probes are trained only on the other nine subjects. Every subject performs each of the six activities four times. 

| Dataset | Subject | No. recordings | Activities (A1–A6) | Role | Held out in LOSO |
|---|---|---|---|---|---|
| TI | S1 | 24 | 4 / 4 / 4 / 4 / 4 / 4 | Train (LOSO) | ✓ |
| TI | S2 | 24 | 4 / 4 / 4 / 4 / 4 / 4 | Train (LOSO) | ✓ |
| TI | S3 | 24 | 4 / 4 / 4 / 4 / 4 / 4 | Train (LOSO) | ✓ |
| TI | S4 | 24 | 4 / 4 / 4 / 4 / 4 / 4 | Train (LOSO) | ✓ |
| TI | S5 | 24 | 4 / 4 / 4 / 4 / 4 / 4 | Train (LOSO) | ✓ |
| TI | S6 | 24 | 4 / 4 / 4 / 4 / 4 / 4 | Train (LOSO) | ✓ |
| TI | S7 | 24 | 4 / 4 / 4 / 4 / 4 / 4 | Train (LOSO) | ✓ |
| TI | S8 | 24 | 4 / 4 / 4 / 4 / 4 / 4 | Train (LOSO) | ✓ |
| TI | S9 | 24 | 4 / 4 / 4 / 4 / 4 / 4 | Train (LOSO) | ✓ |
| TI | S10 | 24 | 4 / 4 / 4 / 4 / 4 / 4 | Train (LOSO) | ✓ |
| **Total** | **10 subjects** | **240** | **40 / 40 / 40 / 40 / 40 / 40** | | |

A1–A6 = Falling, Jumping, Running, Sitting down, Standing up, Walking. Note that they are the action labels of TI dataset and are different from RT-Pose dataset.

**Sensor and preprocessing.** TI IWR6843ISK + DCA1000EVM, 60 GHz, 1 TX / 4 RX, 256 samples × 128 chirps per frame, 50 frames per recording (Zenodo 25006900, CC BY 4.0). Micro-Doppler spectrograms: range FFT → per-frame clutter removal → Doppler FFT → sum over RX → person tracking (±6 range bins) → central 64 Doppler bins (64 × 50), zero-padded in time to 64 × 64 with each sample's minimum.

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


# Qualitative Results

# RT-Pose dataset: (7-fold LOSO)



## 1. Main results (on 7 folds)

![Main results](RESULTSSSSSSSSSSSSS/Full_SAGE_LOSO/all_methods_fold3.png)

*Figure: Held-out subject S3, generated Doppler spectrograms. Columns: GT, Sim input, Transformer + action, Diffusion + action, SAGE, SAGE w/o sim. Rows: S3-20 / S3-21 / S3-22 / S3-23 (action 2), S3-24 (action 4), S3-25 (action 5).*

**Observations:**

- **Transformer + Action** collapses to a static spectrogram, even with action labels.
- **Diffusion + Action** recovers faint swings in some recordings (S3-20, S3-22), but most of the structure is lost.
- **SAGE** produces realistic swings and texture for every action, with or without the simulation input. This shows SAGE generates during training, consistent with its lowest MMD in all 7 folds.

---

## 2. Ablation: How does the simulation input influence the generation outcome?

| With simulation | Without simulation |
|:---:|:---:|
| ![With sim](RESULTSSSSSSSSSSSSS/figures_edit_ablation_WITH_SIMULATION/edit_grid_fold3_v5_cent05_s0_261205_seed0.png) | ![Without sim](RESULTSSSSSSSSSSSSS/figures_edit_ablation_NO_SIMULATION/edit_grid_fold3_v5_cent05_nosim_s0_seed0.png) |
| *Identity editing, held-out S3 (t0 = 0.5, v5_cent05_s0_261205, seed 1)* | *Identity editing, held-out S3 (t0 = 0.5, v5_cent05_nosim_s0, seed 1)* |

*Columns: Source (real), → null, → S1, → S2, → S4, → S5, → S7, → S9. Top row: target (real example); rows below: S3-20 to S3-23, action 2. "no a2" = the target subject has no recording of action 2.*

**Observations:**

- Most edits are nearly identical with and without simulation.
- Even where the target never performed the action (→ S1, → S4, → S9), which is where simulation should help most, it brings no visible benefit.
- → S9 fails in both: blurred with simulation, fragmented without. S9 has only two training recordings, both of one action.
- Consistent with the 7-fold metrics: **simulation is not needed**.

---

## 3. Ablation: How does the orthogonal constraint influence the generation outcome?

| No orthogonal constraint | With orthogonal constraint |
|:---:|:---:|
| ![No orth](RESULTSSSSSSSSSSSSS/figures_edit_ablation_NO_SIMULATION/edit_grid_fold3_v5_cent05_nosim_s0_no_orth_seed0.png) | ![With orth](RESULTSSSSSSSSSSSSS/figures_edit_ablation_NO_SIMULATION/edit_grid_fold3_v5_cent05_nosim_s0_seed0.png) |
| *Identity editing, held-out S3 (t0 = 0.5, v5_cent05_nosim_s0_no_orth)* | *Identity editing, held-out S3 (t0 = 0.5, v5_cent05_nosim_s0)* |

*Same layout as Section 2.*

**Orthogonal constraint: effect limited to artifacts**

- Little improvement on identity or action metrics (7 folds).
- Fold 3, → S5: fewer block artifacts with the constraint, consistent across 4 sampling seeds.
- Edits towards the other targets are nearly identical.

# TI dataset: identity editing results (10-fold LOSO)

**Setup:** edit_flow, t0 = 0.5; 5 splits × 5 probe seeds; 2 generation seeds
**Model:** `ti_nosim_noorth_s0` (no simulation, no orthogonal projection, action_only)
**Recognisable target:** real held-out recognition rate of the target ≥ 0.25
**Recognisable source:** p_ref ≥ 0.15 and ≥ 1.5 × stranger level

## Summary table

| Fold | Real source recognition | Stranger level | After null (generate / edit) | Action: real → null edit | Transfer ratio (recognisable targets) | Action: edit → target |
|---|---|---|---|---|---|---|
| 1 | **0.15** | 0.05 | 0.07 / 0.05 | 0.97 → 0.90 | 1.04 | 0.76 |
| 2 | **0.67** | **0.17** | **0.18** / 0.29 | 0.88 → 0.81 | 0.98 | 0.61 |
| 3 | 0.05 | 0.01 | 0.00 / 0.03 | 0.92 → 0.77 | 1.11 | 0.63 |
| 4 | **0.40** | **0.10** | 0.19 / **0.23** | 0.85 → 0.82 | 0.89 | 0.70 |
| 5 | 0.03 | 0.01 | 0.01 / 0.01 | 0.90 → 0.82 | 0.94 | 0.62 |
| 6 | **0.43** | **0.23** | **0.23** / 0.32 | 0.92 → 0.85 | 1.23 | 0.68 |
| 7 | 0.10 | 0.03 | 0.02 / 0.02 | 0.97 → 0.85 | 0.98 | 0.69 |
| 8 | **0.18** | 0.06 | 0.03 / 0.01 | 0.98 → 0.88 | 1.32 | 0.70 |
| 9 | **0.32** | **0.13** | **0.15** / 0.20 | 0.98 → 0.84 | 1.02 | 0.71 |
| 10 | 0.03 | 0.03 | 0.03 / 0.02 | 0.90 → 0.84 | 1.07 | 0.65 |
| **Mean ± std** | 0.24   | 0.16 | 0.20  | **0.93 ± 0.04 → 0.84 ± 0.03** | **1.06 ± 0.13** | **0.68 ± 0.04** |

Bold folds = recognisable source (1, 2, 4, 6, 8, 9). Identity removal is only meaningful on these six folds.




## The visualization of results. (TI dataset)

![Vis.](RESULTSSSSSSSSSSSSS/ti_eval/ti_identity_summary.png) 

Swap training separates identity from content, so replacing the identity with the null identity can achieve identity editing and removal. Generating with the null identity brings recognisable sources down to the stranger level, while editing a recording removes it only partially. Edit towards recognisable targets cluster around a transfer ratio of 1.0, with S6 the main failure case and S9 overestimated. Removing identity barely changes action recognition; injecting a new identity costs more, consistently across all folds and well above chance.

## The visualization of results. (RT-pose dataset)

![Vis.](RESULTSSSSSSSSSSSSS/rtpose_eval/rtpose_identity_summary.png) 



##  TRansformer on TI: generated samples (10-fold LOSO)

Each panel shows one real recording per activity of the held-out subject (left) and the samples generated by the action-conditioned diffusion baseline for two seeds (right). Only the 50 real frames are shown.

<table>
  <tr>
    <td align="center"><b>Fold 1 (S1 held out)</b><br><img src="SAGE_TI_runs/Transformer_s0_ACTION/fold_1/check_test.png" width="400"></td>
    <td align="center"><b>Fold 2 (S2 held out)</b><br><img src="SAGE_TI_runs/Transformer_s0_ACTION/fold_2/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 3 (S3 held out)</b><br><img src="SAGE_TI_runs/Transformer_s0_ACTION/fold_3/check_test.png" width="400"></td>
    <td align="center"><b>Fold 4 (S4 held out)</b><br><img src="SAGE_TI_runs/Transformer_s0_ACTION/fold_4/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 5 (S5 held out)</b><br><img src="SAGE_TI_runs/Transformer_s0_ACTION/fold_5/check_test.png" width="400"></td>
    <td align="center"><b>Fold 6 (S6 held out)</b><br><img src="SAGE_TI_runs/Transformer_s0_ACTION/fold_6/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 7 (S7 held out)</b><br><img src="SAGE_TI_runs/Transformer_s0_ACTION/fold_7/check_test.png" width="400"></td>
    <td align="center"><b>Fold 8 (S8 held out)</b><br><img src="SAGE_TI_runs/Transformer_s0_ACTION/fold_8/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 9 (S9 held out)</b><br><img src="SAGE_TI_runs/Transformer_s0_ACTION/fold_9/check_test.png" width="400"></td>
    <td align="center"><b>Fold 10 (S10 held out)</b><br><img src="SAGE_TI_runs/Transformer_s0_ACTION/fold_10/check_test.png" width="400"></td>
  </tr>
</table>

## Diffusion baseline on TI: generated samples (10-fold LOSO)

Each panel shows one real recording per activity of the held-out subject (left) and the samples generated by the action-conditioned diffusion baseline for two seeds (right). Only the 50 real frames are shown.

<table>
  <tr>
    <td align="center"><b>Fold 1 (S1 held out)</b><br><img src="SAGE_TI_runs/Diffusion_s0_ACTION/fold_1/check_test.png" width="400"></td>
    <td align="center"><b>Fold 2 (S2 held out)</b><br><img src="SAGE_TI_runs/Diffusion_s0_ACTION/fold_2/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 3 (S3 held out)</b><br><img src="SAGE_TI_runs/Diffusion_s0_ACTION/fold_3/check_test.png" width="400"></td>
    <td align="center"><b>Fold 4 (S4 held out)</b><br><img src="SAGE_TI_runs/Diffusion_s0_ACTION/fold_4/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 5 (S5 held out)</b><br><img src="SAGE_TI_runs/Diffusion_s0_ACTION/fold_5/check_test.png" width="400"></td>
    <td align="center"><b>Fold 6 (S6 held out)</b><br><img src="SAGE_TI_runs/Diffusion_s0_ACTION/fold_6/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 7 (S7 held out)</b><br><img src="SAGE_TI_runs/Diffusion_s0_ACTION/fold_7/check_test.png" width="400"></td>
    <td align="center"><b>Fold 8 (S8 held out)</b><br><img src="SAGE_TI_runs/Diffusion_s0_ACTION/fold_8/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 9 (S9 held out)</b><br><img src="SAGE_TI_runs/Diffusion_s0_ACTION/fold_9/check_test.png" width="400"></td>
    <td align="center"><b>Fold 10 (S10 held out)</b><br><img src="SAGE_TI_runs/Diffusion_s0_ACTION/fold_10/check_test.png" width="400"></td>
  </tr>
</table>




##  SAGE on TI: generated samples (10-fold LOSO)

Each panel shows one real recording per activity of the held-out subject (left) and the samples generated by the action-conditioned diffusion baseline for two seeds (right). Only the 50 real frames are shown.

<table>
  <tr>
    <td align="center"><b>Fold 1 (S1 held out)</b><br><img src="SAGE_TI_runs/ti_nosim_noorth_s0/fold_1/check_test.png" width="400"></td>
    <td align="center"><b>Fold 2 (S2 held out)</b><br><img src="SAGE_TI_runs/ti_nosim_noorth_s0/fold_2/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 3 (S3 held out)</b><br><img src="SAGE_TI_runs/ti_nosim_noorth_s0/fold_3/check_test.png" width="400"></td>
    <td align="center"><b>Fold 4 (S4 held out)</b><br><img src="SAGE_TI_runs/ti_nosim_noorth_s0/fold_4/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 5 (S5 held out)</b><br><img src="SAGE_TI_runs/ti_nosim_noorth_s0/fold_5/check_test.png" width="400"></td>
    <td align="center"><b>Fold 6 (S6 held out)</b><br><img src="SAGE_TI_runs/ti_nosim_noorth_s0/fold_6/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 7 (S7 held out)</b><br><img src="SAGE_TI_runs/ti_nosim_noorth_s0/fold_7/check_test.png" width="400"></td>
    <td align="center"><b>Fold 8 (S8 held out)</b><br><img src="SAGE_TI_runs/ti_nosim_noorth_s0/fold_8/check_test.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Fold 9 (S9 held out)</b><br><img src="SAGE_TI_runs/ti_nosim_noorth_s0/fold_9/check_test.png" width="400"></td>
    <td align="center"><b>Fold 10 (S10 held out)</b><br><img src="SAGE_TI_runs/ti_nosim_noorth_s0/fold_10/check_test.png" width="400"></td>
  </tr>
</table>






