# Identity-Editing-of-Real-Radar

Hello, congrats, you found my repo! 👋

## Overview

Radar-based human sensing recognises daily activities such as walking, sitting down or falling from the micro-Doppler signatures of body motion, without cameras and in poor lighting. This makes it attractive for privacy-sensitive applications such as fall detection and ambient assisted living. However, models trained on some people often perform much worse on people they have never seen. This cross-subject gap arises because micro-Doppler signatures encode not only the activity, but also individual characteristics such as body size, limb proportions and gait style. As a result, a model can learn to recognise the people in its training set instead of the activity itself. 

The problem is amplified by the size of the radar datasets. Collecting labelled radar data, however, is costly. This leads to most of the datasets contain only a few dozen subjects, often with unbalanced activities per subject. Existing remedies include domain adaptation, which requires data from the target person; physics-based simulation, which has a large gap to real recordings; and generative data augmentation, which produces new samples but offers no control over whose motion is generated. None of these separates who performs an activity from what is being performed.


We address this with identity editing of real radar recordings. We propose SAGE, a conditional flow-matching model that separates identity from action in its latent representation and is trained with identity swapping. Given a recording of an unseen person, SAGE can remove their identity, replacing it with an anonymous one, or transfer it to another subject, while keeping the activity. We evaluate strictly under leave-one-subject-out cross-validation on two datasets, RT-Pose and a balanced TI IWR6843 dataset, so that every edited person is unseen during training.

Our contributions are:

A generative model that edits the identity of real micro-Doppler recordings from unseen subjects, removing or transferring identity while largely preserving the activity.
An evaluation protocol for identity editing with independent identity and action probes, including identity removal, transfer ratio and action preservation.
Evidence that SAGE matches a well-tuned diffusion baseline in generation quality with full data, and remains stable when training data are reduced to a quarter, where the diffusion baseline degrades.
An analysis showing that identity and action are partly entangled in micro-Doppler signatures: injecting an identity costs some action information.



Further in this project, I will compare **cross-subject generalisation performance** under a **LOSO (Leave-One-Subject-Out)** protocol.

For the downstream task, I plan to measure performance and the **probability of being judged as the source or the target identity** on extra fixed subjects, including:

- Subjects from **other datasets**
- Subjects from the **same dataset** that were never used in the LOSO split
- **Synthetic identities**

## Usage

> **Note:** do not run `sage_in_all.py` as a script. It contains training calls and can start training twice. Import the functions from `sage_funcs.py` instead, and run the experiment scripts directly.

### 1. Training

```python
exec(open("sage_funcs.py").read())
train_sage(results_dir="/path/to/your/model", folds=(7,), ...)
```

TI dataset (the data size is set with `KEEP_REPS`: `1` = 1/4 of the data, `1,2` = 1/2):

```bash
KEEP_REPS=1 FOLDS=1,2,3,4,5,6,7,8,9,10 python train_ti.py
```

### 2. Evaluation

```bash
python eval_all_methods.py                                   # RT-Pose
python eval_ti_generation.py --fold 1 --tag rep1 --sage_iter 5000 --diff_step 15000   # TI generation
python check_memorisation.py --fold 1 --space robust --pred_space raw --pred <pred_test_raw.npy>   # near-copy check
```

### 3. Plotting

```bash
python plot_all_methods.py
python plot_generation_summary.py --pattern "generation_with_baselines_rep1_fold*.json"
```

# 4. Model Architecture

![Architecture: a U-Net whose bottleneck is split into an identity branch and a content branch](image.png)

Our model follows the flow-matching framework, which underlies recent state-of-the-art image generators. Whereas recent flow-matching models typically adopt a Diffusion Transformer (DiT) backbone, we use a U-Net, which we found more stable for learning the latent representation of Doppler spectrograms. The U-Net has three resolution levels, and the deepest level has 256 channels. At the bottleneck, we split these 256 channels into two branches: a content branch (192 channels), which encodes the action, and an identity branch (64 channels), which encodes subject-specific characteristics. Each branch is modulated by adaptive layer normalization (AdaLN) conditioned on both the timestep and its corresponding embedding: the identity embedding for the identity branch and the action embedding for the content branch. We train the network with the conditional optimal-transport (OT) probability path, regressing the velocity field, and generate samples by integrating the learned velocity field from noise to data.

**Training.** Each iteration combines two parts in one model:

- **Flow matching on all samples**, conditioned on the subject's own identity, or on a learned *null identity* for a random subset. The null identity represents a generic person and is used for held-out subjects, who have no identity embedding.
- **Identity swapping on 25% of the batch**: a noisy recording of subject A (t ~ U(0.2, 0.8)) is conditioned on another training subject B, and frozen identity and action classifiers check that the one-step prediction looks like B and keeps the action. There is no ground truth for the swapped sample, so no flow-matching loss is used here.

**Inference.**

- **Generation:** start from pure noise and integrate from t = 0 to 1, conditioned on the action and the null identity.
- **Editing:** mix a held-out recording with noise (x = 0.5 · noise + 0.5 · recording, i.e. t0 = 0.5) and integrate from t = 0.5 to 1 with the target identity (a training subject, or the null identity). The source recording provides the action and its timing; the target identity provides who it looks like.

# Experiments

## Data & Training

### RT-Pose dataset

All experiments use leave-one-subject-out (LOSO) cross-validation over seven subjects (S1–S7). In each fold, one subject is held out completely: the generator and the identity and action probes are trained only on the other six. S4 has a single recording, so 6 of the 7 folds are usable for identity evaluation. Subjects 8 and 10 of the original release are the same person and have only two recordings, so they are never trained on; they are kept as an extra unseen test subject (S8 below), together with Midas S1.

| Dataset | Subject | Environment | No. recordings | Activities (A1–A6) | Role in fixed split | Held out in LOSO |
|---|:---:|---|:---:|:---:|:---:|:---:|
| RT-Pose | S1 | Indoor (Lab) | 5 | 0 / 0 / 1 / 2 / 1 / 1 | Train (LOSO) | ✓ |
| RT-Pose | S2 | Indoor (Lab) | 6 | 0 / 2 / 0 / 2 / 0 / 2 | Train (LOSO) | ✓ |
| RT-Pose | S3 | Indoor (Lab) | 9 | 2 / 4 / 0 / 1 / 2 / 0 | Train (LOSO) | ✓ |
| RT-Pose | S4 | Outdoor (Roof) | 1 | 0 / 0 / 0 / 1 / 0 / 0 | Train (LOSO) | ✓ |
| RT-Pose | S5 | Outdoor (Roof) | 6 | 4 / 1 / 1 / 0 / 0 / 0 | Train (LOSO) | ✓ |
| RT-Pose | S6 | Indoor (Studio) | 2 | 0 / 0 / 0 / 0 / 0 / 2 | Train (LOSO) | ✓ |
| RT-Pose | S7 | Indoor (Studio) | 9 | 1 / 3 / 0 / 1 / 2 / 2 | Train (LOSO) | ✓ |
| RT-Pose | S8 | Indoor (Studio) | 2 | 0 / 0 / 0 / 0 / 2 / 0 | **Downstream Test** | — |
| Midas | S1 | Indoor (Lab) | 1 | 0 / 0 / 0 / 1 / 0 / 0 | **Downstream Test** | — |
| **Total (LOSO split)** | **7 subjects** | **3 environments** | **38** | **7 / 10 / 2 / 7 / 5 / 7** | | |

Each RT-Pose recording has 298 frames.

### TI (IWR6843) dataset

All experiments use leave-one-subject-out (LOSO) cross-validation over all ten subjects. In each fold, one subject is held out completely: the generator and the identity and action probes are trained only on the other nine subjects (216 recordings). Every subject performs each of the six activities four times.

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

A1–A6 = Falling, Jumping, Running, Sitting down, Standing up, Walking. Note that these are the action labels of the TI dataset and are different from those of RT-Pose.

**Sensor and preprocessing.** TI IWR6843ISK + DCA1000EVM, 60 GHz, 1 TX / 4 RX, 256 samples × 128 chirps per frame, 50 frames per recording (Zenodo 25006900, CC BY 4.0). Micro-Doppler spectrograms: range FFT → per-frame clutter removal → Doppler FFT → sum over RX → person tracking (±6 range bins) → central 64 Doppler bins (64 × 50), zero-padded in time to 64 × 64 with each sample's minimum.

## Baselines and checkpoint selection

- **Diffusion + action:** EDM-style diffusion conditioned on the action only. Batch 4, learning rate 1e-4 annealed linearly to 0 over 36k steps, EMA 0.9999, a checkpoint every 3000 steps, 40 Karras sampling steps.
- **Transformer + action:** deterministic, so it can only output each activity's average.

**Checkpoint rule (fixed in advance, training data only).** For each model and data size, we use the latest checkpoint whose samples contain at most 10% near-copies of training data, determined on fold 1. A near-copy is a sample closer to a training recording than 95% of pairs of real training recordings; for unseen real data, about 5% is expected.

| Diffusion step (TI, full data, fold 1) | Samples | Near-copies |
|---|---|---|
| 12k | granular noise floor | – |
| 18k | clean | 0% |
| **21k (used)** | clean | **4%** (2–6% over 10 folds) |
| 24k | clean | 19% |
| 36k | clean | 69% |

SAGE converges (flat validation loss) and produces 0% near-copies with full data.

# SAGE Results

## Table 1. Ablation: editing quality (RT-Pose)

| Variant | Removal, edit ↓ | Transfer ratio (≈ 1) | Action kept ↑ |
|---|:---:|:---:|:---:|
| *Real recordings (reference)* | *0.59*¹ | *1.00* | *0.60* |
| SAGE (original: sim + orth) | 0.22 ± 0.22 | 1.19 | 0.54 |
| SAGE w/o sim | 0.23 ± 0.23 | 1.13 | 0.55 |
| **SAGE w/o sim, w/o orth (proposed)** | **0.17 ± 0.16** | **1.30** | **0.61** |

¹ *[Add the footnote: what the 0.59 reference measures.]*

## Table 2. Comparison with baselines (RT-Pose)

| Method | MMD² → held-out ↓ | MMD² → others | FID → held-out ↓ | FID → others | MAE | Temporal ratio (→ 1) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| *Real held-out → others (reference)* | – | *0.225 ± 0.095* | – | – | – | *1.00* |
| Simulated input (no model) | 0.940 ± 0.290 | 0.663 ± 0.241 | 2205 ± 2064 | 2100 ± 1888 | 0.280 | 1.36 ± 0.78 |
| Transformer | 1.055 ± 0.254 | 0.856 ± 0.137 | 69.0 ± 34.0 | 71.5 ± 20.5 | 0.130 | 0.09 ± 0.04 |
| Transformer + action | 1.068 ± 0.263 | 0.850 ± 0.185 | 75.8 ± 37.6 | 78.7 ± 32.9 | 0.131 | 0.08 ± 0.03 |
| Diffusion (fold 7 only) | 1.179 | 1.076 | 777.3 | 789.1 | 0.153 | 0.60 |
| Diffusion + action | 1.317 ± 0.178 | 1.037 ± 0.079 | 606.0 ± 159.0 | 605.7 ± 140.8 | 0.149 | 0.66 ± 0.17 |
| SAGE (sim + orth) | 0.295 ± 0.161 | 0.131 ± 0.077 | 13.0 ± 4.3 | 7.9 ± 4.8 | 0.176 | 1.20 ± 0.53 |
| SAGE w/o sim | **0.293 ± 0.169** | 0.147 ± 0.078 | **11.1 ± 4.1** | 8.2 ± 4.6 | 0.173 | 1.16 ± 0.57 |
| **SAGE w/o sim, w/o orth (proposed)** | 0.295 ± 0.158 | **0.137 ± 0.069** | 11.3 ± 4.4 | **7.7 ± 3.9** | **0.173** | **1.16 ± 0.57** |

*The RT-Pose diffusion checkpoint has not yet been checked with the near-copy rule used for TI.*

## Table 3. Effect of the orthogonality constraint (RT-Pose)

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
- **SAGE** produces realistic swings and texture for every action, with or without the simulation input, consistent with its lowest MMD in all 7 folds.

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
| **Mean, recognisable sources (6 folds)** | **0.36** | **0.12** | **0.14 / 0.18** | – | – | – |
| **Mean ± std, all 10 folds** | – | – | – | **0.93 ± 0.04 → 0.84 ± 0.03** | **1.06 ± 0.13** | **0.68 ± 0.04** |

Bold folds = recognisable source (1, 2, 4, 6, 8, 9). Identity removal is only meaningful on these six folds.

## The visualization of results. (TI dataset)

![Vis.](RESULTSSSSSSSSSSSSS/ti_eval/ti_identity_summary.png)

Swap training separates identity from content, so replacing the identity with the null identity can achieve identity editing and removal. Generating with the null identity brings recognisable sources down to the stranger level (0.14 vs 0.12), while editing a recording removes it only partially (0.36 → 0.18). Edits towards recognisable targets cluster around a transfer ratio of 1.0, with S6 the main failure case and S9 overestimated. Removing identity barely changes action recognition; injecting a new identity costs more, consistently across all folds and well above chance. Transfer strength and action loss are almost uncorrelated (r = 0.03), so the action cost is a fixed cost rather than a trade-off.

## The visualization of results. (RT-pose dataset)

![Vis.](RESULTSSSSSSSSSSSSS/rtpose_eval/rtpose_identity_summary.png)

Identity removal is strong on RT-Pose (S2 and S7 drop to 0). Transfer overshoots (≈ 1.35). Action accuracy: 0.60 (real) → 0.74 (edit to null) → 0.55 (edit to a target); with few recordings per subject, these values are noisy.

# TI dataset: generation quality (10-fold LOSO)

Generation from noise, conditioned on the action and the null identity (SAGE) or on the action only (diffusion, Transformer). No model has seen the test subject.

## Full training data

| TI, 10-fold mean | Real ref. | SAGE | Diffusion (21k) | Transformer | Better |
|---|---|---|---|---|---|
| MMD², identity-probe space ↓ | 0.038 | 0.132 | **0.080** | 0.915 | Diffusion (8/10) |
| MMD², action-probe space ↓ | ≈ 0 | 0.040 | **0.016** | 0.427 | Diffusion (8/10) |
| FID → held-out subject ↓ | 2.54 | 5.13 | 4.89 | 22.5 | on par |
| Temporal std ratio (→ 1) | 1 | **1.02** | 0.96 | 0.71 | SAGE (8/10) |
| MAE to paired recording ↓ | – | 0.0668 | **0.0622** | 0.0990 | Diffusion (mean) |
| MAE to activity mean ↓ | – | 0.0439 | **0.0389** | 0.0935 | Diffusion (mean) |

- With full data, a well-tuned diffusion model is slightly closer to real data than SAGE, but only in a narrow window of training steps (12k is noisy; 24k and later copy training data).
- Sampling SAGE with a random training identity instead of the null identity is worse in every fold (identity-probe MMD² 0.242, action-probe 0.123), so the gap is not explained by the null identity.

## 1/4 of the training data (data-size experiment)

**Hypothesis:** SAGE's advantage over diffusion grows as the training data shrinks. Both models are retrained on repetition 1 only (54 instead of 216 recordings per fold), with the same test sets and evaluation. Checkpoints follow the same rule: SAGE iteration 5000 (8% near-copies) and diffusion step 15k (2%; 18k already has 62%).

| TI, 10-fold mean | Real ref. | SAGE full | **SAGE 1/4** | Diffusion full | Diffusion 1/4 |
|---|---|---|---|---|---|
| MMD², identity-probe space ↓ | 0.038 | 0.132 | **0.123** | 0.080 | 0.591 |
| MMD², action-probe space ↓ | ≈ 0 | 0.040 | **0.035** | 0.016 | 0.535 |
| FID → held-out subject ↓ | 2.53 | 5.13 | **6.01** | 4.89 | 42.2 |
| Temporal std ratio (→ 1) | 1 | 1.02 | **1.01** | 0.96 | 1.17 |
| MAE to paired recording ↓ | – | 0.0668 | **0.0675** | 0.0622 | 0.0891 |
| MAE to activity mean ↓ | – | 0.0439 | **0.0466** | 0.0389 | 0.0689 |

- **SAGE is better than diffusion on every metric in all 10 folds** at 1/4 of the data, while staying close to its own full-data results.
- Diffusion samples at 15k still show the activity structure, but keep a visible background noise floor, which the metrics penalise heavily. With 1/4 of the data, diffusion has no checkpoint that is both clean and non-copying.
- Identity editing with the 1/4-data model has not been evaluated yet.

## Qualitative results

![Vis.](RESULTSSSSSSSSSSSSS/ti_eval/compare_fold3.png)

- SAGE reproduces each activity's micro-Doppler signature, and different seeds give clearly different samples.
- With the null identity, samples look alike across held-out subjects, as expected.
- Real recordings often have quiet segments at the start or end, while SAGE tends to fill the whole window.

## Visual results for all folds (1/4 data): Diffusion model and SAGE

![Vis.](SAGE_TI_runs/Diffusion_s0_ACTION_36k_rep1/step_15000/fold_3/check_test.png)

Above is the visualisation from Diffusion baseline, while the figure below is from the output of SAGE. 

![Vis.](SAGE_TI_runs/ti_nosim_noorth_s0_rep1/fold_3/check_test.png)


Both models are trained on 1/4 of the training data (repetition 1 only) and sampled wth two seeds per activity. Both learned the activity structure. The difference is in the background. Diffusion samples keep a bright, grainy noise floor so the activity band has low contrast against the background. SAGE samples have a darker, cleaner background and a sharper activity band, closer to the real recording. This is consistent with the quantitative results: with 1/4 of the data, SAGE outperforms diffusion on every metric in all 10 folds. 


Visual results of SAGE and the diffusion baseline trained on 1/4 of the data, for all 10 folds, are provided in the supplementary material for anyone who wants to inspect them.

# Conclusions

1. **Identity control is the main contribution.** SAGE removes and transfers identity on held-out subjects on both datasets, keeping most of the action information.
2. **Generation quality is comparable with enough data.** On full TI, a well-tuned diffusion model is slightly closer to real data; SAGE matches FID and timing. On the small RT-Pose dataset, SAGE is clearly better.
3. **SAGE is more data-efficient.** With 1/4 of the TI training data, SAGE keeps its quality while diffusion falls behind in all 10 folds.
4. **Identity and action are partly entangled.** Injecting an identity costs action accuracy (0.84 → 0.68) and fidelity, consistent with identity being expressed through how a person moves.

# Next steps

- Identity editing with the 1/4-data model; near-copy check over all 10 folds at 1/4 data.
- 1/2 of the data (repetitions 1–2) for both models.
- Identity-conditioned diffusion (action + subject ID) with the same editing and evaluation.
- Near-copy check for the RT-Pose diffusion baseline.
- Downstream HAR on held-out subjects: real only vs real + generated.
