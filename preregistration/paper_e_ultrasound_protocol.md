# Paper E protocol — Can quantum machine learning detect breast cancer at a new hospital? A controlled, explainable test in breast ultrasound

**Status:** LOCKED — 12 Dec 2026 (BUS-BRA pilot and dry runs complete; no external label used). Lock record: `preregistration/paper_e_lock.json`.
**Created:** 2026-12-11.
**Lock condition:** status is `LOCKED`, the equivalence margin in §8 is filled from
the pilot (§11), and `preregistration/paper_e_lock.json` records the commit hash,
the SHA-256 of every split file and of the cached feature files.

Permitted while DRAFT: downloading the archives, auditing duplicates and burned-in
annotations, building label-blind feature caches for all cohorts, and the
development-internal pilot in §11 (BUS-BRA only). **Not permitted:** any head
trained or scored on BrEaST, BUSI or BUS-UCLM labels, or any inspection of
external-cohort performance. A breach voids confirmatory status for the affected
cohort and must be disclosed as exploratory.

Governing workspace: `papers/paper_e/` on branch `paper-e-ultrasound`.

## Why this protocol exists

Paper B found a null within one histopathology cohort: the bolt-on VQC head is not
selected by validation and does not beat its capacity-matched classical control.
Paper D asks whether that null survives magnification and stain shift within
BreakHis. Neither tests **site shift**: a model fitted at one hospital and applied,
unchanged, at others with different scanners, operators and populations.

The full-text census of the quantum-stream literature (Search B, 177 title/abstract
includes; `screening/Census_Coding.xlsx`) found ten breast-ultrasound studies with
quantum components. All ten train and evaluate within a single source; none applies
a frozen model to an external cohort, none reports probability calibration, and none
attributes predictions to circuit components. The only frozen external evaluation of
a quantum head in breast imaging (Scientific Reports 2025, mammography; census
B00043) reports no AUC advantage, no calibration and no capacity-matched control.

This paper therefore does **not** claim a first quantum ultrasound study. It claims a
controlled test of whether a quantum head contributes anything measurable — in
discrimination, calibration or attribution — when an ultrasound model leaves its
development site.

## Prior outcome knowledge

This declaration is not outcome-blind about the authors' earlier work. Known at
drafting:

- Paper B (Kaggle IDC, under review): VQC stages not selected by validation;
  matched Stage-B heads inconclusive (pooled ΔAUPRC +0.0045, TOST p = 0.163).
- Paper D (BreakHis, completed): frozen-encoder ΔAUPRC (VQC − MLP) −0.0085
  (corrected 95% interval −0.034 to +0.017); fine-tune +0.0000; within-cohort
  expected calibration error higher for the frozen VQC than the frozen MLP
  (0.228 ± 0.082 vs 0.135 ± 0.043).
- In both B and D, the encoder and 8-d compression were trained in Stage A with a
  classical (linear) head and then frozen, so the cached features were shaped for a
  classical head before any VQC saw them.
- Paper A multi-Z readout results on WBCD; the census findings above.

No ultrasound head has been trained or scored by the authors on any cohort named
here.

**What is new relative to B and D:** (i) a fitted model applied unchanged to
different hospitals, countries and scanners, rather than case-level folds within one
archive; (ii) calibration and decision-threshold *transport* to unseen sites, not
within-cohort calibration; (iii) a classical Fourier-feature twin run as an
experimental arm (B and D cite classical surrogates only in discussion);
(iv) circuit-level attribution and its stability under shift; (v) a label-blind
encoder, so the features are not shaped for any head.

## 1. Research questions

1. **Primary (co-primary, two input regimes).** On a frozen, label-blind image
   representation, is the external discrimination (AUROC) of a VQC head equivalent
   to that of a capacity-matched classical MLP head when both are fitted on BUS-BRA
   and applied unchanged to BrEaST — (a) on whole images, where the model must find
   the evidence itself, and (b) on lesion regions of interest?
2. Is any difference specific to the quantum circuit, or reproduced by a classical
   Fourier-feature model with the same frequency spectrum?
3. Does the VQC head transport its probability calibration and its locked decision
   threshold across sites as well as the classical heads?
4. Do circuit-level attributions identify stable, prediction-relevant components,
   and are they stable across seeds and between development and external data?
5. Does the second main family of quantum models — a quantum kernel — behave
   differently from the variational head and from its classical kernel counterpart?
6. Does any quantum head gain an advantage when training data are scarce, the
   regime in which quantum benefit is most often claimed?

## 2. Cohorts and units

| Role | Cohort | Source | Licence | Unit of analysis |
|---|---|---|---|---|
| Development | **BUS-BRA** — 1,875 images, 1,064 patients (Brazil); 722 benign / 342 malignant patients (1,268 / 607 images), histology-labelled, no patient with mixed pathology; BI-RADS 2–5; four scanners (GE Logiq 7: 902, GE Logiq 5: 809, Toshiba Aplio 300: 139, U-Systems: 25 images) | Gómez-Flores et al., *Med Phys* 2024, doi:10.1002/mp.16812; Zenodo doi:10.5281/zenodo.8231412 (verified on download, 11 Dec 2026) | Permissive (MIT-style) licence in the archive, citation of the dataset article required; Zenodo lists CC BY 4.0 | Patient (grouped splits) |
| **Primary external** | **BrEaST** (BrEaST-Lesions_USG) — 256 patients, one scan each (Poland, 2019–2022); 154 benign, 98 malignant, 4 normal; 197 biopsy-confirmed, 55 by follow-up; four scanner models | Pawłowska et al., *Sci Data* 2024; The Cancer Imaging Archive | CC BY 4.0 | Patient (= image) |
| Secondary external | **BUSI** — 780 images, 600 patients (Egypt, 2018), GE LOGIQ E9 | Al-Dhabyani et al., *Data in Brief* 2020; doi:10.1016/j.dib.2019.104863 | No licence stated for images — confirm terms on the download page before use | Image (no patient IDs) |
| Stress set | **BUS-UCLM** — 683 images, 38 patients (Spain, 2022–2023), Siemens ACUSON S2000; 174 benign, 90 malignant, 419 normal images | Mendeley Data doi:10.17632/7fvgj4jsp7.3 | CC BY 4.0 | Patient (clustered) |

**Task.** Benign vs malignant classification of breast ultrasound images, malignant
as the positive class. Normal images are excluded from every cohort (BrEaST 4;
BUSI 133; BUS-UCLM 419) because the development cohort (BUS-BRA) contains lesion
images only; a model cannot be trained there to separate "cancer present" from "no
lesion". The paper states this boundary: the public data support malignancy
detection in an image known to contain a lesion, not population screening.

**Inputs (two co-primary regimes).**
- **Whole image (W):** the full ultrasound frame, letter-boxed to 224×224; no mask
  is used at any stage, so the model must locate the evidence itself.
- **Region of interest (R):** the lesion cropped from each cohort's reference mask
  bounding box with a fixed 10% margin, identically for all cohorts (diagnosis of a
  located lesion).

**Cohort rules (fixed 12 Dec 2026, before any feature extraction; implemented in
`papers/paper_e/scripts/build_manifests.py`, manifests hashed into the lock file).**
Survey of the downloads: `papers/paper_e/data/cohort_survey.md`.
- **Source copies.** BrEaST: TCIA release Dec-15-2023 (images-and-masks zip and
  clinical xlsx). BUSI: the original Cairo University page returned 404 on
  11 Dec 2026, so the Kaggle copy by aryashah2k (`Dataset_BUSI_with_GT`, original
  file names) is used; it contains 437 benign, 210 malignant and 133 normal images
  (780; the source article's table says 487 benign, the released files hold 437).
  BUS-UCLM: Mendeley v3. Archive SHA-256 values are recorded in
  `papers/paper_e/data/inspect_report.md` and enter the lock file.
- **BrEaST.** Exclude the 4 normal cases (252 remain: 154 benign, 98 malignant).
  ROI uses the tumour mask(s) only, never the 7 "other finding" masks. The reference
  standard is kept as a column (99 benign by biopsy, 55 benign by follow-up, 98
  malignant by biopsy) and a sensitivity analysis restricts to biopsy-confirmed cases.
- **BUSI.** Apply the issue list of Pawłowska et al. (Data in Brief 2023, PMC10293973;
  CSV doi:10.17632/k8t3gnx9h6.1, 587 rows covering all 780 images): exclude whole rows
  flagged axilla, needle or multiclass (duplicates carrying different labels);
  exclude Doppler images; in each remaining duplicate group keep only the
  lowest-numbered image (one image per lesion). Images with text, measurement,
  pictogram or overlay annotations are kept and flagged `marked`.
- **BUS-UCLM.** Exclude normal, Doppler (`Doppler` = Yes/Y) and `Combined` = Yes
  images. Patient = file-name prefix (38 patients). Images with on-screen marks
  (`Marks` = Yes) are kept and flagged `marked`. The mask colour (green benign, red
  malignant) is cross-checked against the label; any mismatch is reported and the
  image excluded before analysis.
- **Marked images (all external cohorts).** Primary analyses keep marked images; a
  pre-specified sensitivity analysis repeats the external outcomes on unmarked images
  only, because callipers and text can act as a shortcut to malignancy. BrEaST has no
  per-image mark flag; this is stated as a limitation.
- BreastMNIST, which is derived from BUSI, is not used anywhere.

**Cross-cohort leakage check.** Perceptual-hash (pHash, Hamming distance ≤ 6) all
ROI crops across cohorts; any cross-cohort near-duplicate is removed from the
external cohort and reported.

## 3. Development splits

BUS-BRA: the dataset authors' official five-fold partition (`5-fold-cv.csv`,
column `kFold`) is used unchanged. Verified on download: no patient (`Case`) is
split across test folds; test folds hold 376, 385, 366, 365 and 383 images. The
official inner split (`valid_k`) is **not** used: on download it placed 201–216
patients per fold in both its training and validation parts (images from the same
patient on both sides), which would make early stopping leak. Instead, within each
fold's training patients, a patient-grouped, label-stratified 15% inner validation
set is drawn once with seed 2026 (`check_busbra_folds.py`), written to
`papers/paper_e/data/splits/busbra_folds.csv`, hashed into the lock file, and
loaded, never regenerated. The SHA-256 of `5-fold-cv.csv` and
`bus_data.csv` enter the lock file. Using the published partition rather than one of
our own removes a design choice and allows comparison with other BUS-BRA studies. The **final model for external
scoring** of each head and seed is refit on all BUS-BRA patients with the locked
hyperparameters and the median early-stopping epoch from the five folds.

## 4. Representation (frozen, label-blind)

- Encoder: DINOv2 ViT-L/14 (openly downloadable, as in Paper C), weights frozen,
  never fine-tuned on any ultrasound label. Input 224×224 (whole image
  letter-boxed, or ROI crop), ImageNet normalisation, CLS token (1,024-d); features
  extracted separately for regimes W and R.
- Reduction: standardise then PCA to **8** components, fitted on BUS-BRA training
  data only (per fold for development, all BUS-BRA for the final model); external
  cohorts are only transformed.
- Rationale: an encoder trained with one head attached shapes the features for that
  head. A label-blind encoder plus unsupervised reduction gives every head the same
  starting point. A Paper-B-style Stage-A encoder is a declared secondary analysis
  for comparability with Papers B and D.

## 5. Arms (all on the same 8-d features)

| Arm | Definition |
|---|---|
| **H-LIN** | Logistic regression (L2, C = 1, class-balanced) on standardised features |
| **H-MLP** | Matched classical head as in Paper B E2b: LayerNorm(8) → Linear(8,8) → GELU → Linear(8,2); 106 trainable parameters (≥ H-VQC) |
| **H-VQC** | The Paper B/D circuit, unchanged (`src/models/vqc.py`, `VQCHead`; registry `papers/paper_d/config/circuit_registry.json`): LayerNorm(8) → angles = π·sigmoid(x) → RY angle encoding on 8 qubits (once, no re-uploading) → 2 layers of RY/RZ rotations with linear CNOT entanglement → ⟨Z⟩ on all 8 qubits → Linear(8,2). 66 trainable parameters. PennyLane `default.qubit`, backprop, exact expectations |
| **H-QK** | Fidelity quantum kernel: the same π·sigmoid angles, multiplied by a bandwidth factor λ, encoded by an IQP-style feature map (H, RZ(λθ_i), then RZZ(λ²θ_i·θ_{i+1}) on linear pairs, 2 repetitions); kernel k(x,x′) = squared overlap of exact state vectors; SVM with Platt scaling (fitted on patient-grouped 3-fold out-of-fold decision values, slope kept positive); C ∈ {0.1, 1, 10} and λ ∈ {0.1, 0.25, 0.5, 1} chosen jointly by 3-fold patient-grouped inner CV on the BUS-BRA training data (λ added after the pilot, see Amendments) |
| **H-RBF** | Classical counterpart of H-QK: RBF-kernel SVM with the same grouped Platt scaling on standardised features; C ∈ {0.1, 1, 10} and γ ∈ {scale, 0.01, 0.1, 1} chosen by the same grouped inner CV |
| **H-FOURIER** | Classical twin with the VQC's frequency spectrum (single RY encoding gives frequencies {−1, 0, 1} per angle): logistic regression on the tensor-product trigonometric basis {1, cos θ_i, sin θ_i} over the 8 encoding angles (3⁸ = 6,561 terms), standardised, L2-regularised with C = 1 (not tuned); plus a parameter-matched variant using a random subset of 66 terms |
| **C-UNENT** | H-VQC with all entangling gates removed (tests the entanglement claim of census B00043) |
| **C-SCRAMBLE** | H-VQC with circuit parameters randomly initialised and frozen; only the readout layer trained |
| **C-SHUFFLE** | H-VQC trained on permuted labels (null floor) |

Optimiser Adam; learning rates locked from the Paper B locked selection
(MLP 1e-3, VQC 1e-2); batch 64; maximum 200 epochs; early stopping on inner-validation
loss, patience 20; class-weighted cross-entropy over two logits. **Seeds: 10 per arm** (2026–2035).
No hyperparameter is tuned on any external cohort, and none is retuned per fold.

## 6. Prediction rule

For each arm, the scored prediction for an image is the mean predicted probability
over the 10 seed-specific final models (seed ensemble). Seed-level results are
reported as a secondary outcome.

## 7. Outcomes

**Co-primary.** ΔAUROC = AUROC(H-VQC) − AUROC(H-MLP) on BrEaST, (a) whole-image
regime W and (b) region-of-interest regime R.

**Secondary.**
1. ΔAUROC on BUSI (cleaned) and BUS-UCLM; ΔAUROC for H-VQC vs H-FOURIER (both
   variants) and vs H-LIN; controls C-UNENT, C-SCRAMBLE, C-SHUFFLE.
2. Calibration transport: expected calibration error (15 equal-mass bins), Brier
   score, calibration intercept and slope, on each external cohort.
3. Threshold transport: decision threshold locked on BUS-BRA out-of-fold
   predictions at sensitivity 0.90; external sensitivity and specificity at that
   threshold.
4. AUPRC; seed-to-seed standard deviation of AUROC per arm.
5. Internal (BUS-BRA out-of-fold) AUROC, reported to show the internal-to-external drop.
6. Quantum kernel: ΔAUROC(H-QK − H-RBF) and ΔAUROC(H-QK − H-VQC) on each external
   cohort, both regimes.
7. Data efficiency: H-LIN, H-MLP, H-VQC, H-QK and H-RBF are trained on label-stratified
   random subsets of 50, 100, 200 and 400 BUS-BRA patients (10 subset draws × 10 seeds;
   the "all patients" point is the final models) and scored on BrEaST. The PCA is the
   label-free one fitted on all BUS-BRA images; torch heads take a fixed number of
   optimiser steps equal to their full-data refit (no early stopping); sklearn heads use
   the same inner CV. Outcome: ΔAUROC(H-VQC − H-MLP) and ΔAUROC(H-QK − H-RBF) per size
   (seed ensemble within a draw, mean over draws) with a patient-level bootstrap 95%
   interval (1,000 resamples). `papers/paper_e/scripts/data_efficiency.py`.
6. Attribution (H-VQC only): exact Shapley values (all coalitions) of AUROC over circuit
   components, grouped (a) by layer — layer-1 rotations, layer-1 CNOT chain, layer-2
   rotations, layer-2 CNOT chain (4 groups) — and (b) by qubit — all trained rotations on
   qubit q (8 groups). Neutralisation by identity substitution (rotation angle set to
   zero; CNOT chain removed); encoding, LayerNorm and read-out are never neutralised.
   The circuit is re-simulated in torch and checked against the trained PennyLane model.
   Validation: deletion fidelity (AUROC drop when the top-ranked group is neutralised vs
   the mean over the other groups), rank stability across seeds (Kendall's W) and
   agreement between BUS-BRA (final models, in-sample) and each external cohort
   (Spearman ρ of seed-mean Shapley vectors). `papers/paper_e/scripts/circuit_attribution.py`.

## 8. Analysis and decision rules

- Paired comparisons use a patient-level bootstrap (2,000 resamples; image-level for
  BUSI; patient-clustered for BUS-UCLM) of the same images scored by both arms.
- **Equivalence margin δ = 0.030 AUROC** (fixed from the pilot, 12 Dec 2026: the median
  90% CI half-width of ΔAUROC(H-VQC − H-MLP) at BrEaST size was 0.0133 (R) and 0.0159 (W),
  below the 0.03 floor; `papers/paper_e/results/pilot/pilot_summary.md`). Equivalence is declared if the 90% bootstrap CI of ΔAUROC lies
  within (−δ, +δ) (two one-sided tests at α = 0.05).
- Pre-allowed outcomes, all reportable: **equivalent**; **VQC inferior** (95% CI
  upper bound < 0); **VQC superior** (95% CI lower bound > 0); **inconclusive**
  (none of these).
- Multiplicity: the two co-primary contrasts (W and R) are Holm-adjusted against
  each other at family-wise α = 0.05; secondary contrasts are Holm-adjusted within
  each outcome family and reported as such.
- A VQC advantage counts as quantum-specific only if it also holds against
  H-FOURIER and C-UNENT.

## 9. Reporting

Follow TRIPOD+AI for the prediction-model elements and CLAIM where applicable.
Report every arm and every cohort, including nulls. Report the BUSI cleaning flow,
the cross-cohort duplicate check, and the compute environment from
`requirements.lock.txt` / `docker/requirements-server.lock`.

## 10. What would change this protocol

Only a dated amendment made before any external-cohort label is used, stating what
changed and why, may alter cohorts, arms, outcomes, margin or decision rules.

## 11. Pilot (development-internal; permitted while DRAFT)

Uses BUS-BRA only, with its five grouped folds, in both input regimes. Purpose: fix the equivalence margin
and confirm feasibility; it does not test the hypothesis. Outputs: per-arm
out-of-fold AUROC and its seed SD; the correlation of H-VQC and H-MLP predicted
probabilities; the bootstrap CI half-width of ΔAUROC achievable at BrEaST's size
(simulated by resampling BUS-BRA out-of-fold predictions to n = 252, 98 positive);
run time per arm. The pilot results are disclosed in the paper as development-internal.

**Pilot results (12 Dec 2026; BUS-BRA out-of-fold, seed ensemble; disclosed as
development-internal).** ROI / whole-image AUROC: H-RBF 0.791 / 0.706, H-LIN 0.786 /
0.699, H-MLP 0.769 / 0.697, H-VQC 0.768 / 0.689, C-UNENT 0.754 / 0.693, H-FOURIER66
0.771 / 0.685, H-FOURIER 0.699 / 0.586, H-QK 0.714 / 0.607 before and 0.771 / 0.692
after the bandwidth amendment, C-SCRAMBLE 0.721 / 0.665, C-SHUFFLE 0.518 / 0.506. ΔAUROC(H-VQC − H-MLP) −0.001
(R) and −0.008 (W); correlation of their probabilities 0.978 (R) and 0.966 (W). Median
early-stopping epoch (refit epoch for the final models): H-VQC 42 (R) / 20 (W), H-MLP
86.5 / 24; 9 of 50 ROI H-MLP runs reached the 200-epoch limit (kept, reported). The
8-component bottleneck limits absolute discrimination for every head; this is a
property of the controlled design, stated in the paper.

## Amendments

None yet (pre-lock drafting changes are tracked in git).

- **12 Dec 2026 (pre-lock, BUS-BRA pilot only; no external label or feature used).**
  (1) H-QK gains a bandwidth factor λ ∈ {0.1, 0.25, 0.5, 1}, tuned jointly with C by
  the same grouped inner CV, because the pilot showed the fixed-bandwidth kernel
  trailing H-RBF (which tunes γ) by 0.08–0.10 AUROC, a set-up asymmetry rather than a
  quantum-versus-classical difference; λ = 1 (the original kernel) stays in the grid.
  (2) Locked values not previously written down are recorded in §5 (H-LIN C = 1;
  H-RBF γ grid; H-FOURIER C = 1, not tuned). (3) δ fixed at 0.030 (§8).
  Considered and not adopted: tuning H-FOURIER's C, a 1,024-d logistic reference, and
  a 300-epoch cap. Consequence stated in the paper: the full 6,561-term Fourier twin
  overfits at C = 1 (pilot AUROC 0.699 / 0.586), so the quantum-specificity check in §8
  relies chiefly on H-FOURIER66 and C-UNENT.
  Re-run of H-QK only (same folds and seeds): AUROC 0.771 (R) / 0.692 (W); ΔAUROC(H-QK −
  H-RBF) −0.020 / −0.014 (was −0.077 / −0.099); ΔAUROC(H-QK − H-VQC) +0.003 / +0.003.
  Selected λ: 0.1–0.5 in all 100 runs (λ = 1 never chosen); λ = 0.1 with C = 10, the
  corner of the grid, in 30 runs. The grid is not widened further; the corner selections
  are reported.

- **12 Dec 2026 (pre-lock; no external label or feature used).** Analysis code written
  and dry-run on BUS-BRA only: `fit_final_and_score.py`, `analyze_external.py`,
  `data_efficiency.py`, `circuit_attribution.py`; each refuses external data unless
  `paper_e_lock.py verify` passes. Specified in §7: data efficiency restricted to the
  five main heads with fixed optimiser steps; attribution by exact Shapley values with the
  four layer groups defined as above (replacing permutation sampling). In §8 a contrast
  can be both "equivalent" and significantly different (a real difference inside the
  margin); both are reported. Torch and logistic heads use class-weighted training, so
  their calibration intercepts are expected to be negative on cohorts with < 50%
  malignancy; the SVM heads use Platt scaling. This is reported, not corrected.
  Dry-run finding: at 50–100 training patients H-RBF's probabilities collapsed (AUROC
  0.47–0.54 on held-out BUS-BRA) while its decision function did not; libsvm's built-in
  Platt scaling uses ungrouped internal folds and can invert or flatten the ranking on
  small samples. Both SVM heads therefore use Platt scaling fitted on patient-grouped
  out-of-fold decision values with a positive slope (rank-preserving). The pilot's H-QK
  and H-RBF tasks were re-run with this calibration; δ (from H-VQC and H-MLP) is unaffected.
