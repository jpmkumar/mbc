# Paper E — pilot plan (two weeks)

Branch `paper-e-ultrasound`. Governing protocol:
`preregistration/paper_e_ultrasound_protocol.md` (DRAFT). Nothing in this plan
trains or scores a head on an external cohort.

## Week 1 — data and label-blind caches

### Day 1 — download into `data/raw/ultrasound/<cohort>/`

| Cohort | Where | How |
|---|---|---|
| BUS-BRA | Zenodo, doi:10.5281/zenodo.8231412 (CC BY 4.0) | Browser or `pip install zenodo_get && zenodo_get 10.5281/zenodo.8231412` |
| BrEaST | The Cancer Imaging Archive, collection *BrEaST-Lesions_USG* (CC BY 4.0) | Download the collection manifest from TCIA and fetch with the NBIA Data Retriever |
| BUSI | https://scholar.cu.edu.eg/?q=afahmy/pages/dataset | Browser; record the terms of use shown on the page in `data/raw/ultrasound/busi/TERMS.txt` |
| BUSI issue list | Mendeley Data doi:10.17632/k8t3gnx9h6.1 | Browser; CSV of duplicates / annotations |
| BUS-UCLM | Mendeley Data doi:10.17632/7fvgj4jsp7.3 (CC BY 4.0) | Browser |

If a site blocks the server, download on the Mac and copy:
`scp -r <folder> kumar_24phd0656@10.30.161.62:~/mbc/data/raw/ultrasound/<cohort>/`

Record in `papers/paper_e/data/MANIFEST.md`: source, version/DOI, download date,
file count and SHA-256 of each archive. Raw data stay out of git.

### Days 2–3 — audit (label-blind)

`papers/paper_e/scripts/audit_cohorts.py`
- Per cohort: images, patients, class counts, image sizes, scanner fields where given.
- Reconcile counts with the source papers (BUS-BRA 1,875/1,064; BrEaST 256;
  BUSI 780; BUS-UCLM 683/38). Note: the BUSI paper's text gives 487 benign, but
  its totals and the 2023 issue letter imply 437 — record which the files show.
- BUSI cleaning per protocol §2 → `busi_clean_ids.csv` and a cleaning flow table.
- Burned-in annotation screen: flag images with text, calipers or pictograms
  (BUSI from the issue CSV; other cohorts by a simple OCR/edge heuristic plus a
  visual check of a random 50 per cohort) → report rates per cohort.
- ROI crops from mask bounding boxes, 10% margin → `data/processed/ultrasound/roi/`;
  letter-boxed whole images (no mask) → `data/processed/ultrasound/whole/`.
- Cross-cohort pHash duplicate check → `cross_cohort_duplicates.csv`.

### Days 4–5 — features (label-blind)

`papers/paper_e/scripts/extract_dinov2.py`
- DINOv2 ViT-L/14, frozen, CLS token, for every image in every cohort in both
  regimes (whole image W and ROI R), on the A4000 (minutes, not hours).
- Save `results/features/<cohort>_dinov2_vitl14.pt` with image IDs, patient IDs and
  labels kept in a separate file not loaded by any external analysis until lock.
- Record SHA-256 of each feature file for the lock manifest.

### Day 5 — splits

Use the official BUS-BRA test folds (`kFold`; verified 11 Dec: 0 patients split).
The official `valid_k` inner splits are NOT patient-grouped (201–216 patients on both
sides per fold), so `papers/paper_e/scripts/check_busbra_folds.py` draws a
patient-grouped, stratified 15% inner validation set per fold (seed 2026) and writes
`papers/paper_e/data/splits/busbra_folds.csv` + SHA-256.

## Week 2 — development-internal pilot (BUS-BRA only)

### Days 6–8 — heads

`papers/paper_e/scripts/run_heads_busbra_cv.py`
- Per fold and per regime (W, R): PCA(8) on the training fold; train H-LIN, H-MLP,
  H-VQC, H-QK, H-RBF, H-FOURIER (full and parameter-matched), C-UNENT,
  C-SCRAMBLE, C-SHUFFLE; 10 seeds.
- Data-efficiency dry run on one fold: training subsets of 50/100/200/400 patients
  to time the full curve.
- Reuse `src/models/vqc.py` `VQCHead` with the Paper D registry settings
  (8 qubits, 2 layers, RY encoding, linear CNOT, full Z readout; 66 parameters) so
  the circuit is identical to Papers B and D; `default.qubit` + backprop.
- Heads run on CPU (8-d inputs); parallelise seeds over the 24 cores. Benchmark one
  VQC fold first with `scripts/benchmark_vqc_backend.py`.

### Days 9–10 — pilot outputs → margin

`papers/paper_e/scripts/pilot_summary.py`
1. Out-of-fold AUROC per arm, mean and seed SD.
2. Correlation of H-VQC and H-MLP out-of-fold probabilities.
3. Per regime, bootstrap CI half-width of ΔAUROC(H-VQC − H-MLP) after resampling out-of-fold
   predictions to BrEaST's size (n = 252, 98 positive), 2,000 resamples.
4. Wall-clock per arm per fold.
5. Attribution dry run: layer-group and qubit-group Shapley on one fold; check
   convergence of the permutation estimate.

**Margin rule (write into the protocol before lock):** δ = the larger of 0.03
AUROC and the 90% CI half-width from item 3, rounded up to the next 0.005. If the
half-width exceeds 0.06, BrEaST alone cannot support an equivalence claim; record
this and make the BrEaST + BUSI pooled contrast co-primary by amendment before lock.

### Lock (end of week 2)

1. Fill δ and any amendment in the protocol; set Status `LOCKED`.
2. Write `preregistration/paper_e_lock.json`: commit hash, protocol SHA-256, split
   SHA-256s, feature-file SHA-256s, `requirements.lock.txt` SHA-256.
3. Commit, tag `paper-e-lock`, push. Optionally post the protocol to OSF.
4. Only then run `score_external.py` once per cohort.

## Risks to watch

- BUS-BRA label definition: confirm benign/malignant comes from pathology, not
  BI-RADS alone; drop cases without a definitive label.
- BrEaST: 55 of 256 cases are confirmed by follow-up rather than biopsy — keep them
  (pre-specified) and report a biopsy-only sensitivity analysis.
- Shared server: run inside `tmux`; agree GPU time with the administrator; the
  server reported a pending restart.
