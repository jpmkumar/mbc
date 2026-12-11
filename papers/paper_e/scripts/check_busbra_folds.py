#!/usr/bin/env python3
"""Paper E: BUS-BRA split file (protocol §3). Label use: only to stratify splits.

- Test folds: the dataset authors' official `kFold` column, verified to keep every
  patient (`Case`) in one fold.
- Inner validation (early stopping only): the official `valid_k` columns are NOT
  patient-grouped, so for each fold we draw a patient-grouped, label-stratified 15%
  inner validation set from that fold's training patients, seed 2026.

Writes papers/paper_e/data/splits/busbra_folds.csv with columns
  ID, Case, Pathology, test_fold, inner_val_fold1 .. inner_val_fold5
where inner_val_foldk is 1 (inner validation), 0 (training) or empty (test in fold k),
plus a .sha256 file and a short report. Re-running with the same inputs must give a
byte-identical file; the script checks this against an existing file and refuses to
overwrite a different one.

Usage (repo root):
  .venv/bin/python papers/paper_e/scripts/check_busbra_folds.py \
      --busbra data/raw/ultrasound/busbra/BUSBRA
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
INNER_FRACTION = 0.15


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grouped_stratified_sample(patients: pd.DataFrame, frac: float, rng: np.random.Generator) -> set:
    """Pick ~frac of patients per pathology class (patients, not images)."""
    chosen = set()
    for _, grp in patients.groupby("Pathology"):
        ids = np.sort(grp["Case"].to_numpy())
        k = int(round(len(ids) * frac))
        chosen.update(rng.choice(ids, size=k, replace=False).tolist())
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--busbra", default="data/raw/ultrasound/busbra/BUSBRA")
    ap.add_argument("--out", default="papers/paper_e/data/splits/busbra_folds.csv")
    args = ap.parse_args()
    root = Path(args.busbra)
    data = pd.read_csv(root / "bus_data.csv")
    folds = pd.read_csv(root / "5-fold-cv.csv")
    d = data[["ID", "Case", "Pathology"]].merge(folds[["ID", "kFold"]], on="ID", validate="1:1")
    if len(d) != len(data):
        raise SystemExit("ID mismatch between bus_data.csv and 5-fold-cv.csv")
    if (d.groupby("Case")["kFold"].nunique() > 1).any():
        raise SystemExit("official test folds split a patient — stop")
    if (d.groupby("Case")["Pathology"].nunique() > 1).any():
        raise SystemExit("a patient has mixed pathology — stop")

    d = d.rename(columns={"kFold": "test_fold"}).sort_values("ID").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    report = []
    for k in range(1, 6):
        train = d[d.test_fold != k]
        patients = train.groupby("Case", as_index=False)["Pathology"].first()
        inner = grouped_stratified_sample(patients, INNER_FRACTION, rng)
        col = f"inner_val_fold{k}"
        d[col] = pd.NA
        d.loc[d.test_fold != k, col] = d.loc[d.test_fold != k, "Case"].isin(inner).astype(int)
        tr_cases = set(d.loc[d[col] == 0, "Case"]); va_cases = set(d.loc[d[col] == 1, "Case"])
        assert not (tr_cases & va_cases), "inner split leaked a patient"
        te = d[d.test_fold == k]
        report.append(
            f"fold {k}: test {len(te)} img / {te.Case.nunique()} pts "
            f"(malignant pts {te.groupby('Case').Pathology.first().eq('malignant').sum()}); "
            f"inner-val {int((d[col] == 1).sum())} img / {len(va_cases)} pts; "
            f"train {int((d[col] == 0).sum())} img / {len(tr_cases)} pts"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.csv")
    d.to_csv(tmp, index=False)
    if out.exists() and sha256(out) != sha256(tmp):
        tmp.unlink()
        raise SystemExit(f"{out} exists with different content — refusing to overwrite (splits are locked)")
    tmp.replace(out)
    digest = sha256(out)
    out.with_suffix(".sha256").write_text(
        f"{digest}  {out.name}\n"
        f"{sha256(root / 'bus_data.csv')}  bus_data.csv\n"
        f"{sha256(root / '5-fold-cv.csv')}  5-fold-cv.csv\n"
    )
    print("\n".join(report))
    print(f"wrote {out}  sha256 {digest}")


if __name__ == "__main__":
    main()
