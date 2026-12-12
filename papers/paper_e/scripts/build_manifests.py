#!/usr/bin/env python
"""Paper E: build one image manifest per ultrasound cohort (pre-registered rules).

Inputs (data/raw/ultrasound/...): BUS-BRA, BrEaST, BUSI (Kaggle aryashah2k copy
+ Pawlowska et al. 2023 issue list, Mendeley 10.17632/k8t3gnx9h6.1), BUS-UCLM v3.

Rules (decided 12 Dec 2026, before any model output on these cohorts):
  all cohorts : normal (no-lesion) images excluded; label 1 = malignant, 0 = benign.
  BUS-BRA     : all 1,875 images; patient = Case; folds from data/splits/busbra_folds.csv.
  BrEaST      : one image per patient; ROI uses the tumour mask(s) only, never
                the "other" masks; verification (biopsy / follow-up) kept as a column.
  BUSI        : exclude Pawlowska Objection axilla / needle / multiclass (whole row);
                exclude Doppler images; duplicate groups -> keep the lowest-numbered
                image only. Images with text / measurement / pictogram / overlay are
                KEPT and flagged marked=1 (sensitivity analysis drops them).
  BUS-UCLM    : exclude Doppler (Yes/Y) and Combined=Yes images; patient = filename
                prefix; Marks=Yes kept and flagged marked=1. Mask colour (green benign,
                red malignant) is cross-checked against the label; mismatches are excluded.

Outputs: papers/paper_e/data/manifests/<cohort>.csv (included images),
<cohort>_excluded.csv (with reason), manifests.sha256 and manifest_summary.md.
Manifest columns: image_id, image_path, mask_path (';'-joined), label, label_name,
patient_id, marked (1/0/empty = unknown), plus cohort-specific extras.
Re-running on the same inputs gives byte-identical files; a differing existing
manifest is not overwritten unless --force.
"""
from __future__ import annotations

import argparse, glob, hashlib, os, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAW = Path("data/raw/ultrasound")
OUT = Path("papers/paper_e/data/manifests")
MARK_TOKENS = {"text", "measurement", "pictogram", "overlay"}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_csv_clean(path) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python")
    d.columns = [re.sub(r"[^A-Za-z0-9]", "", str(x)) for x in d.columns]
    return d


def only(pattern: str) -> Path:
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        sys.exit(f"expected exactly one match for {pattern}, found {hits}")
    return Path(hits[0])


def finish(inc: pd.DataFrame, exc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    inc = inc.sort_values("image_id").reset_index(drop=True)
    if inc.image_id.duplicated().any():
        sys.exit("duplicate image_id")
    for p in inc.image_path:
        if not Path(p).is_file():
            sys.exit(f"missing image {p}")
    for mp in inc.mask_path.fillna(""):
        for m in [x for x in mp.split(";") if x]:
            if not Path(m).is_file():
                sys.exit(f"missing mask {m}")
    exc = exc.sort_values("image_id").reset_index(drop=True) if len(exc) else exc
    return inc, exc


# ----------------------------------------------------------------------------- BUS-BRA
def busbra():
    root = RAW / "busbra/BUSBRA"
    d = read_csv_clean(root / "bus_data.csv")
    f = pd.read_csv("papers/paper_e/data/splits/busbra_folds.csv")
    d = d.merge(f.drop(columns=["Case", "Pathology"]), on="ID", validate="1:1")
    inc = pd.DataFrame({
        "image_id": d.ID,
        "image_path": [str(root / "Images" / f"{i}.png") for i in d.ID],
        "mask_path": [str(root / "Masks" / f"mask_{i.replace('bus_', '')}.png") for i in d.ID],
        "label": (d.Pathology == "malignant").astype(int),
        "label_name": d.Pathology,
        "patient_id": d.Case.astype(str),
        "marked": "",
        "device": d.Device,
        "birads": d.BIRADS,
        "test_fold": d.test_fold,
        **{c: d[c] for c in d.columns if c.startswith("inner_val_fold")},
    })
    return finish(inc, pd.DataFrame(columns=["image_id", "reason"]))


# ----------------------------------------------------------------------------- BrEaST
def breast():
    img_dir = only(str(RAW / "breast/extracted/*"))
    b = pd.read_excel(only(str(RAW / "breast/*.xlsx")))
    exc = b.loc[b.Classification == "normal", ["Image_filename"]].rename(columns={"Image_filename": "image_id"})
    exc["reason"] = "normal"
    b = b[b.Classification != "normal"]
    if b.Mask_tumor_filename.isna().any():
        sys.exit("BrEaST lesion case without tumour mask")
    masks = [";".join(str(img_dir / m.strip()) for m in str(s).split("&") if m.strip()) for s in b.Mask_tumor_filename]
    inc = pd.DataFrame({
        "image_id": b.Image_filename.str.replace(".png", "", regex=False),
        "image_path": [str(img_dir / n) for n in b.Image_filename],
        "mask_path": masks,
        "label": (b.Classification == "malignant").astype(int),
        "label_name": b.Classification,
        "patient_id": b.CaseID.astype(str),
        "marked": "",
        "verification": b.Verification,
        "birads": b.BIRADS,
        "has_other_mask": b.Mask_other_filename.notna().astype(int),
    })
    exc["image_id"] = exc.image_id.str.replace(".png", "", regex=False)
    return finish(inc, exc)


# ----------------------------------------------------------------------------- BUSI
def busi():
    root = only(str(RAW / "busi/extracted/*BUSI*"))
    c = read_csv_clean(only(str(RAW / "busi/issues/*/dataset_comment_list.csv")))
    c = c.iloc[:, :4]
    c.columns = ["ID", "Filename", "Objection", "Annotation"]
    # every image -> its issue-list row
    row_of, rows = {}, []
    for k, r in c.iterrows():
        names = [n.strip() for n in str(r.Filename).strip("{}").split("&") if n.strip()]
        ann = {t.strip() for t in str(r.Annotation).split("&")} if pd.notna(r.Annotation) else set()
        rows.append(dict(names=names, objection=r.Objection if pd.notna(r.Objection) else "", ann=ann))
        for n in names:
            if n in row_of:
                sys.exit(f"{n} appears in two issue-list rows")
            row_of[n] = k
    num = lambda n: int(re.search(r"\((\d+)\)", n).group(1))
    inc, exc = [], []
    for cls in ["benign", "malignant", "normal"]:
        for p in sorted(Path(root, cls).glob("*.png")):
            if "_mask" in p.name:
                continue
            name = p.stem
            if name not in row_of:
                sys.exit(f"{name} not in Pawlowska list")
            r = rows[row_of[name]]
            reason = ""
            if cls == "normal":
                reason = "normal"
            elif r["objection"]:
                reason = f"objection:{r['objection']}"
            elif any("doppler" in a for a in r["ann"]):
                reason = "doppler"
            elif len(r["names"]) > 1 and name != min(r["names"], key=num):
                reason = f"duplicate_of:{min(r['names'], key=num)}"
            if reason:
                exc.append(dict(image_id=name, reason=reason))
                continue
            masks = sorted(Path(root, cls).glob(f"{glob.escape(name)}_mask*.png"))
            if not masks:
                sys.exit(f"no mask for {name}")
            inc.append(dict(
                image_id=name, image_path=str(p), mask_path=";".join(map(str, masks)),
                label=int(cls == "malignant"), label_name=cls, patient_id="",
                marked=int(bool(r["ann"] & MARK_TOKENS)),
                annotation="&".join(sorted(r["ann"])), dup_group_size=len(r["names"]),
            ))
    return finish(pd.DataFrame(inc), pd.DataFrame(exc))


# ----------------------------------------------------------------------------- BUS-UCLM
def mask_colour(path: Path) -> str:
    m = np.asarray(Image.open(path).convert("RGB")).astype(int)
    red = ((m[..., 0] > 127) & (m[..., 1] < 128)).sum()
    green = ((m[..., 1] > 127) & (m[..., 0] < 128)).sum()
    if red == 0 and green == 0:
        return "empty"
    return "malignant" if red > green else "benign"


def busuclm():
    root = only(str(RAW / "busuclm/extracted/*/BUS-UCLM"))
    u = read_csv_clean(root / "INFO.csv")
    u["patient_id"] = u.Image.str.split("_").str[0]
    u["image_id"] = u.Image.str.replace(".png", "", regex=False)
    reason = np.where(u.Label == "Normal", "normal",
             np.where(u.Doppler.isin(["Yes", "Y"]), "doppler",
             np.where(u.Combined == "Yes", "combined", "")))
    exc = pd.DataFrame({"image_id": u.image_id[reason != ""], "reason": reason[reason != ""]})
    k = u[reason == ""].copy()
    mpaths = []
    for n in k.Image:
        mp = root / "masks" / n
        if not mp.is_file():
            sys.exit(f"BUS-UCLM mask not found at {mp}; masks folder starts with {sorted(os.listdir(root / 'masks'))[:5]}")
        mpaths.append(mp)
    k["mask_colour"] = [mask_colour(p) for p in mpaths]
    k["mask_path_"] = [str(p) for p in mpaths]
    bad = k.mask_colour != k.Label.str.lower()
    exc = pd.concat([exc, pd.DataFrame({"image_id": k.image_id[bad],
                                        "reason": "mask_colour_" + k.mask_colour[bad] + "_vs_label_" + k.Label[bad].str.lower()})])
    k = k[~bad]
    mpaths = list(k.mask_path_)
    inc = pd.DataFrame({
        "image_id": k.image_id,
        "image_path": [str(root / "images" / n) for n in k.Image],
        "mask_path": [str(p) for p in mpaths],
        "label": (k.Label == "Malignant").astype(int),
        "label_name": k.Label.str.lower(),
        "patient_id": k.patient_id,
        "marked": (k.Marks == "Yes").astype(int),
        "mask_colour": k.mask_colour,
    })
    return finish(inc, exc)


# ----------------------------------------------------------------------------- main
def summarise(name, inc, exc) -> list[str]:
    L = [f"## {name}", f"- included images: {len(inc)} "
         f"(benign {int((inc.label == 0).sum())}, malignant {int((inc.label == 1).sum())})"]
    if inc.patient_id.astype(str).str.len().gt(0).all():
        g = inc.groupby("patient_id").label
        L.append(f"- patients: {inc.patient_id.nunique()} (with any malignant image {int((g.max() == 1).sum())}; "
                 f"with both labels {int((g.nunique() > 1).sum())})")
    else:
        L.append("- patients: not identified in source data (one image per lesion after de-duplication)")
    if inc.marked.astype(str).isin(["0", "1"]).all():
        L.append(f"- marked (callipers/text/etc.): {int(inc.marked.astype(int).sum())}; "
                 f"unmarked: {int((inc.marked.astype(int) == 0).sum())} "
                 f"(unmarked benign {int(((inc.marked.astype(int) == 0) & (inc.label == 0)).sum())}, "
                 f"malignant {int(((inc.marked.astype(int) == 0) & (inc.label == 1)).sum())})")
    if len(exc):
        r = exc.reason.str.replace(r"duplicate_of:.*", "duplicate", regex=True).value_counts()
        L.append("- excluded: " + ", ".join(f"{k} {v}" for k, v in r.items()))
    if "mask_colour" in inc:
        mism = exc[exc.reason.str.startswith("mask_colour")]
        L.append(f"- mask colour vs label mismatches (excluded): {len(mism)} "
                 f"{list(mism.image_id[:10])}{' ...' if len(mism) > 10 else ''}")
    if "verification" in inc:
        L.append("- verification: " + ", ".join(f"{k} {v}" for k, v in inc.verification.value_counts().items()))
    return L + [""]


def write(path: Path, df: pd.DataFrame, force: bool):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n")
    if path.exists() and sha256(path) != sha256(tmp) and not force:
        tmp.unlink()
        sys.exit(f"{path} exists with different content; use --force only if the rules changed")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["busbra", "breast", "busi", "busuclm"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fns = dict(busbra=busbra, breast=breast, busi=busi, busuclm=busuclm)
    summary = ["# Paper E manifests", ""]
    for name in a.cohorts:
        inc, exc = fns[name]()
        write(OUT / f"{name}.csv", inc, a.force)
        write(OUT / f"{name}_excluded.csv", exc, a.force)
        s = summarise(name, inc, exc)
        print("\n".join(s))
        summary += s
    shas = [f"{sha256(p)}  {p.name}" for p in sorted(OUT.glob("*.csv"))]
    (OUT / "manifests.sha256").write_text("\n".join(shas) + "\n")
    (OUT / "manifest_summary.md").write_text("\n".join(summary + ["## sha256", "```", *shas, "```", ""]))
    print("\n".join(shas))
    print(f"wrote {OUT}/")


if __name__ == "__main__":
    main()
