#!/usr/bin/env python
"""Paper E: cross-cohort near-duplicate (leakage) check, as pre-registered.

pHash (64-bit, DCT of a 32x32 grey image, 8x8 low band, median threshold) of the
ROI crop of every included image -- the same crop extract_dinov2.py uses (union
mask bounding box + 10% margin) -- and of the whole image. All CROSS-cohort pairs
with ROI Hamming distance <= 6 are near-duplicates.

Removal rule (protocol section 2): a near-duplicate is removed from the external
cohort. If both images are external, it is removed from the lower-priority cohort
(priority BrEaST > BUSI > BUS-UCLM). Development images (BUS-BRA) are never removed.

Writes to papers/paper_e/data/leakage/:
  pairs_roi_le10.csv   all cross-cohort pairs with ROI distance <= 10 (context)
  leakage_exclusions.csv  image_id, cohort, matched_with, distance  (to drop)
  leakage_pairs.png   side-by-side crops of flagged pairs (visual audit)
  leakage_summary.md
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from extract_dinov2 import mask_bbox  # same crop as the features

MAN = Path("papers/paper_e/data/manifests")
OUT = Path("papers/paper_e/data/leakage")
COHORTS = ["busbra", "breast", "busi", "busuclm"]
PRIORITY = {"breast": 3, "busi": 2, "busuclm": 1}  # higher = kept
THRESH = 6

N = 32
_k = np.arange(N)
DCT = np.sqrt(2 / N) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * N))
DCT[0] /= np.sqrt(2)


def phash(img: Image.Image) -> int:
    g = np.asarray(img.convert("L").resize((N, N), Image.LANCZOS), dtype=np.float64)
    low = (DCT @ g @ DCT.T)[:8, :8].ravel()
    bits = low > np.median(low)
    return int("".join("1" if b else "0" for b in bits), 2)


def crops(image_path, mask_path) -> tuple[Image.Image, Image.Image]:
    img = Image.open(image_path).convert("RGB")
    masks = [p for p in (str(mask_path) if pd.notna(mask_path) else "").split(";") if p]
    box = mask_bbox(masks, img.size) if masks else None
    return img, (img.crop(box) if box else img)


def popcount(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    c = np.zeros(x.shape, dtype=np.int64)
    while np.any(x):
        c += (x & np.uint64(1)).astype(np.int64)
        x >>= np.uint64(1)
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    for c in COHORTS:
        m = pd.read_csv(MAN / f"{c}.csv")
        for r in m.itertuples():
            whole, roi = crops(r.image_path, r.mask_path)
            recs.append(dict(cohort=c, image_id=r.image_id, image_path=r.image_path,
                             mask_path=r.mask_path, h_roi=phash(roi), h_whole=phash(whole)))
        print(f"hashed {c}: {len(m)}", flush=True)
    d = pd.DataFrame(recs)
    pairs = []
    for a, b in combinations(COHORTS, 2):
        A, B = d[d.cohort == a], d[d.cohort == b]
        ha = A.h_roi.to_numpy(np.uint64)[:, None]
        hb = B.h_roi.to_numpy(np.uint64)[None, :]
        dist = popcount(ha ^ hb)
        wa = A.h_whole.to_numpy(np.uint64)[:, None]
        wb = B.h_whole.to_numpy(np.uint64)[None, :]
        wdist = popcount(wa ^ wb)
        i, j = np.where(dist <= 10)
        for x, y in zip(i, j):
            pairs.append(dict(cohort_a=a, id_a=A.image_id.iloc[x], cohort_b=b, id_b=B.image_id.iloc[y],
                              d_roi=int(dist[x, y]), d_whole=int(wdist[x, y])))
        print(f"{a} x {b}: {dist.size} pairs; ROI d<=6: {(dist <= THRESH).sum()}, "
              f"d<=10: {(dist <= 10).sum()}; min ROI d {dist.min()}; whole d<=6: {(wdist <= THRESH).sum()}", flush=True)
    p = pd.DataFrame(pairs, columns=["cohort_a", "id_a", "cohort_b", "id_b", "d_roi", "d_whole"])
    p = p.sort_values(["d_roi", "cohort_a", "id_a", "id_b"]).reset_index(drop=True)
    p.to_csv(OUT / "pairs_roi_le10.csv", index=False)

    flag = p[p.d_roi <= THRESH]
    drop = {}
    for r in flag.itertuples():
        if r.cohort_a == "busbra":
            victim, vid, other = r.cohort_b, r.id_b, f"{r.cohort_a}:{r.id_a}"
        else:
            if PRIORITY[r.cohort_a] < PRIORITY[r.cohort_b]:
                victim, vid, other = r.cohort_a, r.id_a, f"{r.cohort_b}:{r.id_b}"
            else:
                victim, vid, other = r.cohort_b, r.id_b, f"{r.cohort_a}:{r.id_a}"
        key = (victim, vid)
        if key not in drop or r.d_roi < drop[key][1]:
            drop[key] = (other, int(r.d_roi))
    ex = pd.DataFrame([dict(image_id=k[1], cohort=k[0], matched_with=v[0], distance=v[1])
                       for k, v in sorted(drop.items())], columns=["image_id", "cohort", "matched_with", "distance"])
    ex.to_csv(OUT / "leakage_exclusions.csv", index=False)

    # visual audit sheet
    show = p[p.d_roi <= THRESH].head(40)
    if len(show):
        look = d.set_index(["cohort", "image_id"])
        T = 160
        sheet = Image.new("RGB", (2 * T + 10, len(show) * (T + 18)), "white")
        dr = ImageDraw.Draw(sheet)
        for k, r in enumerate(show.itertuples()):
            for s, (c, i) in enumerate([(r.cohort_a, r.id_a), (r.cohort_b, r.id_b)]):
                row = look.loc[(c, i)]
                _, roi = crops(row.image_path, row.mask_path)
                sheet.paste(roi.resize((T, T)), (s * (T + 10), k * (T + 18) + 16))
            dr.text((2, k * (T + 18) + 2), f"{r.cohort_a}:{r.id_a}  vs  {r.cohort_b}:{r.id_b}  d={r.d_roi}", fill="black")
        sheet.save(OUT / "leakage_pairs.png")

    hist = p.d_roi.value_counts().sort_index()
    lines = ["# Cross-cohort leakage check", "",
             f"Rule: ROI pHash Hamming distance <= {THRESH} across cohorts; removed from the external cohort "
             "(BrEaST > BUSI > BUS-UCLM when both external).", "",
             "Pairs by ROI distance (cross-cohort, <= 10):",
             "", *[f"- d={k}: {v}" for k, v in hist.items()], "",
             f"Flagged pairs (d <= {THRESH}): {len(flag)}",
             f"Images to remove: {len(ex)} " + str(ex.cohort.value_counts().to_dict() if len(ex) else {}), ""]
    (OUT / "leakage_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {OUT}/")


if __name__ == "__main__":
    main()
