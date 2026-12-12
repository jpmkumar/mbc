#!/usr/bin/env python
"""Paper E: survey the external ultrasound cohorts before building manifests.

Read-only. Prints class counts, mask counts, the Pawlowska BUSI issue-list
categories, BrEaST verification and BUS-UCLM patient prefixes, and writes the
same text to papers/paper_e/data/cohort_survey.md.
"""
import collections, glob, io, os, re, sys
from contextlib import redirect_stdout
import pandas as pd

R = "data/raw/ultrasound"
OUT = "papers/paper_e/data/cohort_survey.md"


def read_csv_clean(path):
    """Read a CSV whose headers may carry BOMs, spaces or non-breaking spaces."""
    d = pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python")
    raw = [repr(x) for x in d.columns]
    d.columns = [re.sub(r"[^A-Za-z0-9]", "", str(x)) for x in d.columns]
    print(f"- raw columns {raw} -> {list(d.columns)}")
    return d


def one(pattern):
    hits = glob.glob(pattern)
    if not hits:
        print(f"!! not found: {pattern}")
        return None
    return hits[0]


def survey():
    print("# Cohort survey\n")
    print("## BUSI (Kaggle aryashah2k copy)")
    root = one(f"{R}/busi/extracted/*BUSI*")
    if root:
        for d in sorted(glob.glob(f"{root}/*/")):
            f = os.listdir(d)
            img = [x for x in f if "_mask" not in x]
            msk = [x for x in f if "_mask" in x]
            extra = [x for x in msk if re.search(r"_mask_\d", x)]
            print(f"- {os.path.basename(d.rstrip('/'))}: images {len(img)}, masks {len(msk)}, extra masks {len(extra)}")
        print(f"- top-level entries: {sorted(os.listdir(root))}")

    print("\n## Pawlowska BUSI issue list")
    p = one(f"{R}/busi/issues/*/dataset_comment_list.csv")
    if p:
        c = pd.read_csv(p, encoding="utf-8-sig", sep=None, engine="python")
        print(f"- raw columns {[repr(x) for x in c.columns]}")
        c.columns = [re.sub(r"[^A-Za-z]", "", str(x)) for x in c.columns]
        want = ["ID", "Filename", "Objection", "Annotation"]
        if not set(want) <= set(c.columns) and c.shape[1] >= 4:
            c = c.iloc[:, :4]
            c.columns = want
        print(f"- rows {len(c)}; columns {list(c.columns)}")
        print("- Objection values:")
        print(c["Objection"].fillna("<blank>").value_counts().to_string())
        print("- Annotation values:")
        print(c["Annotation"].fillna("<blank>").value_counts().to_string())
        multi = c["Filename"].astype(str).str.contains("&")
        print(f"- rows listing >1 file (duplicate groups): {multi.sum()}")
        names = set()
        for s in c["Filename"].astype(str):
            for n in s.strip("{}").split("&"):
                names.add(n.strip())
        print(f"- distinct filenames mentioned: {len(names)}")
        cls = collections.Counter(re.sub(r"\s*\(\d+\)", "", n) for n in names)
        print(f"- by class prefix: {dict(cls)}")
        # duplicate groups that mix classes
        mixed = 0
        for s in c.loc[multi, "Filename"].astype(str):
            k = {re.sub(r"\s*\(\d+\)", "", n.strip()) for n in s.strip("{}").split("&")}
            mixed += len(k) > 1
        print(f"- duplicate groups mixing classes: {mixed}")
        print("- sample rows with an Objection:")
        print(c[c["Objection"].notna()].head(10).to_string())

    print("\n## BrEaST")
    x = one(f"{R}/breast/*.xlsx")
    if x:
        b = pd.read_excel(x)
        print(f"- rows {len(b)}, unique CaseID {b.CaseID.nunique()}")
        print(b.Classification.value_counts().to_string())
        print(f"- with other-lesion masks: {b.Mask_other_filename.notna().sum()}; without tumor mask: {b.Mask_tumor_filename.isna().sum()}")
        print(b.Verification.value_counts().to_string())
        print("- Verification x Classification:")
        print(pd.crosstab(b.Verification, b.Classification).to_string())
        d = one(f"{R}/breast/extracted/*")
        if d:
            f = set(os.listdir(d))
            miss = [n for n in b.Image_filename if n not in f]
            print(f"- image files on disk {len([n for n in f if '_' not in n])}; listed images missing on disk: {len(miss)}")

    print("\n## BUS-UCLM")
    i = one(f"{R}/busuclm/extracted/*/BUS-UCLM/INFO.csv")
    if i:
        u = read_csv_clean(i)
        u["patient"] = u.Image.str.split("_").str[0]
        print(f"- rows {len(u)}, filename prefixes {u.patient.nunique()}")
        print(u.Label.value_counts().to_string())
        for col in ["Doppler", "Marks", "Combined", "Resolution"]:
            print(f"- {col}: {u[col].value_counts().to_dict()}")
        les = u[u.Label != "Normal"]
        print(f"- lesion images {len(les)}; patients by label: {les.groupby('Label').patient.nunique().to_dict()}")
        both = les.groupby("patient").Label.nunique()
        print(f"- patients with both benign and malignant images: {(both > 1).sum()}")
        print(f"- lesion images with Doppler: {(les.Doppler=='Yes').sum()}, with Marks: {(les.Marks=='Yes').sum()}")
        print(f"- folder contents: {sorted(os.listdir(os.path.dirname(i)))}")


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, t):
        for st in self.streams:
            st.write(t)
            st.flush()
        return len(t)


os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as fh, redirect_stdout(Tee(sys.stdout, fh)):
    survey()
print(f"wrote {OUT}")
