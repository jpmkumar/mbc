#!/usr/bin/env python3
"""Paper E, Week 1 Day 1-2: describe what was downloaded (label-blind engineering).

Walks data/raw/ultrasound/<cohort>/ and reports, per cohort:
  - folder tree (two levels), file counts by extension
  - sample file names (first 5 per folder)
  - header and first 3 rows of every CSV/XLSX found
  - SHA-256 of every archive (.zip/.tar/.tar.gz) for the data MANIFEST

No model is loaded and no performance is computed. The output is used to write
the per-cohort manifest builders exactly against the files as downloaded.

Usage (from repo root):
  .venv/bin/python papers/paper_e/scripts/inspect_downloads.py \
      --root data/raw/ultrasound --out papers/paper_e/data/inspect_report.md
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import os
from pathlib import Path

ARCHIVE_EXT = (".zip", ".tar", ".tar.gz", ".tgz", ".7z", ".rar")
TABLE_EXT = (".csv", ".tsv", ".xlsx", ".xls")


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def describe_table(path: Path, lines: list[str]) -> None:
    lines.append(f"\n**Table** `{path}`\n")
    try:
        if path.suffix.lower() in (".xlsx", ".xls"):
            import pandas as pd

            df = pd.read_excel(path, nrows=3)
            lines.append(f"- columns: {list(df.columns)}")
            lines.append("```\n" + df.to_string(index=False)[:1500] + "\n```")
        else:
            with open(path, newline="", encoding="utf-8", errors="replace") as f:
                dialect = csv.Sniffer().sniff(f.read(4096)) if path.suffix != ".tsv" else csv.excel_tab
                f.seek(0)
                reader = csv.reader(f, dialect)
                rows = [r for _, r in zip(range(4), reader)]
            if rows:
                lines.append(f"- columns: {rows[0]}")
                lines.append("```\n" + "\n".join(",".join(r) for r in rows[1:])[:1500] + "\n```")
            with open(path, encoding="utf-8", errors="replace") as f:
                n = sum(1 for _ in f) - 1
            lines.append(f"- data rows: {n}")
    except Exception as exc:  # report, never crash the audit
        lines.append(f"- could not read: {exc!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/ultrasound")
    ap.add_argument("--out", default="papers/paper_e/data/inspect_report.md")
    args = ap.parse_args()
    root = Path(args.root)
    lines = [f"# Download inspection — `{root}`\n"]
    for cohort in sorted(p for p in root.iterdir() if p.is_dir()):
        lines.append(f"\n## {cohort.name}\n")
        ext_count: collections.Counter[str] = collections.Counter()
        tables, archives = [], []
        for dirpath, dirnames, filenames in os.walk(cohort):
            dirnames.sort()
            rel = Path(dirpath).relative_to(cohort)
            depth = len(rel.parts)
            if depth <= 2:
                sample = sorted(filenames)[:5]
                lines.append(f"- `{rel or '.'}/` — {len(filenames)} files; e.g. {sample}")
            for name in filenames:
                p = Path(dirpath) / name
                low = name.lower()
                ext = ".tar.gz" if low.endswith(".tar.gz") else p.suffix.lower()
                ext_count[ext] += 1
                if low.endswith(TABLE_EXT):
                    tables.append(p)
                if low.endswith(ARCHIVE_EXT):
                    archives.append(p)
        lines.append(f"\n- files by extension: {dict(ext_count.most_common())}")
        for a in archives:
            lines.append(f"- archive `{a.name}` sha256 `{sha256(a)}` ({a.stat().st_size/1e6:.1f} MB)")
        for t in tables[:10]:
            describe_table(t, lines)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
