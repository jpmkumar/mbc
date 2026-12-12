#!/usr/bin/env python
"""Paper E lock: create and verify preregistration/paper_e_lock.json.

  make   : (server, after the protocol says LOCKED) hash every locked input and write the lock file
  verify : re-hash and compare; scripts that touch external labels call require_locked()

Locked inputs: the protocol; every script in papers/paper_e/scripts and src/models/vqc.py;
the manifests, split and leakage files; the cached DINOv2 feature files; the pilot
outputs the final models depend on (runs.csv -> refit epochs; oof predictions ->
thresholds; pilot_summary.json -> delta); the raw download archives.
"""
from __future__ import annotations

import argparse, datetime, glob, hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOCK = ROOT / "preregistration/paper_e_lock.json"
PROTOCOL = ROOT / "preregistration/paper_e_ultrasound_protocol.md"
PATTERNS = [
    "preregistration/paper_e_ultrasound_protocol.md",
    "papers/paper_e/scripts/*.py", "papers/paper_e/scripts/*.sh", "src/models/vqc.py",
    "papers/paper_e/data/manifests/*.csv", "papers/paper_e/data/splits/*",
    "papers/paper_e/data/leakage/*.csv",
    "papers/paper_e/results/features/*.pt",
    "papers/paper_e/results/pilot/runs.csv", "papers/paper_e/results/pilot/oof_predictions.csv.gz",
    "papers/paper_e/results/pilot/pilot_summary.json", "papers/paper_e/results/pilot/config.json",
    "data/raw/ultrasound/busbra/BUSBRA.zip", "data/raw/ultrasound/breast/*.zip", "data/raw/ultrasound/breast/*.xlsx",
    "data/raw/ultrasound/busi/*.zip", "data/raw/ultrasound/busuclm/*.zip",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect() -> dict:
    files = {}
    for pat in PATTERNS:
        hits = sorted(glob.glob(str(ROOT / pat)))
        if not hits:
            sys.exit(f"lock: nothing matches {pat}")
        for h in hits:
            files[str(Path(h).relative_to(ROOT))] = sha256(Path(h))
    return files


def make():
    if "**Status:** LOCKED" not in PROTOCOL.read_text():
        sys.exit("protocol status line must read '**Status:** LOCKED' before the lock file is made")
    if LOCK.exists():
        sys.exit(f"{LOCK} already exists; a lock is made once")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        sys.exit(f"tracked files modified; commit or restore first:\n{dirty}")
    summ = json.loads((ROOT / "papers/paper_e/results/pilot/pilot_summary.json").read_text())
    lock = dict(status="LOCKED", paper="E", locked_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                git_commit=head, equivalence_margin=summ["margin"]["delta"], files=collect())
    LOCK.write_text(json.dumps(lock, indent=1) + "\n")
    print(f"wrote {LOCK}: {len(lock['files'])} files, commit {head[:10]}, delta {lock['equivalence_margin']}")


def verify(quiet=False) -> bool:
    if not LOCK.exists():
        print("no lock file"); return False
    lock = json.loads(LOCK.read_text())
    bad = []
    for rel, h in lock["files"].items():
        p = ROOT / rel
        if not p.exists():
            bad.append(f"missing  {rel}")
        elif sha256(p) != h:
            bad.append(f"CHANGED  {rel}")
    ok = lock.get("status") == "LOCKED" and not bad
    if not quiet or not ok:
        print(f"lock {'OK' if ok else 'FAILED'}: {len(lock['files'])} files, commit {lock['git_commit'][:10]}")
        for b in bad:
            print("  " + b)
    return ok


def require_locked():
    if not verify(quiet=True):
        sys.exit("refusing: Paper E lock missing, not LOCKED, or a locked file changed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "verify"])
    a = ap.parse_args()
    if a.cmd == "make":
        make()
    else:
        sys.exit(0 if verify() else 1)
