#!/usr/bin/env bash
# Paper E: frozen DINOv2 features for all four cohorts, whole + roi.
# Launch through the ntfy runner, detached:
#   nohup papers/paper_e/scripts/run_paper_e.sh extract-all papers/paper_e/scripts/extract_all.sh >/dev/null 2>&1 & disown
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY="${PYTHON:-.venv/bin/python}"
for c in busbra breast busi busuclm; do
  echo "== $c"
  "$PY" papers/paper_e/scripts/extract_dinov2.py \
    --manifest "papers/paper_e/data/manifests/$c.csv" --cohort "$c" \
    --regimes whole roi --out-dir papers/paper_e/results/features
done
sha256sum papers/paper_e/results/features/*.pt
