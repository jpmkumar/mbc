#!/usr/bin/env python
"""Paper E secondary outcome 7: data efficiency (protocol section 7).

Heads H-LIN, H-MLP, H-VQC, H-QK, H-RBF are trained on label-stratified random subsets
of 50, 100, 200 and 400 BUS-BRA patients (all images of each chosen patient; 10 subset
draws, draw d uses seed 2026+d; 10 model seeds each) and scored on BrEaST. The 'all
patients' point is the final models (fit_final_and_score.py).
  * features: the same StandardScaler + PCA(8) fitted on all BUS-BRA images (label-free)
    as the final models, so only the head sees fewer labels;
  * torch heads: fixed number of optimiser steps = the full-data refit epochs x
    ceil(1875 / 64) batches (no early stopping: small subsets have no validation set);
  * sklearn heads: same inner-CV selection as the pilot, on the subset's patients.
Outcome: DeltaAUROC(H-VQC - H-MLP) and (H-QK - H-RBF) per size; seed ensemble within a
draw, mean over draws, 95% interval from a patient-level bootstrap of BrEaST with the
draw-mean recomputed in every resample (1,000 resamples).

  --dry-run: test set = BUS-BRA patients NOT in the subset (no external file opened);
  confirmatory: test set = BrEaST, requires the LOCKED lock file.
  --analyze: summarise predictions (needs labels: lock required unless --dry-run).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse, json, math, sys, time, traceback, warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import run_heads_busbra_cv as H
import fit_final_and_score as FF

ARMS = ["H-LIN", "H-MLP", "H-VQC", "H-QK", "H-RBF"]
SIZES = [50, 100, 200, 400]
DRAWS = 10
PAIRS = [("H-VQC", "H-MLP"), ("H-QK", "H-RBF")]


def subset_patients(m, size, draw):
    """Label-stratified patient sample (malignant share as in BUS-BRA)."""
    rng = np.random.default_rng(2026 + draw)
    pl = m.groupby("patient_id").label.max()
    pos, neg = np.sort(pl[pl == 1].index.to_numpy()), np.sort(pl[pl == 0].index.to_numpy())
    k_pos = int(round(size * len(pos) / len(pl)))
    return set(rng.choice(pos, k_pos, replace=False)) | set(rng.choice(neg, size - k_pos, replace=False))


def train_steps(arm, Z, y, seed, steps):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed)
    X = torch.tensor(Z, dtype=torch.float32); Y = torch.tensor(y)
    counts = np.bincount(y, minlength=2)
    w = torch.tensor(len(y) / (2 * np.maximum(counts, 1)), dtype=torch.float32)
    model = H.build_torch(arm)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=H.LR[arm])
    g = torch.Generator().manual_seed(seed); done = 0
    while done < steps:
        model.train()
        for b in torch.randperm(len(X), generator=g).split(H.BATCH):
            opt.zero_grad(); F.cross_entropy(model(X[b]), Y[b], weight=w).backward(); opt.step()
            done += 1
            if done >= steps:
                break
    model.eval()
    return model


def task(args):
    regime, arm, size, draw, seed, dry, out_dir, epochs = args
    f = Path(out_dir) / "preds" / f"{regime}_{arm}_n{size}_d{draw}_s{seed}.csv"
    if f.exists():
        return dict(task=f.stem, status="cached")
    import torch
    torch.set_num_threads(1); warnings.filterwarnings("ignore")
    try:
        t0 = time.time()
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        Xb, ids = FF.feats("busbra", regime)
        m = pd.read_csv(FF.MAN / "busbra.csv").set_index("image_id").loc[ids].reset_index()
        m["patient_id"] = m.patient_id.astype(str)
        sc = StandardScaler().fit(Xb); pca = PCA(n_components=H.N_PCA, svd_solver="full").fit(sc.transform(Xb))
        Zb = pca.transform(sc.transform(Xb))
        chosen = subset_patients(m, size, draw)
        tr = m.patient_id.isin(chosen).to_numpy()
        y = m.label.to_numpy().astype(int)
        if dry:
            Zt, idt = Zb[~tr], m.image_id[~tr].to_numpy()
        else:
            Xt, idt = FF.feats("breast", regime); Zt = pca.transform(sc.transform(Xt)); idt = np.array(idt)
        if arm in H.TORCH_ARMS:
            steps = epochs[f"{regime}|{arm}"] * math.ceil(len(Zb) / H.BATCH)
            model = train_steps(arm, Zb[tr], y[tr], seed, steps)
            with torch.no_grad():
                p = torch.softmax(model(torch.tensor(Zt, dtype=torch.float32)), 1)[:, 1].numpy()
        else:
            Zf = np.concatenate([Zb[tr], Zt]); yf = np.concatenate([y[tr], np.zeros(len(Zt), int)])
            gf = np.concatenate([m.patient_id[tr].to_numpy(), np.array(["_"] * len(Zt))])
            fit = np.zeros(len(Zf), bool); fit[:tr.sum()] = True
            p, _ = H.run_sklearn(arm, Zf, yf, gf, fit, ~fit, seed)
        res = pd.DataFrame(dict(image_id=idt, prob=p))
        tmp = f.with_suffix(".tmp"); res.to_csv(tmp, index=False); tmp.replace(f)
        return dict(task=f.stem, status="ok", seconds=round(time.time() - t0, 1), n_train_images=int(tr.sum()))
    except Exception:
        return dict(task=f.stem, status="error", error=traceback.format_exc()[-1500:])


def analyze(out: Path, dry: bool, B=1000, seed=2026):
    import analyze_external as AE
    rows = []
    for f in sorted((out / "preds").glob("*.csv")):
        parts = f.stem.split("_")
        regime, s, d, n = parts[0], int(parts[-1][1:]), int(parts[-2][1:]), int(parts[-3][1:])
        arm = "_".join(parts[1:-3])
        x = pd.read_csv(f); x["regime"] = regime; x["arm"] = arm; x["n"] = n; x["draw"] = d; x["seed"] = s
        rows.append(x)
    P = pd.concat(rows)
    ens = P.groupby(["regime", "arm", "n", "draw", "image_id"], as_index=False).prob.mean()
    lab = AE.cohort_labels("busbra_oof" if dry else "breast")
    rng = np.random.default_rng(seed)
    L = ["# Paper E data efficiency" + (" (DRY RUN: held-out BUS-BRA)" if dry else " (BrEaST)"), "",
         "| regime | n patients | contrast | mean ΔAUROC over draws | 95% CI | mean AUROC A | mean AUROC B |", "|---|---|---|---|---|---|---|"]
    out_rows = []
    for (regime, n), g in ens.groupby(["regime", "n"]):
        for A, Bm in PAIRS:
            # per draw: arrays aligned to a common cluster index
            clusters = np.array(sorted(set(lab.cluster)))
            cpos = {c: k for k, c in enumerate(clusters)}
            draws = []
            for d, gd in g.groupby("draw"):
                w = gd.pivot(index="image_id", columns="arm", values="prob")[[A, Bm]].merge(lab, left_index=True, right_on="image_id")
                draws.append((w.label.to_numpy().astype(int), w[A].to_numpy(), w[Bm].to_numpy(),
                              np.array([cpos[c] for c in w.cluster])))

            def stat(counts=None):
                vals, aa, bb = [], [], []
                for y, sa, sb, ci in draws:
                    if counts is not None:          # cluster bootstrap: repeat each image by its cluster's draw count
                        rep = counts[ci]; idx = np.repeat(np.arange(len(y)), rep)
                        y, sa, sb = y[idx], sa[idx], sb[idx]
                    if len(y) == 0 or y.min() == y.max():
                        continue
                    a_ = AE.auc(y, sa); b_ = AE.auc(y, sb)
                    vals.append(a_ - b_); aa.append(a_); bb.append(b_)
                return np.mean(vals), np.mean(aa), np.mean(bb)

            est, ma, mb = stat()
            K = len(clusters)
            boots = [stat(np.bincount(rng.integers(0, K, K), minlength=K))[0] for _ in range(B)]
            lo, hi = np.quantile(boots, [0.025, 0.975])
            out_rows.append(dict(regime=regime, n=n, contrast=f"{A} − {Bm}", delta=est, ci95=[lo, hi], auroc_a=ma, auroc_b=mb))
            L.append(f"| {regime} | {n} | {A} − {Bm} | {est:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {ma:.3f} | {mb:.3f} |")
    (out / "data_efficiency.md").write_text("\n".join(L) + "\n")
    pd.DataFrame(out_rows).to_json(out / "data_efficiency.json", orient="records", indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--regimes", nargs="+", default=["whole", "roi"])
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--seeds", nargs="+", type=int, default=H.SEEDS)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--pilot-runs", default="papers/paper_e/results/pilot/runs.csv")
    a = ap.parse_args()
    out = ROOT / ("papers/paper_e/results/data_efficiency_dryrun" if a.dry_run else "papers/paper_e/results/data_efficiency")
    if not a.dry_run:
        import paper_e_lock; paper_e_lock.require_locked()
    if a.analyze:
        return analyze(out, a.dry_run)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    epochs = FF.refit_epochs(ROOT / a.pilot_runs)
    H.selftest_qk()
    tasks = sorted([(r, arm, n, d, s, a.dry_run, str(out), epochs) for r in a.regimes for arm in a.arms
                    for n in a.sizes for d in range(a.draws) for s in a.seeds],
                   key=lambda t: (t[1] not in H.TORCH_ARMS, t[1] != "H-VQC", t[0], t[2], t[3], t[4]))
    print(f"{len(tasks)} tasks -> {out}", flush=True)
    errors, t0 = 0, time.time(); marks = {25, 50, 75}
    with get_context("spawn").Pool(a.workers, maxtasksperchild=50) as pool:
        for k, info in enumerate(pool.imap_unordered(task, tasks), 1):
            if info["status"] == "error":
                errors += 1; print(f"ERROR {info['task']}\n{info['error']}", flush=True)
            elif k % 50 == 0 or k == len(tasks):
                print(f"[{k}/{len(tasks)}] {(time.time() - t0) / 60:.1f} min", flush=True)
            pct = 100 * k // len(tasks)
            for mk in sorted(marks):
                if pct >= mk:
                    marks.discard(mk); H.notify(f"Paper E data-efficiency {mk}%", f"{k}/{len(tasks)}, {errors} errors")
    print(f"done: {len(tasks)} tasks, {errors} errors, {(time.time() - t0) / 60:.1f} min")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
