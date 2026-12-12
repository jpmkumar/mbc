#!/usr/bin/env python
"""Paper E: final models on all BUS-BRA, then score cohorts (protocol sections 3-6).

Per regime (whole, roi), arm and seed (2026-2035):
  * StandardScaler + PCA(8) fitted on ALL BUS-BRA images (unsupervised); every cohort
    is only transformed;
  * torch arms (H-MLP, H-VQC, C-UNENT, C-SCRAMBLE, C-SHUFFLE) are trained on all
    BUS-BRA images for a FIXED number of epochs = the median early-stopping epoch of
    that arm and regime in the pilot (results/pilot/runs.csv); no early stopping, no
    external data;
  * sklearn arms are fitted on all BUS-BRA images with the same inner-CV selection as
    in the pilot (grouped by patient);
  * each model writes P(malignant) for every image of the requested cohorts.
Labels are read ONLY for BUS-BRA. External features are read only with --cohorts
including them, which the lock procedure allows only after paper_e_lock.json exists.

Outputs (results/final/): preds/<regime>_<arm>_s<seed>.csv (cohort, image_id, prob),
models/<regime>_<arm>_s<seed>.pt (torch state dicts, for attribution), runs.csv,
config.json.

  dry run (allowed while DRAFT):  --cohorts busbra --out results/final_dryrun
  confirmatory (after lock):      --cohorts busbra breast busi busuclm
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse, json, math, sys, time, traceback, warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import run_heads_busbra_cv as H  # same arms, encoders, kernels and grids as the pilot

FEAT = ROOT / "papers/paper_e/results/features"
MAN = ROOT / "papers/paper_e/data/manifests"
LOCK = ROOT / "preregistration/paper_e_lock.json"
EXTERNAL = {"breast", "busi", "busuclm"}


def feats(cohort, regime):
    import torch
    b = torch.load(FEAT / f"{cohort}_{regime}_dinov2_vitl14.pt", map_location="cpu", weights_only=False)
    return b["features"].numpy().astype(np.float64), list(b["image_ids"])


def refit_epochs(pilot_runs: Path) -> dict:
    r = pd.read_csv(pilot_runs)
    r = r[r.arm.isin(H.TORCH_ARMS)]
    med = r.groupby(["regime", "arm"]).best_epoch.median()
    return {f"{k[0]}|{k[1]}": max(1, int(math.ceil(v))) for k, v in med.items()}  # .5 rounds up


def train_fixed(arm, Z, y, seed, epochs):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed); np.random.seed(seed)
    yt = y.copy()
    if arm == "C-SHUFFLE":
        yt = np.random.default_rng(seed).permutation(yt)
    X = torch.tensor(Z, dtype=torch.float32); Y = torch.tensor(yt)
    counts = np.bincount(yt, minlength=2)
    w = torch.tensor(len(yt) / (2 * np.maximum(counts, 1)), dtype=torch.float32)
    model = H.build_torch(arm)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=H.LR[arm])
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(X), generator=g).split(H.BATCH):
            opt.zero_grad()
            F.cross_entropy(model(X[b]), Y[b], weight=w).backward()
            opt.step()
    model.eval()
    return model


def task(args):
    regime, arm, seed, cohorts, out_dir, epochs = args
    out = Path(out_dir)
    pred_f = out / "preds" / f"{regime}_{arm}_s{seed}.csv"
    if pred_f.exists():
        return dict(task=pred_f.stem, status="cached")
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    try:
        t0 = time.time()
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        Xb, ids_b = feats("busbra", regime)
        m = pd.read_csv(MAN / "busbra.csv").set_index("image_id").loc[ids_b].reset_index()
        y = m.label.to_numpy().astype(int)
        groups = m.patient_id.astype(str).to_numpy()
        sc = StandardScaler().fit(Xb)
        pca = PCA(n_components=H.N_PCA, svd_solver="full").fit(sc.transform(Xb))
        Zs = {"busbra": pca.transform(sc.transform(Xb))}
        idmap = {"busbra": ids_b}
        for c in cohorts:
            if c != "busbra":
                Xc, idc = feats(c, regime)
                Zs[c] = pca.transform(sc.transform(Xc)); idmap[c] = idc
        Zall = np.concatenate([Zs[c] for c in cohorts])
        nb = len(ids_b)
        info = dict(task=pred_f.stem, regime=regime, arm=arm, seed=seed,
                    pca_evr=float(pca.explained_variance_ratio_.sum()))
        if arm in H.TORCH_ARMS:
            ep = epochs[f"{regime}|{arm}"]
            model = train_fixed(arm, Zs["busbra"], y, seed, ep)
            with torch.no_grad():
                p = torch.softmax(model(torch.tensor(Zall, dtype=torch.float32)), 1)[:, 1].numpy()
            (out / "models").mkdir(exist_ok=True)
            torch.save(model.state_dict(), out / "models" / f"{pred_f.stem}.pt")
            info.update(epochs=ep, n_trainable=sum(q.numel() for q in model.parameters() if q.requires_grad))
        else:
            # fit on all BUS-BRA rows; predict all rows of the stacked cohorts
            Zfit = np.concatenate([Zs["busbra"], Zall])
            yfit = np.concatenate([y, np.zeros(len(Zall), int)])
            gfit = np.concatenate([groups, np.array(["_"] * len(Zall))])
            fit = np.zeros(len(Zfit), bool); fit[:nb] = True
            test = ~fit
            p, extra = H.run_sklearn(arm, Zfit, yfit, gfit, fit, test, seed)
            extra.pop("terms", None); info.update(extra)
        rows = pd.DataFrame(dict(cohort=np.concatenate([[c] * len(idmap[c]) for c in cohorts]),
                                 image_id=np.concatenate([idmap[c] for c in cohorts]), prob=p))
        tmp = pred_f.with_suffix(".tmp"); rows.to_csv(tmp, index=False); tmp.replace(pred_f)
        info.update(seconds=round(time.time() - t0, 1), status="ok")
        (out / "preds" / f"{pred_f.stem}.json").write_text(json.dumps(info))
        return info
    except Exception:
        return dict(task=pred_f.stem, status="error", error=traceback.format_exc()[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["busbra", "breast", "busi", "busuclm"])
    ap.add_argument("--regimes", nargs="+", default=["whole", "roi"])
    ap.add_argument("--arms", nargs="+", default=H.ARMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=H.SEEDS)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", default="papers/paper_e/results/final")
    ap.add_argument("--pilot-runs", default="papers/paper_e/results/pilot/runs.csv")
    a = ap.parse_args()
    if "busbra" not in a.cohorts:
        a.cohorts = ["busbra"] + a.cohorts
    if set(a.cohorts) & EXTERNAL:
        if not LOCK.exists():
            sys.exit("refusing to score external cohorts: preregistration/paper_e_lock.json does not exist")
        lock = json.loads(LOCK.read_text())
        if lock.get("status") != "LOCKED":
            sys.exit("refusing to score external cohorts: lock status is not LOCKED")
    out = ROOT / a.out
    (out / "preds").mkdir(parents=True, exist_ok=True)
    epochs = refit_epochs(ROOT / a.pilot_runs)
    H.selftest_qk()
    cfg = dict(cohorts=a.cohorts, regimes=a.regimes, arms=a.arms, seeds=a.seeds, refit_epochs=epochs,
               lr=H.LR, batch=H.BATCH, lin_C=H.LIN_C, svm_C_grid=H.SVM_C_GRID,
               rbf_gamma_grid=H.RBF_GAMMA_GRID, qk_bandwidth_grid=H.QK_BANDWIDTH_GRID, n_pca=H.N_PCA)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print("refit epochs:", epochs, flush=True)
    order = {"H-VQC": 0, "C-UNENT": 0, "C-SCRAMBLE": 0, "C-SHUFFLE": 0}
    tasks = sorted([(r, arm, s, a.cohorts, str(out), epochs) for r in a.regimes for arm in a.arms for s in a.seeds],
                   key=lambda t: (order.get(t[1], 1), t[0], t[1], t[2]))
    print(f"{len(tasks)} tasks, cohorts {a.cohorts} -> {out}", flush=True)
    errors, t0 = 0, time.time()
    with get_context("spawn").Pool(a.workers, maxtasksperchild=20) as pool:
        for k, info in enumerate(pool.imap_unordered(task, tasks), 1):
            if info["status"] == "error":
                errors += 1; print(f"ERROR {info['task']}\n{info['error']}", flush=True)
            else:
                print(f"[{k}/{len(tasks)}] {info['task']} {info.get('seconds', 'cached')}", flush=True)
    runs = [json.loads(f.read_text()) for f in sorted((out / "preds").glob("*.json"))]
    pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
    print(f"done: {len(runs)} models, {errors} errors, {(time.time() - t0) / 60:.1f} min")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
