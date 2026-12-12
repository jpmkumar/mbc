#!/usr/bin/env python
"""Paper E pilot (protocol section 11): all heads on BUS-BRA five-fold CV, BUS-BRA only.

For each regime (whole, roi), fold k (official test folds) and seed:
  * standardise + PCA(8) fitted on the fold's non-test images (unsupervised);
  * torch heads train on the fold's training patients and early-stop on the
    patient-grouped inner-validation patients (busbra_folds.csv);
  * sklearn heads fit on all non-test images, choosing hyper-parameters (where the
    protocol allows) by 3-fold patient-grouped inner CV;
  * every head predicts P(malignant) for the held-out test fold.

Arms (protocol section 5): H-LIN, H-MLP, H-VQC, H-QK, H-RBF, H-FOURIER,
H-FOURIER66, C-UNENT, C-SCRAMBLE, C-SHUFFLE.

No external-cohort feature or label is read. Output (papers/paper_e/results/pilot/):
  tasks/<regime>_f<k>_<arm>_s<seed>.csv   per-task out-of-fold predictions (resumable)
  oof_predictions.csv.gz                  regime, arm, seed, fold, image_id, patient_id, label, prob
  runs.csv                                per task: best_epoch, n_epochs, seconds, chosen hyper-parameters
  config.json                             everything needed to reproduce

Run (server, detached, ntfy):
  nohup papers/paper_e/scripts/run_paper_e.sh pilot-heads \
     .venv/bin/python papers/paper_e/scripts/run_heads_busbra_cv.py --workers 20 >/dev/null 2>&1 & disown
Smoke test first:  ... run_heads_busbra_cv.py --quick --workers 8
"""
from __future__ import annotations

import os
# one BLAS/OpenMP thread per worker process (parallelism comes from the process pool);
# must be set before numpy/torch are imported, and is inherited by spawned workers
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse, json, math, sys, time, traceback, warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
FEAT = ROOT / "papers/paper_e/results/features"
MAN = ROOT / "papers/paper_e/data/manifests/busbra.csv"
OUT = ROOT / "papers/paper_e/results/pilot"

ARMS = ["H-LIN", "H-MLP", "H-VQC", "H-QK", "H-RBF", "H-FOURIER", "H-FOURIER66",
        "C-UNENT", "C-SCRAMBLE", "C-SHUFFLE"]
TORCH_ARMS = {"H-MLP", "H-VQC", "C-UNENT", "C-SCRAMBLE", "C-SHUFFLE"}
SEEDS = list(range(2026, 2036))
LR = {"H-MLP": 1e-3, "H-VQC": 1e-2, "C-UNENT": 1e-2, "C-SCRAMBLE": 1e-2, "C-SHUFFLE": 1e-2}
BATCH, MAX_EPOCHS, PATIENCE = 64, 200, 20
LIN_C = 1.0                    # H-LIN and H-FOURIER: L2, C locked
SVM_C_GRID = [0.1, 1.0, 10.0]
QK_BANDWIDTH_GRID = [0.1, 0.25, 0.5, 1.0]   # angle scale for H-QK (pilot amendment, 12 Dec 2026)
RBF_GAMMA_GRID = ["scale", 0.01, 0.1, 1.0]
N_PCA = 8


# ----------------------------------------------------------------------------- data
def load_regime(regime: str):
    import torch
    blob = torch.load(FEAT / f"busbra_{regime}_dinov2_vitl14.pt", map_location="cpu", weights_only=False)
    X = blob["features"].numpy().astype(np.float64)
    ids = list(blob["image_ids"])
    m = pd.read_csv(MAN).set_index("image_id").loc[ids].reset_index()
    return X, m


def fold_split(m: pd.DataFrame, k: int):
    test = (m.test_fold == k).to_numpy()
    iv = m[f"inner_val_fold{k}"]
    inner = (iv == 1).to_numpy()
    train = (iv == 0).to_numpy()
    assert not (test & (inner | train)).any() and (test | inner | train).all()
    return train, inner, test


def pca8(X, fit_mask):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X[fit_mask])
    p = PCA(n_components=N_PCA, svd_solver="full").fit(sc.transform(X[fit_mask]))
    Z = p.transform(sc.transform(X))
    return Z, float(p.explained_variance_ratio_.sum())


def angles(Z):
    """Same pre-encoding as VQCHead at initialisation: per-sample LayerNorm, pi*sigmoid."""
    mu = Z.mean(1, keepdims=True)
    sd = np.sqrt(Z.var(1, keepdims=True) + 1e-5)
    return math.pi / (1 + np.exp(-(Z - mu) / sd))


# ----------------------------------------------------------------------------- quantum kernel (exact statevector)
def _iqp_tables(n=8):
    idx = np.arange(2 ** n)
    bits = (idx[:, None] >> np.arange(n)[None, :]) & 1      # bit q of index = wire q
    s = 1 - 2 * bits                                          # Z eigenvalue
    H = np.array([[1.0]])
    for _ in range(n):
        H = np.block([[H, H], [H, -H]])
    return s.astype(np.float64), H / np.sqrt(2 ** n)


_S, _H = _iqp_tables()


def iqp_states(theta, reps=2):
    """|psi(theta)> for the IQP map: reps x [H on all, RZ(theta_i), RZZ(theta_i*theta_{i+1}) linear]."""
    n = theta.shape[1]
    zz = theta[:, :-1] * theta[:, 1:]
    phase = theta @ _S.T + zz @ (_S[:, :-1] * _S[:, 1:]).T     # (N, 256)
    D = np.exp(-0.5j * phase)
    psi = np.zeros((theta.shape[0], 2 ** n), complex); psi[:, 0] = 1
    for _ in range(reps):
        psi = psi @ _H.T
        psi = psi * D
    return psi


def qkernel(A, B):
    return np.abs(A.conj() @ B.T) ** 2


def selftest_qk():
    import pennylane as qml
    rng = np.random.default_rng(0)
    th = rng.uniform(0, math.pi, (2, 8))
    dev = qml.device("default.qubit", wires=8)

    @qml.qnode(dev)
    def st(t):
        for _ in range(2):
            for q in range(8): qml.Hadamard(q)
            for q in range(8): qml.RZ(t[q], q)
            for q in range(7): qml.IsingZZ(t[q] * t[q + 1], wires=[q, q + 1])
        return qml.state()

    ref = np.stack([np.asarray(st(t)) for t in th])
    # PennyLane wire 0 is the most significant bit; reverse our bit order to compare
    perm = [int(format(i, "08b")[::-1], 2) for i in range(256)]
    mine = iqp_states(th)[:, perm]
    k_ref, k_mine = qkernel(ref, ref), qkernel(mine, mine)
    err = float(np.abs(k_ref - k_mine).max())
    print(f"QK self-test vs PennyLane: max kernel error {err:.2e}")
    assert err < 1e-10


# ----------------------------------------------------------------------------- sklearn arms
def grouped_cv_pick(make, grid, X, y, groups, seed):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    best, best_auc = None, -1
    for g in grid:
        aucs = []
        for tr, va in cv.split(X, y, groups):
            mdl = make(g, X[tr], y[tr], fit_only=True)
            aucs.append(roc_auc_score(y[va], mdl(X[va], X[tr])))
        a = float(np.mean(aucs))
        if a > best_auc:
            best, best_auc = g, a
    return best, best_auc


def grouped_platt(fit_svm, decision, n_fit, y, groups, seed):
    """Platt scaling fitted on patient-grouped 3-fold out-of-fold SVM decision values.
    fit_svm(train_idx) -> model; decision(model, idx) -> decision values for fit rows idx.
    Returns (a, b) with P = sigmoid(a*f + b); a is kept > 0 so the ranking (AUROC) of the
    SVM decision function is preserved."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    oof = np.zeros(n_fit)
    for tr, va in StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed).split(np.zeros(n_fit), y, groups):
        oof[va] = decision(fit_svm(tr), va)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(oof[:, None], y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    if a <= 1e-6:            # degenerate fold fits: fall back to a unit-slope sigmoid centred on the fit data
        a, b = 1.0, 0.0
    return a, b


def fourier_basis(theta, subset=None):
    B = np.ones((theta.shape[0], 1))
    for i in range(theta.shape[1]):
        c, s = np.cos(theta[:, i:i + 1]), np.sin(theta[:, i:i + 1])
        B = np.concatenate([B, B * c, B * s], axis=1)
    B = B[:, 1:]                                   # drop constant (intercept is fitted)
    return B if subset is None else B[:, subset]


def run_sklearn(arm, Z, y, groups, fit, test, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    info = {}
    if arm == "H-LIN":
        sc = StandardScaler().fit(Z[fit])
        m = LogisticRegression(C=LIN_C, class_weight="balanced", max_iter=5000).fit(sc.transform(Z[fit]), y[fit])
        return m.predict_proba(sc.transform(Z[test]))[:, 1], info
    if arm in ("H-FOURIER", "H-FOURIER66"):
        th = angles(Z)
        sub = None
        if arm == "H-FOURIER66":
            sub = np.sort(np.random.default_rng(seed).choice(3 ** 8 - 1, 66, replace=False))
            info["terms"] = sub.tolist()
        F = fourier_basis(th, sub)
        sc = StandardScaler().fit(F[fit])
        m = LogisticRegression(C=LIN_C, class_weight="balanced", max_iter=10000).fit(sc.transform(F[fit]), y[fit])
        return m.predict_proba(sc.transform(F[test]))[:, 1], info
    if arm == "H-QK":
        th = angles(Z)
        S_by_bw = {bw: iqp_states(bw * th) for bw in QK_BANDWIDTH_GRID}
        yf = y[fit]; gf = groups[fit]
        idx_f = np.flatnonzero(fit)

        def make(cb, tr_idx, ytr, fit_only=False):
            C, bw = cb
            Sb = S_by_bw[bw][idx_f]
            m = SVC(C=C, kernel="precomputed", class_weight="balanced").fit(qkernel(Sb[tr_idx], Sb[tr_idx]), ytr)
            return lambda va_idx, tr2: m.decision_function(qkernel(Sb[va_idx], Sb[tr2]))

        grid = [(C, bw) for C in SVM_C_GRID for bw in QK_BANDWIDTH_GRID]
        pos = np.arange(len(idx_f))
        (C, bw), a = grouped_cv_pick(make, grid, pos, yf, gf, seed)
        S = S_by_bw[bw]; Sf = S[fit]
        Kff = qkernel(Sf, Sf)
        fit_svm = lambda tr: (SVC(C=C, kernel="precomputed", class_weight="balanced").fit(Kff[np.ix_(tr, tr)], yf[tr]), tr)
        dec = lambda mt, va: mt[0].decision_function(Kff[np.ix_(va, mt[1])])
        pa, pb = grouped_platt(fit_svm, dec, len(yf), yf, gf, seed)
        m = SVC(C=C, kernel="precomputed", class_weight="balanced").fit(Kff, yf)
        f = m.decision_function(qkernel(S[test], Sf))
        info.update(C=C, bandwidth=bw, inner_cv_auc=a, platt_a=pa, platt_b=pb)
        return 1 / (1 + np.exp(-(pa * f + pb))), info
    if arm == "H-RBF":
        sc = StandardScaler().fit(Z[fit])
        Xs = sc.transform(Z); Xf = Xs[fit]
        grid = [(C, g) for C in SVM_C_GRID for g in RBF_GAMMA_GRID]

        def make(cg, Xtr, ytr, fit_only=False):
            m = SVC(C=cg[0], gamma=cg[1], kernel="rbf", class_weight="balanced").fit(Xtr, ytr)
            return lambda Xv, Xt: m.decision_function(Xv)

        yf, gf = y[fit], groups[fit]
        cg, a = grouped_cv_pick(make, grid, Xf, yf, gf, seed)
        mk = lambda tr: SVC(C=cg[0], gamma=cg[1], kernel="rbf", class_weight="balanced").fit(Xf[tr], yf[tr])
        pa, pb = grouped_platt(mk, lambda mm, va: mm.decision_function(Xf[va]), len(yf), yf, gf, seed)
        m = SVC(C=cg[0], gamma=cg[1], kernel="rbf", class_weight="balanced").fit(Xf, yf)
        f = m.decision_function(Xs[test])
        info.update(C=cg[0], gamma=cg[1], inner_cv_auc=a, platt_a=pa, platt_b=pb)
        return 1 / (1 + np.exp(-(pa * f + pb))), info
    raise ValueError(arm)


# ----------------------------------------------------------------------------- torch arms
def _vqc_module():
    """Load src/models/vqc.py (the exact Paper B/D circuit) as a file, bypassing
    src/models/__init__.py, which imports the EfficientNet encoder (torchvision)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("paper_bd_vqc", ROOT / "src/models/vqc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_torch(arm):
    import torch.nn as nn
    if arm == "H-MLP":
        return nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 2))
    VQCHead = _vqc_module().VQCHead
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        h = VQCHead(n_qubits=8, n_layers=2, entanglement="none" if arm == "C-UNENT" else "linear",
                    encoding="angle_y", data_reuploading=False, full_readout=True,
                    backend="default.qubit", diff_method="backprop")
    if arm == "C-SCRAMBLE":
        for p in list(h.feature_norm.parameters()) + list(h.quantum_layer.parameters()):
            p.requires_grad_(False)
    return h


def run_torch(arm, Z, y, train, inner, test, seed):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed); np.random.seed(seed)
    ytr, yva = y[train].copy(), y[inner].copy()
    if arm == "C-SHUFFLE":
        r = np.random.default_rng(seed)
        ytr, yva = r.permutation(ytr), r.permutation(yva)
    Xtr = torch.tensor(Z[train], dtype=torch.float32); Ytr = torch.tensor(ytr)
    Xva = torch.tensor(Z[inner], dtype=torch.float32); Yva = torch.tensor(yva)
    Xte = torch.tensor(Z[test], dtype=torch.float32)
    counts = np.bincount(ytr, minlength=2)
    w = torch.tensor(len(ytr) / (2 * np.maximum(counts, 1)), dtype=torch.float32)
    model = build_torch(arm)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR[arm])
    g = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, bad, ep = math.inf, None, 0, 0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        for b in torch.randperm(len(Xtr), generator=g).split(BATCH):
            opt.zero_grad()
            F.cross_entropy(model(Xtr[b]), Ytr[b], weight=w).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(model(Xva), Yva, weight=w))
        if vl < best - 1e-6:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(Xte), 1)[:, 1].numpy()
    return p, dict(best_epoch=best_ep, n_epochs=ep, best_val_loss=best, n_trainable=n_params)


# ----------------------------------------------------------------------------- task runner
_CACHE = {}


def task(args):
    regime, k, arm, seed, quick, out_dir = args
    tdir = Path(out_dir) / "tasks"
    tdir.mkdir(parents=True, exist_ok=True)
    out = tdir / f"{regime}_f{k}_{arm}_s{seed}.csv"
    if out.exists():
        return dict(task=out.stem, status="cached")
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    global MAX_EPOCHS
    if quick:
        MAX_EPOCHS = 15
    try:
        t0 = time.time()
        if regime not in _CACHE:
            _CACHE[regime] = load_regime(regime)
        X, m = _CACHE[regime]
        train, inner, test = fold_split(m, k)
        Z, evr = pca8(X, train | inner)
        y = m.label.to_numpy().astype(int)
        groups = m.patient_id.astype(str).to_numpy()
        if arm in TORCH_ARMS:
            p, info = run_torch(arm, Z, y, train, inner, test, seed)
        else:
            p, info = run_sklearn(arm, Z, y, groups, train | inner, test, seed)
        res = pd.DataFrame(dict(regime=regime, arm=arm, seed=seed, fold=k, image_id=m.image_id[test],
                                patient_id=m.patient_id[test], label=y[test], prob=p))
        tmp = out.with_suffix(".tmp")
        res.to_csv(tmp, index=False); tmp.replace(out)
        info.update(task=out.stem, regime=regime, arm=arm, seed=seed, fold=k, pca_evr=evr,
                    seconds=round(time.time() - t0, 1), status="ok")
        info.pop("terms", None)
        (tdir / f"{out.stem}.json").write_text(json.dumps(info))
        return info
    except Exception:
        return dict(task=out.stem, status="error", error=traceback.format_exc()[-1500:])


def notify(title, body):
    f = Path(os.environ.get("MBC_NTFY_TOPIC_FILE", Path.home() / ".config/mbc/ntfy_topic"))
    if not f.is_file():
        return
    import urllib.request
    try:
        urllib.request.urlopen(urllib.request.Request(
            f"https://ntfy.sh/{f.read_text().strip()}", data=body.encode(), headers={"Title": title}), timeout=10)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", nargs="+", default=["whole", "roi"])
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--quick", action="store_true", help="smoke test: fold 1, 2 seeds, 15 epochs; writes to pilot_quick/")
    a = ap.parse_args()
    global OUT
    if a.quick:
        OUT = ROOT / "papers/paper_e/results/pilot_quick"
        a.folds, a.seeds = [1], a.seeds[:2]
    (OUT / "tasks").mkdir(parents=True, exist_ok=True)
    selftest_qk()
    cfg = dict(arms=a.arms, regimes=a.regimes, folds=a.folds, seeds=a.seeds, lr=LR, batch=BATCH,
               max_epochs=15 if a.quick else MAX_EPOCHS, patience=PATIENCE, lin_C=LIN_C,
               svm_C_grid=SVM_C_GRID, rbf_gamma_grid=RBF_GAMMA_GRID, qk_bandwidth_grid=QK_BANDWIDTH_GRID, n_pca=N_PCA, quick=a.quick,
               manifest=str(MAN.relative_to(ROOT)))
    (OUT / "config.json").write_text(json.dumps(cfg, indent=1))
    # slow (quantum) tasks first so the pool stays busy
    order = {"H-VQC": 0, "C-UNENT": 0, "C-SCRAMBLE": 0, "C-SHUFFLE": 0, "H-QK": 1}
    tasks = sorted([(r, k, arm, s, a.quick, str(OUT)) for r in a.regimes for k in a.folds for arm in a.arms for s in a.seeds],
                   key=lambda t: (order.get(t[2], 2), t[0], t[1], t[2], t[3]))
    print(f"{len(tasks)} tasks, {a.workers} workers -> {OUT}", flush=True)
    done, errors, t0, marks = 0, 0, time.time(), {25, 50, 75}
    with get_context("spawn").Pool(a.workers, maxtasksperchild=50) as pool:
        for info in pool.imap_unordered(task, tasks):
            done += 1
            if info["status"] == "error":
                errors += 1
                print(f"ERROR {info['task']}\n{info['error']}", flush=True)
            elif info["status"] == "ok":
                print(f"[{done}/{len(tasks)}] {info['task']} {info['seconds']}s "
                      f"{'ep ' + str(info.get('best_epoch')) if 'best_epoch' in info else ''}", flush=True)
            pct = 100 * done // len(tasks)
            for mk in sorted(marks):
                if pct >= mk:
                    marks.discard(mk)
                    notify(f"Paper E pilot {mk}%", f"{done}/{len(tasks)} tasks, {errors} errors, "
                                                   f"{(time.time() - t0) / 60:.0f} min")
    files = sorted((OUT / "tasks").glob("*.csv"))
    if not files:
        print(f"no task output; {errors} errors"); sys.exit(1)
    pd.concat([pd.read_csv(f) for f in files]).to_csv(OUT / "oof_predictions.csv.gz", index=False)
    runs = [json.loads(f.read_text()) for f in sorted((OUT / "tasks").glob("*.json"))]
    pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)
    print(f"done: {len(files)} task files, {errors} errors, {(time.time() - t0) / 60:.1f} min")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
