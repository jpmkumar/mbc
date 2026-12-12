#!/usr/bin/env python
"""Paper E confirmatory analysis (protocol sections 6-8).

Seed-ensemble prediction (mean probability over seeds) per regime x arm x cohort, then:
  * AUROC (ensemble; per-seed mean and SD), AUPRC;
  * calibration: ECE (15 equal-mass bins), Brier, calibration intercept (logistic
    recalibration with logit(p) as offset) and slope (logit(p) as covariate);
  * threshold transport: per arm and regime, the threshold reaching sensitivity >= 0.90
    on BUS-BRA out-of-fold seed-ensemble predictions (pilot); external sensitivity and
    specificity at that threshold;
  * paired DeltaAUROC contrasts with a cluster bootstrap (B = 2,000; patient clusters;
    image clusters where patients are unknown): estimate, 90% and 95% percentile CIs,
    TOST p (equivalence, margin delta) and two-sided p; decision per section 8:
    equivalent (90% CI inside +-delta), VQC inferior (95% upper < 0), VQC superior
    (95% lower > 0), otherwise inconclusive;
  * multiplicity: co-primary (BrEaST, W and R) Holm across the two contrasts at 0.05,
    for the TOST p and for the two-sided p; secondary contrasts Holm within families;
  * sensitivity analyses: unmarked images only (BUSI, BUS-UCLM); BrEaST
    biopsy-confirmed only.

Reads external labels from the manifests ONLY when preregistration/paper_e_lock.json has
status LOCKED. --dry-run analyses the pilot's BUS-BRA out-of-fold predictions as if they
were a cohort called 'busbra_oof' (no external file is opened).
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
MAN = ROOT / "papers/paper_e/data/manifests"
LOCK = ROOT / "preregistration/paper_e_lock.json"
DELTA = 0.030
B = 2000
PRIMARY = ("H-VQC", "H-MLP")
SECONDARY = [("H-VQC", "H-FOURIER"), ("H-VQC", "H-FOURIER66"), ("H-VQC", "H-LIN"), ("H-VQC", "C-UNENT"),
             ("H-VQC", "C-SCRAMBLE"), ("H-VQC", "C-SHUFFLE"), ("H-QK", "H-RBF"), ("H-QK", "H-VQC")]


# ----------------------------------------------------------------------------- metrics
def auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s); npos = y.sum(); nneg = len(y) - npos
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def auc_rows(Y, S):
    from scipy.stats import rankdata
    R = rankdata(S, axis=1); npos = Y.sum(1); nneg = Y.shape[1] - npos
    return ((R * Y).sum(1) - npos * (npos + 1) / 2) / (npos * nneg)


def auprc(y, s):
    o = np.argsort(-s, kind="mergesort"); yy = y[o]
    prec = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / yy.sum())


def ece_equal_mass(y, p, bins=15):
    o = np.argsort(p, kind="mergesort")
    e = 0.0
    for chunk in np.array_split(o, bins):
        if len(chunk):
            e += len(chunk) / len(p) * abs(y[chunk].mean() - p[chunk].mean())
    return float(e)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calib_intercept_slope(y, p):
    """Slope: logistic regression of y on logit(p). Intercept: intercept-only model with
    logit(p) as offset (calibration-in-the-large). Newton-Raphson, no penalty."""
    x = _logit(p)

    def newton(X, off):
        b = np.zeros(X.shape[1])
        for _ in range(100):
            eta = X @ b + off; mu = 1 / (1 + np.exp(-eta))
            g = X.T @ (y - mu); Hm = X.T @ (X * (mu * (1 - mu))[:, None])
            step = np.linalg.solve(Hm + 1e-10 * np.eye(len(b)), g)
            b += step
            if np.abs(step).max() < 1e-10:
                break
        return b
    slope = newton(np.column_stack([np.ones_like(x), x]), np.zeros_like(x))[1]
    intercept = newton(np.ones((len(x), 1)), x)[0]
    return float(intercept), float(slope)


def threshold_at_sensitivity(y, p, target=0.90):
    pos = np.sort(p[y == 1])[::-1]
    k = math.ceil(target * len(pos))           # need at least k positives at or above t
    return float(pos[k - 1])


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


# ----------------------------------------------------------------------------- bootstrap
def cluster_boot(df, a, b, rng, n_boot=B):
    """df rows = images with columns label, cluster, a, b. Returns bootstrap DeltaAUROC."""
    y = df.label.to_numpy().astype(int); sa = df[a].to_numpy(); sb = df[b].to_numpy()
    cl = df.cluster.astype(str).to_numpy()
    groups = pd.Series(np.arange(len(df))).groupby(cl).apply(np.array).tolist()
    sizes = np.array([len(g) for g in groups])
    out = np.empty(n_boot)
    if (sizes == 1).all():                     # one image per cluster: vectorised
        idx = rng.integers(0, len(df), (n_boot, len(df)))
        for k in range(0, n_boot, 500):
            J = idx[k:k + 500]; Y = y[J]
            out[k:k + 500] = auc_rows(Y, sa[J]) - auc_rows(Y, sb[J])
        return out
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        J = np.concatenate([groups[g] for g in pick])
        if y[J].min() == y[J].max():
            out[i] = np.nan; continue
        out[i] = auc(y[J], sa[J]) - auc(y[J], sb[J])
    return out[~np.isnan(out)]


def contrast(df, a, b, rng, delta=DELTA):
    y = df.label.to_numpy().astype(int)
    est = auc(y, df[a].to_numpy()) - auc(y, df[b].to_numpy())
    bd = cluster_boot(df, a, b, rng)
    l90, u90 = np.quantile(bd, [0.05, 0.95]); l95, u95 = np.quantile(bd, [0.025, 0.975])
    p_tost = float(max(np.mean(bd <= -delta), np.mean(bd >= delta)))
    p_two = float(min(1.0, 2 * min(np.mean(bd <= 0), np.mean(bd >= 0))))
    eq = -delta < l90 and u90 < delta
    diff = "inferior" if u95 < 0 else "superior" if l95 > 0 else None
    dec = (f"equivalent ({diff}, within margin)" if eq and diff else
           "equivalent" if eq else diff or "inconclusive")
    return dict(a=a, b=b, delta_auroc=est, ci90=[float(l90), float(u90)], ci95=[float(l95), float(u95)],
                p_tost=p_tost, p_two_sided=p_two, decision_unadjusted=dec, n=len(df), n_boot=len(bd))


# ----------------------------------------------------------------------------- data
def load_predictions(pred_dir: Path, dry: bool, pilot: Path):
    if dry:
        d = pd.read_csv(pilot / "oof_predictions.csv.gz")
        d["cohort"] = "busbra_oof"
        return d[["regime", "arm", "seed", "cohort", "image_id", "prob"]]
    parts = []
    for f in sorted(pred_dir.glob("*.csv")):
        regime, rest = f.stem.split("_", 1)
        arm, seed = rest.rsplit("_s", 1)
        x = pd.read_csv(f); x["regime"] = regime; x["arm"] = arm; x["seed"] = int(seed)
        parts.append(x)
    return pd.concat(parts, ignore_index=True)


def cohort_labels(cohort):
    if cohort == "busbra_oof":
        m = pd.read_csv(MAN / "busbra.csv")
    else:
        m = pd.read_csv(MAN / f"{cohort}.csv")
    m["cluster"] = np.where(m.patient_id.isna() | (m.patient_id.astype(str).str.len() == 0),
                            m.image_id.astype(str), m.patient_id.astype(str))
    keep = ["image_id", "label", "cluster", "marked"] + (["verification"] if "verification" in m else [])
    return m[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pred-dir", default="papers/paper_e/results/final/preds")
    ap.add_argument("--pilot-dir", default="papers/paper_e/results/pilot")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    if not a.dry_run:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import paper_e_lock
        paper_e_lock.require_locked()   # status LOCKED and every locked file unchanged
    out = ROOT / (a.out or ("papers/paper_e/results/analysis_dryrun" if a.dry_run else "papers/paper_e/results/analysis"))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    pilot = ROOT / a.pilot_dir
    d = load_predictions(ROOT / a.pred_dir, a.dry_run, pilot)
    d = d[d.cohort != "busbra"] if not a.dry_run else d     # in-sample BUS-BRA scores are not an outcome
    ens = d.groupby(["regime", "arm", "cohort", "image_id"], as_index=False).prob.mean()

    # thresholds from pilot OOF (BUS-BRA), seed ensemble
    po = pd.read_csv(pilot / "oof_predictions.csv.gz")
    pe = po.groupby(["regime", "arm", "image_id", "label"], as_index=False).prob.mean()
    thr = {(r, arm): threshold_at_sensitivity(g.label.to_numpy().astype(int), g.prob.to_numpy())
           for (r, arm), g in pe.groupby(["regime", "arm"])}

    metrics, contrasts = [], []
    subsets = {"all": lambda m: m}
    for cohort in sorted(ens.cohort.unique()):
        lab = cohort_labels(cohort)
        variants = {"all": lab}
        if lab.marked.astype(str).isin(["0", "1", "0.0", "1.0"]).all():
            variants["unmarked"] = lab[lab.marked.astype(float) == 0]
        if "verification" in lab:
            variants["biopsy_only"] = lab[lab.verification == "confirmed by biopsy"]
        for regime in sorted(ens.regime.unique()):
            wide = ens[(ens.cohort == cohort) & (ens.regime == regime)].pivot(index="image_id", columns="arm", values="prob")
            for vname, lv in variants.items():
                df = lv.merge(wide, left_on="image_id", right_index=True, how="inner")
                if len(df) != len(lv):
                    sys.exit(f"{cohort}/{regime}/{vname}: {len(lv) - len(df)} images without predictions")
                y = df.label.to_numpy().astype(int)
                for arm in wide.columns:
                    p = df[arm].to_numpy()
                    seeds = d[(d.cohort == cohort) & (d.regime == regime) & (d.arm == arm)]
                    seeds = seeds[seeds.image_id.isin(df.image_id)].merge(df[["image_id", "label"]], on="image_id")
                    per_seed = [auc(g.label.to_numpy().astype(int), g.prob.to_numpy()) for _, g in seeds.groupby("seed")]
                    ci, cs = calib_intercept_slope(y, p)
                    t = thr[(regime, arm)]
                    metrics.append(dict(cohort=cohort, subset=vname, regime=regime, arm=arm, n=len(df), n_pos=int(y.sum()),
                                        auroc=auc(y, p), auroc_seed_mean=float(np.mean(per_seed)),
                                        auroc_seed_sd=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan,
                                        auprc=auprc(y, p), ece15=ece_equal_mass(y, p), brier=float(np.mean((p - y) ** 2)),
                                        calib_intercept=ci, calib_slope=cs, threshold=t,
                                        sensitivity_at_t=float((p[y == 1] >= t).mean()),
                                        specificity_at_t=float((p[y == 0] < t).mean())))
                for A, Bm in [PRIMARY] + SECONDARY:
                    if {A, Bm} <= set(wide.columns):
                        r = contrast(df, A, Bm, rng)
                        r.update(cohort=cohort, subset=vname, regime=regime,
                                 family="primary" if ((A, Bm) == PRIMARY and cohort in ("breast", "busbra_oof") and vname == "all")
                                 else f"secondary:{A}-{Bm}" if vname == "all" else f"sensitivity:{vname}")
                        contrasts.append(r)
                print(f"{cohort} {regime} {vname}: n={len(df)}", flush=True)
    M = pd.DataFrame(metrics); C = pd.DataFrame(contrasts)
    # Holm within families
    C["p_tost_holm"] = np.nan; C["p_two_holm"] = np.nan
    for fam, g in C.groupby("family"):
        for col, adj in [("p_tost", "p_tost_holm"), ("p_two_sided", "p_two_holm")]:
            h = holm({i: v for i, v in g[col].items()})
            for i, v in h.items():
                C.loc[i, adj] = v
    # Holm-adjusted decision (section 8)
    def adj_dec(r):
        # equivalence and a difference can both hold (a real but sub-margin difference); report both
        eq = r.p_tost_holm < 0.05
        diff = ("superior" if r.delta_auroc > 0 else "inferior") if r.p_two_holm < 0.05 else None
        if eq and diff:
            return f"equivalent ({diff}, within margin)"
        return "equivalent" if eq else diff or "inconclusive"
    C["decision_holm"] = C.apply(adj_dec, axis=1)
    M.to_csv(out / "metrics.csv", index=False)
    C.to_json(out / "contrasts.json", orient="records", indent=1)
    C.drop(columns=["ci90", "ci95"]).assign(ci90=C.ci90.astype(str), ci95=C.ci95.astype(str)).to_csv(out / "contrasts.csv", index=False)

    L = [f"# Paper E {'DRY RUN (pilot BUS-BRA OOF)' if a.dry_run else 'confirmatory analysis'}", "",
         f"δ = {DELTA}; bootstrap B = {B}; seed {a.seed}", "", "## Co-primary and contrasts", "",
         "| cohort | subset | regime | contrast | ΔAUROC | 90% CI | 95% CI | p TOST (Holm) | p two-sided (Holm) | decision (Holm) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in C.sort_values(["family", "cohort", "subset", "regime"]).itertuples():
        L.append(f"| {r.cohort} | {r.subset} | {r.regime} | {r.a} − {r.b} | {r.delta_auroc:+.4f} | "
                 f"[{r.ci90[0]:+.4f}, {r.ci90[1]:+.4f}] | [{r.ci95[0]:+.4f}, {r.ci95[1]:+.4f}] | "
                 f"{r.p_tost:.4f} ({r.p_tost_holm:.4f}) | {r.p_two_sided:.4f} ({r.p_two_holm:.4f}) | {r.decision_holm} |")
    L += ["", "## Metrics (seed ensemble)", "", "```", M.round(4).to_string(index=False), "```", ""]
    (out / "analysis.md").write_text("\n".join(L))
    print("\n".join(L[:12 + len(C)]))
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
