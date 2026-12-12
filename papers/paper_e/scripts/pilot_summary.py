#!/usr/bin/env python
"""Paper E pilot summary (protocol section 11) -> equivalence margin.

Reads papers/paper_e/results/pilot/{oof_predictions.csv.gz, runs.csv} (BUS-BRA only).
Per regime:
  1. out-of-fold AUROC per arm: seed-ensemble (mean probability over seeds, the
     protocol's prediction rule) and per-seed mean / SD; AUPRC (ensemble);
  2. Pearson / Spearman correlation of H-VQC and H-MLP ensemble probabilities;
  3. DeltaAUROC(H-VQC - H-MLP) on all BUS-BRA out-of-fold predictions with a
     patient-level bootstrap 90% CI; and the 90% CI half-width achievable at
     BrEaST's size: R draws of one image per patient, 98 malignant + 154 benign
     patients, each with B bootstrap resamples; half-width = (q95 - q05) / 2.
     The margin statistic is the median half-width over draws (90th percentile also shown);
     H-VQC - H-MLP uses all draws x B; other contrasts 50 draws x 1,000 (descriptive only);
  4. run time and early-stopping epoch per arm (median best epoch is the refit epoch
     for the final all-BUS-BRA models, protocol section 3).
Margin rule (PLAN.md): delta = max(0.03, larger of the two regimes' median half-widths),
rounded up to the next 0.005; if it exceeds 0.06 BrEaST alone cannot support an
equivalence claim (flagged).
"""
from __future__ import annotations

import argparse, json, math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
N_POS, N_NEG = 98, 154
CONTRASTS = [("H-VQC", "H-MLP"), ("H-VQC", "H-FOURIER"), ("H-VQC", "H-FOURIER66"), ("H-VQC", "H-LIN"),
             ("H-VQC", "C-UNENT"), ("H-QK", "H-RBF"), ("H-QK", "H-VQC")]


def auc(y, s):
    """Mann-Whitney AUROC with average ranks for ties."""
    from scipy.stats import rankdata
    r = rankdata(s)
    npos = y.sum(); nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def auprc(y, s):
    o = np.argsort(-s); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def auc_rows(Y, S):
    """AUROC per row of (B, n) label / score matrices (average ranks for ties)."""
    from scipy.stats import rankdata
    R = rankdata(S, axis=1)
    npos = Y.sum(1); nneg = Y.shape[1] - npos
    return ((R * Y).sum(1) - npos * (npos + 1) / 2) / (npos * nneg)


def boot_delta(y, a, b, idx_sets):
    """DeltaAUROC for each index set; equal-length sets are scored in one vectorised pass."""
    lens = {len(i) for i in idx_sets}
    if len(lens) == 1:
        I = np.stack(idx_sets)
        out = np.empty(len(I))
        for k in range(0, len(I), 500):          # chunks keep memory small
            J = I[k:k + 500]
            Y = y[J]
            out[k:k + 500] = auc_rows(Y, a[J]) - auc_rows(Y, b[J])
        return out
    return np.array([auc(y[i], a[i]) - auc(y[i], b[i]) for i in idx_sets])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="papers/paper_e/results/pilot")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    D = ROOT / a.dir
    d = pd.read_csv(D / "oof_predictions.csv.gz")
    runs = pd.read_csv(D / "runs.csv") if (D / "runs.csv").exists() else pd.DataFrame()
    rng = np.random.default_rng(a.seed)
    # self-check: vectorised bootstrap AUROC equals the scalar version
    _y = rng.integers(0, 2, 80); _a = np.round(rng.random(80), 2); _b = rng.random(80)
    _I = [rng.integers(0, 80, 80) for _ in range(5)]
    assert np.allclose(boot_delta(_y, _a, _b, _I),
                       [auc(_y[i], _a[i]) - auc(_y[i], _b[i]) for i in _I]), "vectorised AUROC mismatch"
    L = ["# Paper E pilot summary (BUS-BRA only, development-internal)", "",
         f"Source: `{a.dir}`; {d.seed.nunique()} seeds, folds {sorted(d.fold.unique())}, "
         f"{d.image_id.nunique()} images.", ""]
    out = {"regimes": {}}
    halfw_for_margin = []
    for regime, g in d.groupby("regime"):
        print(f"[{regime}] start", flush=True)
        L += [f"## Regime: {regime}", ""]
        ens = g.groupby(["arm", "image_id", "patient_id", "label"], as_index=False).prob.mean()
        wide = ens.pivot(index=["image_id", "patient_id", "label"], columns="arm", values="prob").reset_index()
        y = wide.label.to_numpy().astype(int)
        # 1. per-arm AUROC
        rows = []
        for arm in sorted(g.arm.unique()):
            per_seed = [auc(s.label.to_numpy().astype(int), s.prob.to_numpy())
                        for _, s in g[g.arm == arm].groupby("seed")]
            rows.append(dict(arm=arm, auroc_ensemble=auc(y, wide[arm].to_numpy()),
                             auroc_seed_mean=np.mean(per_seed), auroc_seed_sd=np.std(per_seed, ddof=1) if len(per_seed) > 1 else np.nan,
                             auprc_ensemble=auprc(y, wide[arm].to_numpy())))
        t = pd.DataFrame(rows).sort_values("auroc_ensemble", ascending=False)
        L += ["| arm | AUROC (ensemble) | AUROC seed mean | seed SD | AUPRC |", "|---|---|---|---|---|"]
        L += [f"| {r.arm} | {r.auroc_ensemble:.3f} | {r.auroc_seed_mean:.3f} | {r.auroc_seed_sd:.4f} | {r.auprc_ensemble:.3f} |"
              for r in t.itertuples()]
        reg = {"arms": t.round(4).to_dict("records")}
        # 2. correlation
        if {"H-VQC", "H-MLP"} <= set(wide.columns):
            pr = float(np.corrcoef(wide["H-VQC"], wide["H-MLP"])[0, 1])
            sp = float(pd.Series(wide["H-VQC"]).rank().corr(pd.Series(wide["H-MLP"]).rank()))
            L += ["", f"Correlation of H-VQC and H-MLP ensemble probabilities: Pearson {pr:.3f}, Spearman {sp:.3f}"]
            reg["corr_vqc_mlp"] = dict(pearson=pr, spearman=sp)
        # 3. contrasts
        pats = wide.groupby("patient_id").indices
        pid = list(pats)
        L += ["", "| contrast | ΔAUROC (all BUS-BRA) | 90% CI (patient bootstrap) | median 90% half-width at n=252 | 90th pct half-width |",
              "|---|---|---|---|---|"]
        reg["contrasts"] = {}
        # BrEaST-size draws: one random image per patient, 98 malignant / 154 benign patients
        plab = wide.groupby("patient_id").label.max()
        pos_p, neg_p = plab[plab == 1].index.to_numpy(), plab[plab == 0].index.to_numpy()
        draws = []
        for _ in range(a.draws):
            chosen = np.concatenate([rng.choice(pos_p, N_POS, replace=False), rng.choice(neg_p, N_NEG, replace=False)])
            idx = np.array([rng.choice(pats[p]) for p in chosen])
            boots = [idx[rng.integers(0, len(idx), len(idx))] for _ in range(a.boot)]
            draws.append((idx, boots))
        full_boot = []
        for _ in range(a.boot):
            pick = rng.choice(len(pid), len(pid))
            full_boot.append(np.concatenate([pats[pid[k]] for k in pick]))
        for A_, B_ in CONTRASTS:
            if not {A_, B_} <= set(wide.columns):
                continue
            print(f"[{regime}] {A_} vs {B_} ...", flush=True)
            sa, sb = wide[A_].to_numpy(), wide[B_].to_numpy()
            delta = auc(y, sa) - auc(y, sb)
            bd = boot_delta(y, sa, sb, full_boot)
            lo, hi = np.quantile(bd, [0.05, 0.95])
            hw = []
            use = draws if (A_, B_) == ("H-VQC", "H-MLP") else draws[:50]
            for idx, boots in use:
                boots = boots if (A_, B_) == ("H-VQC", "H-MLP") else boots[:1000]
                bb = boot_delta(y, sa, sb, boots)  # noqa
                q05, q95 = np.quantile(bb, [0.05, 0.95])
                hw.append((q95 - q05) / 2)
            hw = np.array(hw)
            name = f"{A_} − {B_}"
            L.append(f"| {name} | {delta:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {np.median(hw):.4f} | {np.quantile(hw, 0.9):.4f} |")
            reg["contrasts"][name] = dict(delta=delta, ci90=[lo, hi], halfwidth_n252_median=float(np.median(hw)),
                                          halfwidth_n252_p90=float(np.quantile(hw, 0.9)))
            if (A_, B_) == ("H-VQC", "H-MLP"):
                halfw_for_margin.append((regime, float(np.median(hw))))
        # 4. runtime / epochs
        if len(runs):
            r = runs[runs.regime == regime]
            agg = r.groupby("arm").agg(tasks=("seconds", "size"), sec_mean=("seconds", "mean"),
                                       sec_total=("seconds", "sum"))
            if "best_epoch" in r:
                agg["best_epoch_median"] = r.groupby("arm").best_epoch.median()
                agg["hit_max_epochs"] = r.groupby("arm").apply(lambda z: int((z.n_epochs >= 200).sum()) if "n_epochs" in z else 0)
            L += ["", "Run time and early stopping:", "", "```\n" + agg.round(1).to_string() + "\n```"]
            reg["refit_epoch"] = {k: (None if pd.isna(v) else int(round(v)))
                                  for k, v in agg.get("best_epoch_median", pd.Series(dtype=float)).items()}
        out["regimes"][regime] = reg
        L.append("")
    # margin
    hwmax = max(h for _, h in halfw_for_margin) if halfw_for_margin else float("nan")
    delta = math.ceil(max(0.03, hwmax) / 0.005 - 1e-9) * 0.005
    flag = delta > 0.06
    L += ["## Equivalence margin", "",
          "Median 90% CI half-width of ΔAUROC(H-VQC − H-MLP) at BrEaST size: " +
          ", ".join(f"{r} {h:.4f}" for r, h in halfw_for_margin),
          f"δ = max(0.03, {hwmax:.4f}) rounded up to 0.005 = **{delta:.3f}**",
          ("**Half-width exceeds 0.06: BrEaST alone cannot support equivalence; "
           "amend (pooled BrEaST + BUSI co-primary) before lock.**") if flag else "Within 0.06: BrEaST alone is adequate.", ""]
    out["margin"] = dict(halfwidths=dict(halfw_for_margin), delta=delta, exceeds_006=flag,
                         draws=a.draws, boot=a.boot, seed=a.seed)
    (D / "pilot_summary.md").write_text("\n".join(L))
    (D / "pilot_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
