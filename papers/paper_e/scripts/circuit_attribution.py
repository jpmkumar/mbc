#!/usr/bin/env python
"""Paper E secondary outcome 6: circuit attribution for H-VQC (protocol section 7).

For every final H-VQC model (regime x seed) the trained circuit is re-simulated exactly
in torch (8-qubit state vector; verified against the PennyLane VQCHead on load), so
circuit components can be neutralised by identity substitution:
  layer grouping (4): layer-1 rotations, layer-1 CNOT chain, layer-2 rotations,
                      layer-2 CNOT chain   (rotation angles -> 0; CNOT chain -> removed)
  qubit grouping (8): all trained rotation angles on qubit q (both layers) -> 0
The data encoding, LayerNorm and linear read-out are never neutralised.
Value of a coalition S = AUROC of the model with only the components in S active.
Shapley values are EXACT (all 2^4 and 2^8 coalitions).
Validation: deletion fidelity (AUROC drop when the top-ranked group alone is
neutralised vs the mean drop over the other groups), rank stability across the 10
seeds (Kendall's W) and agreement of seed-mean Shapley vectors between BUS-BRA and
each external cohort (Spearman rho). BUS-BRA values use the final (all-BUS-BRA)
models, i.e. in-sample.

  --dry-run : models from results/final_dryrun, cohort BUS-BRA only
  confirmatory: models from results/final, cohorts BUS-BRA + externals (lock required)
"""
from __future__ import annotations

import argparse, itertools, json, math, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import run_heads_busbra_cv as H
import fit_final_and_score as FF
import analyze_external as AE

NQ, NL = 8, 2
RY = lambda t: torch.stack([torch.stack([torch.cos(t / 2), -torch.sin(t / 2)], -1),
                            torch.stack([torch.sin(t / 2), torch.cos(t / 2)], -1)], -2).to(torch.complex128)


def RZ(t):
    z = torch.zeros_like(t)
    e0 = torch.polar(torch.ones_like(t), -t / 2); e1 = torch.polar(torch.ones_like(t), t / 2)
    return torch.stack([torch.stack([e0, z.to(e0.dtype)], -1), torch.stack([z.to(e0.dtype), e1], -1)], -2)


def apply1(psi, U, q):
    """psi (B, 2,...,2) with wire 0 first; U (2,2) or (B,2,2)."""
    psi = psi.movedim(q + 1, -1)
    psi = (psi.unsqueeze(-2) @ (U.transpose(-1, -2) if U.dim() == 2 else
           U.transpose(-1, -2).reshape(U.shape[0], *([1] * (psi.dim() - 2)), 2, 2))).squeeze(-2)
    return psi.movedim(-1, q + 1)


def cnot(psi, c, t):
    psi = psi.clone()
    sel = [slice(None)] * psi.dim(); sel[c + 1] = 1
    block = psi[tuple(sel)]                      # removes axis c+1
    t_axis = (t + 1) if t < c else t             # position of target axis in block
    psi[tuple(sel)] = torch.flip(block, dims=[t_axis])
    return psi


def circuit_expvals(angles, W, rot_mask, ent_mask):
    """angles (B,8) encoding; W (2,8,2) trained; rot_mask (2,8) 0/1; ent_mask (2,) 0/1."""
    B = angles.shape[0]
    psi = torch.zeros((B,) + (2,) * NQ, dtype=torch.complex128); psi[(slice(None),) + (0,) * NQ] = 1
    for q in range(NQ):
        psi = apply1(psi, RY(angles[:, q]), q)
    for l in range(NL):
        for q in range(NQ):
            psi = apply1(psi, RY(W[l, q, 0] * rot_mask[l, q]), q)
            psi = apply1(psi, RZ(W[l, q, 1] * rot_mask[l, q]), q)
        if ent_mask[l]:
            for q in range(NQ - 1):
                psi = cnot(psi, q, q + 1)
    prob = psi.abs() ** 2
    ev = []
    for q in range(NQ):
        p = prob.movedim(q + 1, 1).reshape(B, 2, -1).sum(-1)
        ev.append(p[:, 0] - p[:, 1])
    return torch.stack(ev, 1).float()


class Sim:
    def __init__(self, state):
        self.ln_w, self.ln_b = state["feature_norm.weight"], state["feature_norm.bias"]
        self.W = state["quantum_layer.weights"].double()
        self.cw, self.cb = state["classifier.weight"], state["classifier.bias"]

    def prob(self, Z, rot_mask=None, ent_mask=None):
        x = torch.tensor(Z, dtype=torch.float32)
        x = torch.nn.functional.layer_norm(x, (NQ,), self.ln_w, self.ln_b)
        ang = (torch.sigmoid(x) * math.pi).double()
        rm = torch.ones(NL, NQ, dtype=torch.float64) if rot_mask is None else torch.as_tensor(rot_mask, dtype=torch.float64)
        em = [1, 1] if ent_mask is None else ent_mask
        ev = circuit_expvals(ang, self.W, rm, em)
        return torch.softmax(ev @ self.cw.T + self.cb, 1)[:, 1].numpy()


def masks_layer(S):
    rm = np.ones((NL, NQ)); em = [1, 1]
    if 0 not in S: rm[0] = 0
    if 1 not in S: em[0] = 0
    if 2 not in S: rm[1] = 0
    if 3 not in S: em[1] = 0
    return rm, em


def masks_qubit(S):
    rm = np.ones((NL, NQ))
    for q in range(NQ):
        if q not in S: rm[:, q] = 0
    return rm, [1, 1]


def exact_shapley(n, value):
    v = {}
    for r in range(n + 1):
        for S in itertools.combinations(range(n), r):
            v[frozenset(S)] = value(set(S))
    phi = np.zeros(n)
    for i in range(n):
        for S, vs in v.items():
            if i in S: continue
            w = math.factorial(len(S)) * math.factorial(n - len(S) - 1) / math.factorial(n)
            phi[i] += w * (v[S | {i}] - vs)
    return phi, v


def kendall_w(R):
    """R: (m raters, n items) ranks."""
    m, n = R.shape
    s = R.sum(0); S = ((s - s.mean()) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    model_dir = ROOT / ("papers/paper_e/results/final_dryrun/models" if a.dry_run else "papers/paper_e/results/final/models")
    out = ROOT / ("papers/paper_e/results/attribution_dryrun" if a.dry_run else "papers/paper_e/results/attribution")
    cohorts = ["busbra"] if a.dry_run else ["busbra", "breast", "busi", "busuclm"]
    if not a.dry_run:
        import paper_e_lock; paper_e_lock.require_locked()
    out.mkdir(parents=True, exist_ok=True)
    from scipy.stats import rankdata, spearmanr
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    rows, L = [], ["# Paper E circuit attribution" + (" (DRY RUN, BUS-BRA in-sample)" if a.dry_run else ""), ""]
    checked = False
    for regime in ["whole", "roi"]:
        Xb, ids_b = FF.feats("busbra", regime)
        sc = StandardScaler().fit(Xb); pca = PCA(n_components=H.N_PCA, svd_solver="full").fit(sc.transform(Xb))
        data = {}
        for c in cohorts:
            X, ids = FF.feats(c, regime)
            lab = AE.cohort_labels("busbra_oof" if c == "busbra" else c).set_index("image_id").loc[ids]
            data[c] = (pca.transform(sc.transform(X)), lab.label.to_numpy().astype(int))
        for f in sorted(model_dir.glob(f"{regime}_H-VQC_s*.pt")):
            seed = int(f.stem.rsplit("_s", 1)[1])
            state = torch.load(f, map_location="cpu")
            sim = Sim(state)
            if not checked:     # exactness check against the PennyLane model
                ref = H.build_torch("H-VQC"); ref.load_state_dict(state); ref.eval()
                Z = data["busbra"][0][:64]
                with torch.no_grad():
                    pr = torch.softmax(ref(torch.tensor(Z, dtype=torch.float32)), 1)[:, 1].numpy()
                err = float(np.abs(pr - sim.prob(Z)).max())
                print(f"simulator vs PennyLane: max |dp| = {err:.2e}", flush=True)
                assert err < 1e-4, "torch re-simulation does not match the trained PennyLane model"
                L += [f"Simulator check vs PennyLane: max |Δp| = {err:.1e}", ""]
                checked = True
            for c, (Z, y) in data.items():
                for grouping, n, mk in [("layer", 4, masks_layer), ("qubit", 8, masks_qubit)]:
                    val = lambda S: AE.auc(y, sim.prob(Z, *mk(S)))
                    phi, v = exact_shapley(n, val)
                    full = v[frozenset(range(n))]
                    drops = np.array([full - val(set(range(n)) - {i}) for i in range(n)])
                    top = int(np.argmax(phi))
                    rows.append(dict(regime=regime, seed=seed, cohort=c, grouping=grouping, phi=phi.tolist(),
                                     auroc_full=full, auroc_empty=v[frozenset()], top=top,
                                     drop_top=float(drops[top]), drop_others_mean=float(np.delete(drops, top).mean())))
            print(f"{regime} seed {seed} done", flush=True)
    R = pd.DataFrame(rows)
    R.to_json(out / "attribution.json", orient="records", indent=1)
    for (regime, grouping), g in R.groupby(["regime", "grouping"]):
        L += [f"## {regime} — {grouping} groups", ""]
        ref_mean = None
        for c, gc in g.groupby("cohort", sort=False):
            P = np.stack(gc.phi.to_list())
            W_ = kendall_w(np.stack([rankdata(-p) for p in P]))
            mean = P.mean(0)
            line = (f"- {c}: seed-mean φ = [{', '.join(f'{x:+.4f}' for x in mean)}]; Kendall's W = {W_:.2f}; "
                    f"deletion fidelity: top group drop {gc.drop_top.mean():.4f} vs others {gc.drop_others_mean.mean():.4f}; "
                    f"AUROC full {gc.auroc_full.mean():.3f}, all neutralised {gc.auroc_empty.mean():.3f}")
            if c == "busbra":
                ref_mean = mean
            elif ref_mean is not None:
                line += f"; Spearman ρ with BUS-BRA = {spearmanr(ref_mean, mean).statistic:.2f}"
            L.append(line)
        L.append("")
    (out / "attribution.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
