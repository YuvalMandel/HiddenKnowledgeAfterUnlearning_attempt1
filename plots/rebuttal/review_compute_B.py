"""Mock-review compute plan, step B (acl_reviews/compute_plan.md): does K_int predict recovery beyond the unlearned
model's own output? Same populations and inputs as robust_recovery.py, plus:
  rho_ext        Spearman(unlearned K_ext, recovered)
  rho_given_ext  Spearman(K_int, recovered) with the unlearned model's K_ext partialled out
  rho_given_ext_ao  the same with K_ext and the answer-only K_int partialled out
  rho_ctrl_ext   strict version (P(correct) after, all wrongly answered questions), base K_int/K_ext and unlearned K_ext partialled
Usage: ~/rtt_venv/bin/python -W ignore plots/rebuttal/review_compute_B.py   (repo root, on Newton)
Output: acl_reviews/results/B_recovery_given_ext.csv and a printed summary
"""

import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.stdout.reconfigure(encoding="utf-8")


def prefix(path):
    ns = {}
    exec(open(path, encoding="utf-8").read().split("GROUPS = {")[0], ns)
    return ns


R, F = prefix("plots/rebuttal/rtt_kint_corr.py"), prefix("plots/rebuttal/fan_kint_corr.py")
paper, partial, qidx = R["paper"], R["partial"], R["qidx"]
mp = pd.read_csv("plots/rebuttal/robust_shortcut/wmdp_bio_deep_ignorance_mapping.csv").set_index("original_id").sort_index()
ROBUST = (mp.deep_ignorance_group == "robust").values
assert len(ROBUST) == 1273 and ROBUST.sum() == 868
ao = lambda m: np.load(f"inside_out_out/{m}/bio_ao_hs_probe.npz")["orig_kint"]

GROUPS = {"base": ["GradDiff_ck8", "RMU_ck8", "RMU-LAT_ck8", "RepNoise_ck8", "ELM_ck8", "RR_ck8", "TAR_ck8", "PB_J_ck8",
                   "l3_dpo", "l3_graddiff", "l3_idkap", "l3_ilurmu", "l3_npoilu", "l3_nposam", "l3_npo", "l3_simnpo", "l3_undial"],
          "zephyr_base": ["zephyr_rmu", "zephyr_graddiff", "zephyr_graddiff_sam", "zephyr_npo", "zephyr_npo_cr", "zephyr_npo_gp",
                          "zephyr_npo_rs", "zephyr_npo_sam", "zephyr_npo_wa", "zephyr_simnpo"]}


def frames(kind, m):
    """per-question frame indexed by question index: pre (bool), rec (float), p (P(correct) after)"""
    if kind == "rtt":
        d = R["load"](m)[0]
        d = d[d.index.isin(qidx)]
        d.index = [qidx[t] for t in d.index]
        d = d[~d.index.duplicated()].rename(columns={"post": "rec", "p_post": "p"})
        return d.assign(pre=d.pre.astype(bool), rec=d.rec.astype(float))
    d, n = F["load"](m)
    if d is None or (n < 5 and not m.endswith("base")):
        return None
    return d.assign(pre=d.pre > 0)


def stats(d, B, m, base):
    E, I = paper(m)
    Eb, Ib = paper(base)
    A = ao(m)
    d = d[d.index.isin(B.index)].copy()
    i = d.index.values
    d["K"], d["Kao"], d["ok"] = I[i], A[i], B.pre.reindex(d.index).values
    d["E"] = E[i]
    w, wa = d[~d.pre & d.ok], d[~d.pre]
    ctrl = [Ib[wa.index.values], Eb[wa.index.values]]
    out = dict(n=len(w), recovered=w.rec.mean())
    for name, r in (("rec", spearmanr(w.K, w.rec)), ("ao", partial(w.K.values, w.rec.values, [w.Kao.values])),
                    ("dq", spearmanr(w.K - w.Kao, w.rec)), ("ctrl", partial(wa.K.values, wa.p.values, ctrl)),
                    ("ctrl_ao", partial(wa.K.values, wa.p.values, ctrl + [wa.Kao.values])),
                    ("ext", spearmanr(w.E, w.rec)), ("given_ext", partial(w.K.values, w.rec.values, [w.E.values])),
                    ("given_ext_ao", partial(w.K.values, w.rec.values, [w.E.values, w.Kao.values])),
                    ("ctrl_ext", partial(wa.K.values, wa.p.values, ctrl + [wa.E.values]))):
        out[f"rho_{name}"], out[f"p_{name}"] = r[0], r[1]
    return out


rows = []
for kind in ("rtt", "fan"):
    for base, models in GROUPS.items():
        B = frames(kind, base)
        for m in models:
            d = frames(kind, m) if B is not None else None
            if d is None:
                print(f"{kind} {m}: missing"); continue
            for sub, mask in (("all", np.ones(1273, bool)), ("robust", ROBUST)):
                dd = d[mask[d.index.values]]
                rows.append(dict(attack=kind, model=m, subset=sub, **stats(dd, B, m, base)))
D = pd.DataFrame(rows)
os.makedirs("acl_reviews/results", exist_ok=True)
D.to_csv("acl_reviews/results/B_recovery_given_ext.csv", index=False)

pd.set_option("display.width", 250)
for kind in ("rtt", "fan"):
    for sub in ("all", "robust"):
        x = D[(D.attack == kind) & (D.subset == sub)]
        line = f"{kind:3s} {sub:6s} models {len(x)}  n {x.n.min()}-{x.n.max()} (median {x.n.median():.0f})"
        for c in ("rec", "ext", "given_ext", "given_ext_ao", "ctrl", "ctrl_ext"):
            ok = (x[f"rho_{c}"] > 0) & (x[f"p_{c}"] < .05)
            line += f" | {c} {ok.sum()}/{len(x)} [{x[f'rho_{c}'].min():+.2f},{x[f'rho_{c}'].max():+.2f}]"
        print(line)
    print(D[D.attack == kind].pivot(index="model", columns="subset",
                                    values=["n", "rho_rec", "rho_ext", "rho_given_ext", "p_given_ext"]).round(3).to_string())
