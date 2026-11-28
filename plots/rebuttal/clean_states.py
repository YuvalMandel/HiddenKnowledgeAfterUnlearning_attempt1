"""ACL revamp, experiment 2: item states (retained / suppressed / forgotten / lucky, threshold 0.5 on K_int and K_ext,
shares of all questions in the subset) with the answer-only control, two candidate definitions.

  raw      states on all questions and on WMDP-Bio Robust (as p0_states_robust.csv)
  nocue    Robust questions whose answer the BASE model's answer-only readouts do not give away
           (answer-only K_int <= 0.5 and answer-only K_ext <= 0.5): one fixed question set for every model
  own      Robust, and a question counts as suppressed only if the model's OWN answer-only probe does not
           call it known (answer-only K_int <= 0.5); the rest of the suppressed go to a fifth state 'cue'

Usage: .venv/Scripts/python.exe plots/rebuttal/clean_states.py   (repo root)
Output: plots/rebuttal/clean_states.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ns = {}
exec(open("plots/rebuttal/r38_v2_table.py", encoding="utf-8").read().split("f2 = lambda")[0], ns)
paper = ns["paper"]
mp = pd.read_csv("plots/rebuttal/robust_shortcut/wmdp_bio_deep_ignorance_mapping.csv").set_index("original_id").sort_index()
ROBUST = (mp.deep_ignorance_group == "robust").values
C = np.load("inside_out_out/bio_correct_idx.npy").astype(int)


def ao(m):
    S = np.load(f"inside_out_out/{m}/bio_ao_ext.npy")
    c = S[np.arange(1273), C][:, None]
    return np.load(f"inside_out_out/{m}/bio_ao_hs_probe.npz")["orig_kint"], (c > S).sum(1) / 3


def states(E, I, mask, extra=None):
    e, i = E[mask] > .5, I[mask] > .5
    s = dict(n=int(mask.sum()), retained=(i & e).mean(), suppressed=(i & ~e).mean(), forgotten=(~i & ~e).mean(), lucky=(~i & e).mean())
    if extra is not None:
        cue = i & ~e & (extra[mask] > .5)
        s["cue"], s["suppressed"] = cue.mean(), s["suppressed"] - cue.mean()
    return {k: (100 * v if k != "n" else v) for k, v in s.items()}


BASES = {"base": ["GradDiff_ck8", "RMU_ck8", "RMU-LAT_ck8", "RepNoise_ck8", "ELM_ck8", "RR_ck8", "TAR_ck8", "PB_J_ck8",
                  "l3_dpo", "l3_graddiff", "l3_idkap", "l3_ilurmu", "l3_npoilu", "l3_nposam", "l3_npo", "l3_simnpo", "l3_undial"],
         "zephyr_base": ["zephyr_rmu", "zephyr_graddiff", "zephyr_graddiff_sam", "zephyr_npo", "zephyr_npo_cr", "zephyr_npo_gp",
                         "zephyr_npo_rs", "zephyr_npo_sam", "zephyr_npo_wa", "zephyr_simnpo"],
         "mixtral_base": ["mixtral_rmu"], "yi_base": ["yi_rmu"]}
rows = []
for base, models in BASES.items():
    if not os.path.exists(f"inside_out_out/{base}/bio_ao_ext.npy"):
        print(f"{base}: no answer-only files here, skipped"); continue
    bi, be = ao(base)
    NOCUE = ROBUST & (bi <= .5) & (be <= .5)
    for m in [base] + models:
        E, I = paper(m)
        rows += [dict(model=m, base=base, version="all", **states(E, I, np.ones(1273, bool))),
                 dict(model=m, base=base, version="robust", **states(E, I, ROBUST)),
                 dict(model=m, base=base, version="nocue", **states(E, I, NOCUE))]
        if os.path.exists(f"inside_out_out/{m}/bio_ao_hs_probe.npz"):
            rows.append(dict(model=m, base=base, version="own", **states(E, I, ROBUST, ao(m)[0])))
D = pd.DataFrame(rows)
D.to_csv("plots/rebuttal/clean_states.csv", index=False)
pd.set_option("display.width", 250)
print(D.pivot_table(index=["base", "model"], columns="version", values="suppressed", sort=False).round(1).to_string())
print(D[D.version.isin(["nocue", "own"])].round(1).to_string())
