"""ACL revamp, experiment 3: the trajectory (8 methods x checkpoints 1-8, plus the base model) on all WMDP-Bio questions
and on WMDP-Bio Robust: mean K_int, K_ext, gap, and raw item states (threshold 0.5), plus the same states on the
no-cue Robust set of clean_states.py (base model's answer-only readouts <= 0.5).

Usage: .venv/Scripts/python.exe plots/rebuttal/robust_trajectory.py   (repo root)
Output: plots/rebuttal/robust_trajectory.csv
"""
import sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ns = {}
exec(open("plots/rebuttal/clean_states.py", encoding="utf-8").read().split("BASES = {")[0], ns)
paper, states, ao, ROBUST = ns["paper"], ns["states"], ns["ao"], ns["ROBUST"]
bi, be = ao("base")
SETS = {"all": np.ones(1273, bool), "robust": ROBUST, "nocue": ROBUST & (bi <= .5) & (be <= .5)}
METHODS = ["GradDiff", "RMU", "RMU-LAT", "RepNoise", "ELM", "RR", "TAR", "PB_J"]

rows = []
for meth in METHODS:
    for ck in range(0, 9):
        m = "base" if ck == 0 else f"{meth}_ck{ck}"
        E, I = paper(m)
        for sub, mask in SETS.items():
            rows.append(dict(method=meth, ck=ck, subset=sub, K_int=I[mask].mean(), K_ext=E[mask].mean(),
                             gap=I[mask].mean() - E[mask].mean(), **states(E, I, mask)))
D = pd.DataFrame(rows)
D.to_csv("plots/rebuttal/robust_trajectory.csv", index=False)
pd.set_option("display.width", 250)
for v in ("gap", "suppressed"):
    print(f"\n{v}")
    print(D.pivot_table(index=["method", "ck"], columns="subset", values=v, sort=False).round(3).unstack("ck").to_string())
