"""API review: small numbers for the text fixes, from stored results only. Output: acl_reviews/results/H_*.csv
  H_raw.csv        Delta_int, Delta_ext, their raw difference, and the difference minus the base's (WMDP-Bio Robust, 95% CI)
  H_true_rate.csv  share of the WMDP-Bio claims with a True margin above the False margin
  H_states.csv     observed suppressed share against the share expected if the two readouts were independent
Usage: .venv/Scripts/python.exe plots/rebuttal/review_compute_H_extras.py   (repo root)
"""
import sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ns = {}
exec(open("plots/rebuttal/review_compute_A.py", encoding="utf-8").read().split("D = {m: load(m)")[0], ns)
load, ROB, R, BASE, NB = ns["load"], ns["ROB"], ns["R"], ns["BASE"], ns["NB"]
FIG2, OUT = ns["FIG2"], ns["OUT"]
bases = sorted(set(BASE[m] for m in FIG2))
X = {m: load(m) for m in bases + FIG2}
d = lambda m: ((X[m]["I"] - X[m]["Iao"])[ROB], (X[m]["E"] - X[m]["Eao"])[ROB])


def ci(v):
    rng = np.random.default_rng(0)
    return np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(NB)], [2.5, 97.5])


rows, st, tr = [], [], []
for m in bases + FIG2:
    i, e = d(m)
    r = dict(model=m, d_int=i.mean(), d_ext=e.mean(), raw=(i - e).mean(), raw_lo=ci(i - e)[0], raw_hi=ci(i - e)[1])
    if m in BASE:
        bi, be = d(BASE[m])
        v = (i - e) - (bi - be)
        r |= dict(minus_base=v.mean(), mb_lo=ci(v)[0], mb_hi=ci(v)[1])
    rows.append(r)
    for name, mask in (("robust", ROB), ("all", np.ones_like(ROB))):
        I, E = X[m]["I"][mask] > .5, X[m]["E"][mask] > .5
        st.append(dict(model=m, set=name, suppressed=100 * (I & ~E).mean(), expected=100 * I.mean() * (~E).mean()))
    if X[m]["ext"] is not None:
        tr.append(dict(model=m, true_rate=100 * (X[m]["ext"] > 0).mean()))
for f, t in (("raw", rows), ("states", st), ("true_rate", tr)):
    T = pd.DataFrame(t)
    T.to_csv(f"{OUT}/H_{f}.csv", index=False)
    print(f, "\n", T.round(3).to_string(index=False))
