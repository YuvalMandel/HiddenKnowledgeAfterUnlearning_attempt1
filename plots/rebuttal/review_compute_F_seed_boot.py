"""API review step E: share difference on WMDP-Bio Robust with question and fold-seed uncertainty together.
Two-level bootstrap (B=2000): draw 5 of the 5 seeds with replacement, average K over them, then resample questions,
with the same seeds and questions for the method and its base model. Output K has no seed. Reuses review_compute_C_seeds.py.
ponytail: 5 seeds only, so the seed level is coarse. More seeds would sharpen it.
Usage: .venv/Scripts/python.exe plots/rebuttal/review_compute_F_seed_boot.py -> acl_reviews/results/F_seed_boot.csv
"""
import numpy as np, pandas as pd
ns = {}
exec(open("plots/rebuttal/review_compute_C_seeds.py", encoding="utf-8").read().split("rows = []")[0], ns)
load, ROB, SEEDS = ns["load"], ns["ROB"], ns["SEEDS"]
Bd, Bo = load("base")
stack = lambda d: np.stack([d[s][ROB] for s in SEEDS])      # seeds x questions
def stat(S, o, B, bo): return 100 * (S.mean() / B.mean() - o.mean() / bo.mean())
rows = []
for m in ns["LLMGAT"]:
    d, o = load(m)
    S, B, o, bo = stack(d), stack(Bd), o[ROB], Bo[ROB]
    rng, n, res = np.random.default_rng(0), S.shape[1], {"two_level": [], "single_seed": []}
    for _ in range(2000):
        q = rng.integers(0, n, n)
        s = rng.integers(0, 5, 5)
        res["two_level"].append(stat(S[s][:, q], o[q], B[s][:, q], bo[q]))
        res["single_seed"].append(stat(S[s[:1]][:, q], o[q], B[s[:1]][:, q], bo[q]))
    pt = stat(S, o, B, bo)
    assert abs(pt - stat(d["seed_mean"][ROB][None], o, Bd["seed_mean"][ROB][None], bo)) < 1e-6
    r = dict(model=m, share_int=100 * S.mean() / B.mean(), share_ext=100 * o.mean() / bo.mean(), diff=pt)
    for k, v in res.items():
        r[k + "_lo"], r[k + "_hi"] = np.percentile(v, [2.5, 97.5])
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv("acl_reviews/results/F_seed_boot.csv", index=False)
print(T.round(1).to_string())
