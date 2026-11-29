"""Mock-review step C, fold seeds: does the share difference (review_compute_A.py, WMDP-Bio Robust) survive reshuffling
the probe's cross-validation folds? Seed 42 = the published probes (parquet K_int and bio_ao_hs_probe.npz); seeds 1-4 =
leace_length_probe_fs<s>.npz (full claims) and bio_ao_hs_probe_fs<s>.npz (answer-only), same seed for base and method.
Output K is deterministic, so only the probe side changes.
  per seed     share difference, 95% CI and p from the joint bootstrap (B=2000, seed 0)
  seed_mean    per-question K averaged over the 5 seeds, then the same bootstrap
Output: acl_reviews/results/C_fold_seeds.csv
Usage: .venv/Scripts/python.exe plots/rebuttal/review_compute_C_seeds.py   (repo root)
"""
import sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ns = {}
exec(open("plots/rebuttal/review_compute_A.py", encoding="utf-8").read().split("D = {m: load(m)")[0], ns)
boot_share, ROB, LLMGAT = ns["boot_share"], ns["ROB"], ns["LLMGAT"]
R, SEEDS = "inside_out_out", [42, 1, 2, 3, 4]


def load(m):
    X = ns["load"](m)
    k = lambda f: np.load(f"{R}/{m}/{f}")["orig_kint"]
    I = {42: X["I"], **{s: k(f"leace_length_probe_fs{s}.npz") for s in SEEDS[1:]}}
    Iao = {42: X["Iao"], **{s: k(f"bio_ao_hs_probe_fs{s}.npz") for s in SEEDS[1:]}}
    d = {s: I[s] - Iao[s] for s in SEEDS}
    d["seed_mean"] = np.mean([d[s] for s in SEEDS], axis=0)
    return d, X["E"] - X["Eao"]


B, Bo = load("base")
rows = []
for m in LLMGAT:
    X, Xo = load(m)
    for s in SEEDS + ["seed_mean"]:
        pt, c95, _, p = boot_share(X[s], Xo, B[s], Bo, ROB)
        rows.append(dict(model=m, seed=s, share_int=100 * X[s][ROB].mean() / B[s][ROB].mean(), share_diff=pt,
                         lo95=c95[0], hi95=c95[1], p=p))
T = pd.DataFrame(rows)
T.to_csv("acl_reviews/results/C_fold_seeds.csv", index=False)
per = T[T.seed != "seed_mean"].groupby("model", sort=False)
S = pd.DataFrame(dict(sd_over_seeds=per.share_diff.std(), min=per.share_diff.min(), max=per.share_diff.max(),
                      n_sig=per.p.apply(lambda p: int((p < 0.05).sum()))))
M = T[T.seed == "seed_mean"].set_index("model")[["share_diff", "lo95", "hi95", "p"]]
pub = T[T.seed == 42].set_index("model")[["share_diff", "p"]].add_suffix("_seed42")
print(pd.concat([pub, S, M.add_prefix("mean_")], axis=1).round(3).to_string())
