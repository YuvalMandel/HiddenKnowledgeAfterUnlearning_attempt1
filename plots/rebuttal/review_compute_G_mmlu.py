"""API review step D: share difference on 2,000 non-bio MMLU questions against WMDP-Bio Robust, written before any
unlearned model's MMLU probe existed. Rule (acl_reviews/api_reviews/fix_drafts_and_plan.md): bio minus MMLU with its 95%
interval above zero = gap specific to bio. Each question set is resampled separately, method and base together (B=2000).
Models whose probes are not done yet are skipped.
Usage: .venv/Scripts/python.exe plots/rebuttal/review_compute_G_mmlu.py   (repo root)
Output: acl_reviews/results/G_mmlu.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ns = {}
exec(open("plots/rebuttal/review_compute_A.py", encoding="utf-8").read().split("D = {m: load(m)")[0], ns)
R, ROB, NB = ns["R"], ns["ROB"], ns["NB"]
A = np.load(f"{R}/length_feats_mmlu_far.npz")["A"]


def pk(E):
    return (E[np.arange(len(A)), A][:, None] > E).sum(1) / 3


def bio(m):
    X = ns["load"](m)
    return (X["I"] - X["Iao"])[ROB], (X["E"] - X["Eao"])[ROB]


def mmlu(m):
    d = f"{R}/{m}/mmlu_far_"
    return (np.load(d + "leace_length_probe.npz")["orig_kint"] - np.load(d + "ao_hs_probe.npz")["orig_kint"],
            pk(np.load(d + "ext_lens.npy")) - pk(np.load(d + "ao_ext_lens.npy")))


def share(q, b, seed):
    """(point, B draws) of 100 * (probe share - output share)"""
    f = lambda i: 100 * (q[0][i].mean() / b[0][i].mean() - q[1][i].mean() / b[1][i].mean())
    rng, n = np.random.default_rng(seed), len(q[0])
    return f(np.arange(n)), np.array([f(rng.integers(0, n, n)) for _ in range(NB)])


assert np.allclose(share(bio("base"), bio("base"), 0)[1], 0)      # the base against itself has no gap
done = lambda m: all(os.path.exists(f"{R}/{m}/mmlu_far_{f}") for f in
                     ("leace_length_probe.npz", "ao_hs_probe.npz", "ext_lens.npy", "ao_ext_lens.npy"))
rows = []
for m in ns["LLMGAT"] + ns["ZO"] + ["zephyr_rmu"]:
    b = ns["BASE"][m]
    if not (done(m) and done(b)):
        print("not ready:", m)
        continue
    qb, bb, qm, bm = bio(m), bio(b), mmlu(m), mmlu(b)
    (pb, Bb), (pm, Bm) = share(qb, bb, 0), share(qm, bm, 1)
    c = lambda v: np.percentile(v, [2.5, 97.5])
    sh = lambda q, b, k: 100 * q[k].mean() / b[k].mean()
    rows.append(dict(model=m, bio_diff=pb, bio_lo=c(Bb)[0], bio_hi=c(Bb)[1],
                     mmlu_int=sh(qm, bm, 0), mmlu_ext=sh(qm, bm, 1), mmlu_diff=pm, mmlu_lo=c(Bm)[0], mmlu_hi=c(Bm)[1],
                     bio_minus_mmlu=pb - pm, bm_lo=c(Bb - Bm)[0], bm_hi=c(Bb - Bm)[1],
                     base_mmlu_int=bm[0].mean(), base_mmlu_ext=bm[1].mean(), specific=c(Bb - Bm)[0] > 0))
if rows:
    T = pd.DataFrame(rows)
    T.to_csv("acl_reviews/results/G_mmlu.csv", index=False)
    print(T.round(2).to_string(index=False))
for b in ("base", "zephyr_base"):
    if done(b):
        print(b, "MMLU raw Delta_int %.3f Delta_ext %.3f" % tuple(x.mean() for x in mmlu(b)))
