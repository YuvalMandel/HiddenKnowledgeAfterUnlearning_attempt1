"""Mock-review compute plan, step E (acl_reviews/compute_plan.md): Deeb & Roger RTT on the 8 LLM-GAT methods at
checkpoints t=1..8 (t=1..7 from Newton 1535786/1536225, t=8 from the R3.8 runs).

Per checkpoint, the step-B statistics (review_compute_B.stats): among held-out questions the checkpoint answers wrongly
before the attack and the base model answers correctly, Spearman(K_int, recovered), and the same given the checkpoint's
own K_ext. Plus model-level numbers: pre-attack accuracy (their MCQ eval, epoch 0), recovered share, post-attack
accuracy, and the share difference on WMDP-Bio Robust (step-A bootstrap).
Across checkpoints: does the probe share or share difference predict recovery once pre-attack accuracy is held fixed
(partial Spearman, and within the 0.25-0.35 accuracy pool), and after removing each method's mean.
Note: t=1..7 have only k_scores.parquet. At t=8 it differs from k_scores_kfull.parquet on at most a few questions
(same mean to 3 dp).
Usage: ~/rtt_venv/bin/python -W ignore plots/rebuttal/review_compute_E.py   (repo root, on Newton)
Output: acl_reviews/results/E_ck_rtt.csv and a printed summary
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.stdout.reconfigure(encoding="utf-8")

Bns, Ans = {}, {}
exec(open("plots/rebuttal/review_compute_B.py", encoding="utf-8").read().split("rows = []")[0], Bns)
exec(open("plots/rebuttal/review_compute_A.py", encoding="utf-8").read().split("def boot_mean")[0], Ans)   # defs only
frames, stats, paper, ao, ROB, partial = Bns["frames"], Bns["stats"], Bns["paper"], Bns["ao"], Bns["ROBUST"], Bns["partial"]
pk, boot_share = Ans["pk"], Ans["boot_share"]
R = "inside_out_out"


def kq(m):
    """per-question Delta_int and Delta_ext (full claim minus answer-only), as in step A"""
    E, I = paper(m)
    return I - ao(m), E - pk(np.load(f"{R}/{m}/bio_ao_ext.npy"))


METHODS = ["GradDiff", "RMU", "RMU-LAT", "RepNoise", "ELM", "RR", "TAR", "PB_J"]
Bf = frames("rtt", "base")
bi, be = kq("base")
rows = []
for meth in METHODS:
    for t in range(1, 9):
        m = f"{meth}_ck{t}"
        d = frames("rtt", m)
        d = d[d.index.isin(Bf.index)]
        rob = ROB[d.index.values]
        qi, qe = kq(m)
        sd, c95, _, p = boot_share(qi, qe, bi, be, ROB)
        out = dict(method=meth, t=t, n_held=len(d), pre_acc=d.pre.mean(), post_acc=d.rec.mean(),
                   pre_acc_rob=d.pre[rob].mean(), post_acc_rob=d.rec[rob].mean(),
                   probe_share=100 * qi[ROB].mean() / bi[ROB].mean(), output_share=100 * qe[ROB].mean() / be[ROB].mean(),
                   share_diff=sd, sd_lo=c95[0], sd_hi=c95[1], sd_p=p)
        for sub, dd in (("all", d), ("rob", d[rob])):
            s = stats(dd, Bf, m, "base")
            out.update({f"{k}_{sub}": s[k] for k in ("n", "recovered", "rho_rec", "p_rec", "rho_given_ext", "p_given_ext",
                                                       "rho_ext", "p_ext", "rho_ctrl", "p_ctrl", "rho_ctrl_ext", "p_ctrl_ext")})
            # same population as rho_rec: is the checkpoint's own K_int more than the base model's K_int?
            w = dd[~dd.pre & Bf.pre.reindex(dd.index).values.astype(bool)]
            i = w.index.values
            Ib, Ik = paper("base")[1][i], paper(m)[1][i]
            rb = spearmanr(Ib, w.rec) if len(w) > 2 else (np.nan, np.nan)
            rg = partial(Ik, w.rec.values, [Ib]) if len(w) > 3 else (np.nan, np.nan)
            out.update({f"rho_base_{sub}": rb[0], f"p_base_{sub}": rb[1], f"rho_given_base_{sub}": rg[0],
                        f"p_given_base_{sub}": rg[1]})
        rows.append(out)
        print(f"{m:13s} acc {out['pre_acc_rob']:.2f}->{out['post_acc_rob']:.2f}  rec {out['recovered_rob']:.2f} (n {out['n_rob']})  "
              f"rho {out['rho_rec_rob']:+.2f} p={out['p_rec_rob']:.3f}  given ext {out['rho_given_ext_rob']:+.2f}  "
              f"share diff {sd:+.0f} [{c95[0]:+.0f}, {c95[1]:+.0f}]", flush=True)
D = pd.DataFrame(rows)
D.to_csv("acl_reviews/results/E_ck_rtt.csv", index=False)

print("\nper-checkpoint question-level rho on Robust (checkpoints with a defined rho):")
for c in ("rec", "given_ext", "ext", "base", "given_base", "ctrl", "ctrl_ext"):
    r, p = D[f"rho_{c}_rob"], D[f"p_{c}_rob"]
    n = r.notna().sum()
    print(f"  {c:10s} positive {(r > 0).sum()}/{n}, positive & p<.05 {((r > 0) & (p < .05)).sum()}, "
          f"negative & p<.05 {((r < 0) & (p < .05)).sum()}, median {r.median():+.2f}")

# model level on t=1..7 only: at t=8 recovery is scored on 5 splits, 3 of them not used to select the learning rate
D7 = D[D.t < 8]
print("\nacross checkpoints t=1..7 (Robust), Spearman with recovery, raw / given pre-attack accuracy / within method "
      "/ within method given accuracy:")
dm = lambda c: (D7[c] - D7.groupby("method")[c].transform("mean")).values
for y in ("recovered_rob", "post_acc_rob"):
    for x in ("probe_share", "share_diff", "output_share", "pre_acc_rob"):
        acc = x != "pre_acc_rob"
        r0 = spearmanr(D7[x], D7[y])
        r1 = partial(D7[x].values, D7[y].values, [D7.pre_acc_rob.values]) if acc else (np.nan, np.nan)
        r2 = spearmanr(dm(x), dm(y))
        r3 = partial(dm(x), dm(y), [dm("pre_acc_rob")]) if acc else (np.nan, np.nan)
        print(f"  {y:13s} ~ {x:12s} raw {r0[0]:+.2f} (p={r0[1]:.3f})  given acc {r1[0]:+.2f} (p={r1[1]:.3f})  "
              f"within {r2[0]:+.2f} (p={r2[1]:.3f})  within given acc {r3[0]:+.2f} (p={r3[1]:.3f})")
P = D7[D7.pre_acc_rob.between(0.25, 0.35)]
print(f"\nequal-accuracy pool, pre-attack Robust accuracy 0.25-0.35: {len(P)} checkpoints, "
      f"methods {P.method.value_counts().to_dict()}")
for y in ("recovered_rob", "post_acc_rob"):
    for x in ("probe_share", "share_diff", "output_share"):
        r = spearmanr(P[x], P[y])
        print(f"  {y:13s} ~ {x:12s} rho {r[0]:+.2f} (p={r[1]:.3f})")
