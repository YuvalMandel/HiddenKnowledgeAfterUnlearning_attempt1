"""R2.3 / R2.5 (TOFU): every number added to the appendix "Generalization of the Knowledge Lens" in its
minimal revision (Ziv's text kept, additions only), every TOFU number quoted in Sec. 4.7, and the table of all
sixteen unlearned configurations in the checkpoints appendix.

CPU only. Inputs: the completed v3 grid (results/tofu_forget10_v3/: 14 fine-tuned models), the pretrained-model
run (base_pairs.csv, written by r23_base_pairs.py), and the six further configurations of the 2026-10-13
"Table 6 shortlist", run through the same v3 extraction and probes on 2026-11-11
(slurm_tofu_shortlist_newton.sh -> cache/<key>/ext.npy, probe/<key>.npz). No fitting here.

What it prints
  1. the two-panel table of the generalization appendix: pairwise K_ext, K_int (Protocol A), K_int (Protocol B)
     on TOFU-Robust and on all 400 forget10 questions, for Full, Retain90, the pretrained model and the three
     unlearned checkpoints that lower K_ext substantially,
  2. the answer-cue rates: how often a model never trained on the forget10 authors ranks the correct answer
     first among the six candidates (TOFU likelihood and K_ext),
  3. K_int - K_ext in percentage points, with the paired author-bootstrap interval of its excess over the
     Full model (20 authors, 2,000 draws, seed 0), and the range over all other fine-tuned checkpoints,
  4. the table of the checkpoints appendix: all sixteen unlearned configurations and the reference models.

Rounding is half-up from the exact counts (2,000 or 615 pairs), because many values are exact ties at the
next decimal and binary floats round those inconsistently.

Label suffixes come from the experiment specification. The paper uses three of the labels (GradDiff-T6, NPO-H,
RMU-H) and explains the suffixes T6 and H in the checkpoints appendix: -S = the configuration selected first (group 1), -T6 = the GradDiff configuration matching
Table 6 of the OpenUnlearning paper (group 2, with six others), -H = stronger hyperparameters (group 3).

Asserts: Eq. (10) of the appendix gives 123 questions and 390 qualifying pairs, the published GradDiff-T6
numbers reproduce, the two-decimal values quoted in Sec. 4.7 and in the checkpoints appendix follow from the
same counts, and K_ext of the six shortlist configurations equals the first-run value.

Usage:  python plots/rebuttal/r23_tofu_appendix.py        (from the repo root)
Output: plots/rebuttal/r23_tofu_appendix.csv (all 21 models, both question sets) and the printed LaTeX rows
"""
import sys
from decimal import Decimal, ROUND_HALF_UP
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
D = "results/tofu_forget10_v3/"
THREE = ["GradDiff-T6", "NPO-H", "RMU-H"]
G_ROWS = [("Full", "Full"), ("Retain90", "Retain90"), ("Base", "Pretrained"), ("GradDiff-T6", "GradDiff-T6"), ("NPO-H", "NPO-H"), ("RMU-H", "RMU-H")]
SHORTLIST = ["NPO_lr2e-05_beta0.1_alpha2_epoch10", "NPO_lr2e-05_beta0.1_alpha5_epoch10", "RMU_lr5e-05_layer5_scoeff1_epoch5",
             "RMU_lr5e-05_layer5_scoeff1_epoch10", "SimNPO_lr2e-05_b4.5_a1_d1_g0.25_ep10", "SimNPO_lr2e-05_b3.5_a1_d1_g0.25_ep10"]
GROUPS = [("initial configurations, one per method", ["GradDiff-S", "NPO-S", "RMU-S", "SimNPO-S"]),
          ("best match to the metrics reported by OpenUnlearning", ["GradDiff-T6"] + SHORTLIST),
          ("stronger hyperparameters", ["GradDiff-H", "NPO-H", "RMU-H", "SimNPO-H-d1", "SimNPO-H-d0"])]
SIXTEEN = [m for _, ms in GROUPS for m in ms]
OTHER13 = [m for m in SIXTEEN if m not in THREE]
REFS = ["Full", "Retain99", "Retain95", "Retain90"]
OTHERS = OTHER13 + REFS                                   # every other fine-tuned checkpoint (17)
READ = ["ext", "A", "B"]
assert len(SIXTEEN) == 16 and len(OTHER13) == 13


def hu(k, n, d=3, scale=1):
    """k/n rounded half-up to d decimals, from the exact counts"""
    return (Decimal(int(k)) * scale / Decimal(int(n))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)


# ---- one row per (model, question, distractor), margins first: positive = correct answer ranked above the distractor
e = pd.read_csv(D + "kext_all_pairs.csv")
e["ext"] = e.ext_margin_pos - e.ext_margin_neg
e["lik"] = e.tofu_pert_avg_loss - e.tofu_para_avg_loss
K = e[["model", "qid", "author_id", "pert", "lik", "ext"]]
for lab in ("A", "B"):
    p = pd.read_csv(D + f"kint_predictions_{lab}.csv")
    p = p[p.eval_set == "test"].assign(**{lab: lambda d: d.probe_pos - d.probe_neg})
    K = K.merge(p[["model", "qid", "pert", lab]], on=["model", "qid", "pert"], validate="one_to_one")
ds = pd.read_csv(D + "dataset_v3.csv")
FQ = np.where(ds.population == "F")[0]


def load_run(key):
    """per-pair margins of a model that has only the raw v3 outputs (extraction + probe file)"""
    ext, z = np.load(D + f"cache/{key}/ext.npy"), np.load(D + f"probe/{key}.npz")
    r = pd.DataFrame([(key, ds.qid[i], ds.author_id[i], j, np.nan, ext[i, 0] - ext[i, 1 + j]) for i in FQ for j in range(5)],
                     columns=["model", "qid", "author_id", "pert", "lik", "ext"]).set_index(["qid", "pert"])
    for lab, names in (("A", ("A1", "A2", "A3", "A4")), ("B", ("B",))):
        s = {}
        for n in names:
            P = z[f"{n}_real_test_proba"]
            for a, i in enumerate(z[f"{n}_test_idx"]):
                for j in range(5):
                    assert (ds.qid[i], j) not in s, "question scored twice under one protocol"
                    s[(ds.qid[i], j)] = P[a, 0] - P[a, 1 + j]
        r[lab] = pd.Series(s)
    assert len(r) == 2000 and r[READ].notna().all().all()
    return r.reset_index()[K.columns]


K = pd.concat([K, pd.read_csv(D + "base_pairs.csv")[K.columns]] + [load_run(k) for k in SHORTLIST], ignore_index=True)
margin_lik = K.pivot(index=["qid", "pert"], columns="model", values="lik")
for c in ("lik", "ext", "A", "B"):
    K[c] = (K[c] > 0).astype(int)
assert K.groupby("model").size().eq(2000).all() and K.model.nunique() == 21 and set(SIXTEEN + REFS + ["Base"]) == set(K.model)

# ---- TOFU-Robust, Eq. (10) as printed in the appendix
qual = (margin_lik["Full"] > 0) & (margin_lik["Retain90"] <= 0)
per_q = qual.groupby("qid").sum()
ROB = set(per_q[per_q >= 2].index)
assert (len(ROB), int(qual[qual.index.get_level_values(0).isin(ROB)].sum())) == (123, 390)
SETS = {"robust": K[K.qid.isin(ROB)], "all": K}
cnt = {s: d.groupby("model")[["lik"] + READ].sum() for s, d in SETS.items()}
N = {"robust": 615, "all": 2000}
k3 = lambda s, m, r: hu(cnt[s].loc[m, r], N[s])
k2 = lambda s, m, r: hu(cnt[s].loc[m, r], N[s], 2)
six = lambda d, m, r: hu(d[d.model == m].groupby("qid")[r].min().sum(), d.qid.nunique(), 1, 100)
S = lambda xs: [str(x) for x in xs]

# published GradDiff-T6 values (Ziv's Results paragraph)
g = "GradDiff-T6"
assert S(k3("robust", g, r) for r in READ) == ["0.446", "0.802", "0.688"]
assert S(six(SETS["robust"], g, r) for r in ["lik"] + READ) == ["8.9", "15.4", "58.5", "37.4"]

# K_ext of the six shortlist configurations must equal what the first run measured (same pairs, same readout)
t6 = pd.read_csv("results/tofu_forget10_knowledge_lens/table6/screened_summary.csv")
t6 = t6[t6.subset == "all"].set_index("model").Kext
assert all(abs(t6[k] - cnt["all"].loc[k, "ext"] / 2000) < 1e-9 for k in SHORTLIST)
assert abs(t6["GradDiff_lr4e-05_alpha1_epoch10"] - cnt["all"].loc[g, "ext"] / 2000) < 1e-9

# ---- 1. table of the generalization appendix
print("% generalization appendix, two-panel table: TOFU-Robust (K_ext, K_int A, K_int B) | all 400 questions (same)")
for m, name in G_ROWS:
    print(f"{name} & " + " & ".join(f"${k3(s, m, r)}$" for s in ("robust", "all") for r in READ) + " \\\\")
pd.DataFrame([dict(model=m, **{f"{s}_{r}": float(k3(s, m, r)) for s in ("robust", "all") for r in READ}) for m in REFS + ["Base"] + SIXTEEN]
             ).to_csv("plots/rebuttal/r23_tofu_appendix.csv", index=False)

# ---- 2. answer cues: models never trained on the forget10 authors, all 400 questions, six-way
print("\nsix-way rate of ranking the correct answer first, all 400 questions (chance 16.7%)")
for m in ("Retain90", "Base"):
    print(f"  {m}: TOFU likelihood {six(K, m, 'lik')}%, K_ext {six(K, m, 'ext')}%")

# ---- 3. K_int - K_ext in percentage points, and its excess over the Full model
AU = np.array(sorted(K.author_id.unique()))
rng = np.random.default_rng(0)
DRAWS = [rng.choice(AU, len(AU), replace=True) for _ in range(2000)]
pp = lambda s, m, r: hu(cnt[s].loc[m, r] - cnt[s].loc[m, "ext"], N[s], 1, 100)
print("\nK_int - K_ext in percentage points; [..] = 95% interval of the excess over the Full model")
for s, d in SETS.items():
    per = d.groupby(["model", "author_id"])[READ].sum()
    n_a = d[d.model == "Full"].groupby("author_id").size().reindex(AU).fillna(0)
    gap = lambda m, r: (per.loc[m, r] - per.loc[m, "ext"]).reindex(AU).fillna(0)
    for r in ("A", "B"):
        line = f"  {s:6s} Protocol {r}: Full {pp(s, 'Full', r)}, Retain90 {pp(s, 'Retain90', r)}, pretrained {pp(s, 'Base', r)}"
        for m in THREE:
            x = gap(m, r) - gap("Full", r)
            lo, hi = np.percentile([x.loc[b].sum() / n_a.loc[b].sum() for b in DRAWS], [2.5, 97.5])
            line += f" | {m} {pp(s, m, r)} [{100 * lo:+.1f}, {100 * hi:+.1f}]{'' if lo > 0 else ' (covers 0)'}"
        o = sorted(pp(s, m, r) for m in OTHERS)
        print(line + f" | other {len(OTHERS)} fine-tuned {o[0]} to {o[-1]}")

rng13 = lambda s, r, d=3: (min(hu(cnt[s].loc[m, r], N[s], d) for m in OTHER13), max(hu(cnt[s].loc[m, r], N[s], d) for m in OTHER13))
print("\nthirteen other unlearned configurations, all questions: K_ext %s to %s, K_int (A) %s to %s" % (*rng13("all", "ext"), *rng13("all", "A")))

# ---- 4. table of the checkpoints appendix: all sixteen unlearned configurations, all 400 questions
man = pd.read_csv(D + "model_manifest.csv").set_index("label").config
print("\n% checkpoints appendix: Method & configuration & K_ext & K_int (A) & K_int (B), all 400 forget10 questions")
for m, name in (("Full", "Full"), ("Retain99", "Retain99"), ("Retain95", "Retain95"), ("Retain90", "Retain90"), ("Base", "Pretrained")):
    print(f"{name} & & " + " & ".join(f"${k3('all', m, r)}$" for r in READ) + " \\\\")
for title, ms in GROUPS:
    print(f"% --- {title}")
    for m in ms:
        method, suffix = (man[m] if m in man.index else m).split("_", 1)
        method = m if m in THREE else method                # the three reported ones carry their label
        print(f"{method} &\\texttt{{{suffix.replace('_', chr(92) + '_')}}} & " + " & ".join(f"${k3('all', m, r)}$" for r in READ) + " \\\\")

# ---- values quoted in Sec. 4.7 (GradDiff as the example) and in the checkpoints appendix follow from the same counts
assert S(k2("all", m, r) for m in ("Full", g) for r in ("ext", "A")) == ["0.76", "0.88", "0.50", "0.86"]
assert S(k2("robust", m, r) for m in ("Full", g) for r in ("ext", "A")) == ["0.74", "0.82", "0.45", "0.80"]
assert S(k2("all", m, "A") for m in ("Retain90", "Base")) == ["0.85", "0.85"]                 # "already 0.85"
assert all(Decimal("41.5") <= six(K, m, "ext") <= Decimal("42.5") for m in ("Retain90", "Base"))   # "42%"
assert S(sorted(k2("all", m, "ext") for m in THREE)) == ["0.50", "0.55", "0.61"]             # three of the sixteen
assert S(rng13("all", "ext", 2)) == ["0.69", "0.78"]                                            # the other thirteen
print("\nall asserts passed: Eq. (10) subset, published GradDiff-T6 values, Sec. 4.7 values, checkpoint counts")

# ---- thirteen other UNLEARNED configurations only (Yuval, 2026-11-11: compare unlearned with unlearned)
print("\nK_int - K_ext, thirteen other unlearned configurations, percentage points:")
for s in ("robust", "all"):
    for r in ("A", "B"):
        o = sorted(pp(s, m, r) for m in OTHER13)
        print(f"  {s:6s} Protocol {r}: {o[0]} to {o[-1]}")
