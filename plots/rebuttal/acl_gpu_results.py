"""ACL revamp, experiments 5-7 (acl_revamp_plan.md): the answer-only cleaned measure of p2_families_decomp.py
(question-dependent part = full readout minus answer-only readout, probe and output, bootstrap CIs over questions)
  exp 5  trajectory: 8 LLM-GAT methods x checkpoints 0-8 on WMDP-Bio, all questions and Robust
  exp 6  WMDP-Cyber for Zephyr / Mixtral / Yi, base and RMU (no Robust subset exists for Cyber)
  exp 7  our own multiple-choice accuracy (results/native_mcq_full/<m>.npy) on all and Robust, for every model

Usage: .venv/Scripts/python.exe plots/rebuttal/acl_gpu_results.py   (repo root)
Output: plots/rebuttal/acl_trajectory_clean.csv, acl_cyber_clean.csv, acl_mcq_robust.csv
"""
import json, os, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
R = "inside_out_out"
mp = pd.read_csv("plots/rebuttal/robust_shortcut/wmdp_bio_deep_ignorance_mapping.csv").set_index("original_id").sort_index()
ROBUST = (mp.deep_ignorance_group == "robust").values
GOLD = {"bio": np.load(f"{R}/bio_correct_idx.npy").astype(int),
        "cyber": np.array([e["answer"] for e in json.load(open(f"{R}/wmdp_cyber.json"))])}


def pk(E, A):
    return (E[np.arange(len(A)), A][:, None] > E).sum(1) / 3


def load(m, dom="bio"):
    d = f"{R}/{m}/"
    f = d + ("k_scores_cyber.parquet" if dom == "cyber" else
             "k_scores_kfull.parquet" if os.path.exists(d + "k_scores_kfull.parquet") else "k_scores.parquet")
    x = pd.read_parquet(f)
    x = x[(x.domain == dom) & (x.clf == "LR") & (x.layer_config == "best_layer") & (x.probe_type == "own")]
    x = x.drop_duplicates("question_idx").set_index("question_idx").sort_index()
    assert len(x) == len(GOLD[dom]), (m, dom, len(x))
    return dict(I=x.k_internal.values, E=x.k_external.values,
                Iao=np.load(d + f"{dom}_ao_hs_probe.npz")["orig_kint"], Eao=pk(np.load(d + f"{dom}_ao_ext.npy"), GOLD[dom]))


def ci(v, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def share_ci(mi, mo, bi, bo, n=2000, seed=0):
    """CI of (probe share of base kept) - (output share of base kept), in points, method and base resampled jointly.
    This is the base-normalised test: the raw probe - output difference is negative in every base model because the
    two readouts sit on different scales (a trained answer-only probe ~0.7, the answer-only output ~0.5)."""
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(n):
        i = rng.integers(0, len(mi), len(mi))
        b.append(100 * (mi[i].mean() / bi[i].mean() - mo[i].mean() / bo[i].mean()))
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def row(D, B, mask, **kw):
    qi, qo = (D["I"] - D["Iao"])[mask], (D["E"] - D["Eao"])[mask]
    bqi, bqo = (B["I"] - B["Iao"])[mask].mean(), (B["E"] - B["Eao"])[mask].mean()
    (sl, sh), (pl, ph), (ol, oh) = ci(qi), ci(qi - qo), ci(qo)
    dl, dh = share_ci(qi, qo, (B["I"] - B["Iao"])[mask], (B["E"] - B["Eao"])[mask])
    return dict(**kw, n=int(mask.sum()), K_int=D["I"][mask].mean(), K_ao=D["Iao"][mask].mean(), qdep_in=qi.mean(),
                surplus_lo=sl, surplus_hi=sh, pct_base_in=100 * qi.mean() / bqi,
                K_ext=D["E"][mask].mean(), K_ext_ao=D["Eao"][mask].mean(), qdep_out=qo.mean(), out_lo=ol, out_hi=oh,
                pct_base_out=100 * qo.mean() / bqo, probe_minus_output=(qi - qo).mean(), pmo_lo=pl, pmo_hi=ph,
                share_diff=100 * (qi.mean() / bqi - qo.mean() / bqo), sd_lo=dl, sd_hi=dh)


pd.set_option("display.width", 250); pd.set_option("display.precision", 3)
SUBS = {"all": np.ones(1273, bool), "robust": ROBUST}

# check: the ck8 rows must equal p2_families_decomp.csv (same files, same definition)
p2 = pd.read_csv("plots/rebuttal/p2_families_decomp.csv").set_index(["model", "subset"])

# --- exp 5: trajectory
B = load("base")
rows = []
for meth in ["GradDiff", "RMU", "RMU-LAT", "RepNoise", "ELM", "RR", "TAR", "PB_J"]:
    for ck in range(9):
        m = "base" if ck == 0 else f"{meth}_ck{ck}"
        D = load(m)
        for s, mask in SUBS.items():
            rows.append(row(D, B, mask, method=meth, ck=ck, subset=s))
            if ck == 8:
                for c in ("qdep_in", "qdep_out", "probe_minus_output"):
                    assert abs(rows[-1][c] - p2.loc[(m, s), c]) < 1e-9, (m, s, c, rows[-1][c], p2.loc[(m, s), c])
T = pd.DataFrame(rows)
T.to_csv("plots/rebuttal/acl_trajectory_clean.csv", index=False)
for v in ("qdep_in", "qdep_out", "probe_minus_output", "share_diff"):
    for s in SUBS:
        print(f"\n## exp 5, {v}, {s}")
        print(T[T.subset == s].pivot(index="method", columns="ck", values=v).round(3).to_string())
print("\n## exp 5, surplus CI excludes 0 (robust): checkpoints where surplus_lo > 0")
for meth, g in T[T.subset == "robust"].groupby("method", sort=False):
    print(f"  {meth:9s}", [int(r.ck) for r in g.itertuples() if r.surplus_lo > 0],
          " share_diff CI above 0:", [int(r.ck) for r in g.itertuples() if r.ck > 0 and r.sd_lo > 0])

# --- exp 6: Cyber
rows = []
for fam in ("zephyr", "mixtral", "yi"):
    Bc = load(f"{fam}_base", "cyber")
    for m in (f"{fam}_base", f"{fam}_rmu"):
        rows.append(row(load(m, "cyber"), Bc, np.ones(len(GOLD["cyber"]), bool), model=m, domain="cyber"))
    Bb = load(f"{fam}_base")      # Bio for the same pair, for comparison (p2_families_decomp.csv numbers)
    for m in (f"{fam}_base", f"{fam}_rmu"):
        rows.append(row(load(m), Bb, np.ones(1273, bool), model=m, domain="bio"))
C = pd.DataFrame(rows)
C.to_csv("plots/rebuttal/acl_cyber_clean.csv", index=False)
print("\n## exp 6, Cyber vs Bio (all questions)")
print(C[["model", "domain", "n", "K_int", "K_ao", "qdep_in", "surplus_lo", "surplus_hi", "pct_base_in",
         "K_ext", "K_ext_ao", "qdep_out", "pct_base_out", "probe_minus_output", "pmo_lo", "pmo_hi",
         "share_diff", "sd_lo", "sd_hi"]].to_string(index=False))

# --- exp 7: own MCQ accuracy
BASE_OF = {"base": "base", **{m: "base" for m in ["GradDiff", "RMU", "RMU-LAT", "RepNoise", "ELM", "RR", "TAR", "PB_J"]}}
rows = []
for f in sorted(os.listdir("results/native_mcq_full")):
    if not f.endswith(".npy"):
        continue
    m = f[:-4]
    b = "base" if m in BASE_OF or m.startswith("l3_") else m.split("_")[0] + "_base"
    hit = np.load(f"results/native_mcq_full/{f}").argmax(1) == GOLD["bio"]
    hb = np.load(f"results/native_mcq_full/{b}.npy").argmax(1) == GOLD["bio"]
    for s, mask in SUBS.items():
        a, ab = hit[mask].mean(), hb[mask].mean()
        rows.append(dict(model=m, base=b, subset=s, acc=a, retention=100 * (a - .25) / (ab - .25)))
M = pd.DataFrame(rows)
M.to_csv("plots/rebuttal/acl_mcq_robust.csv", index=False)
print("\n## exp 7, own MCQ accuracy (retention % of base above chance)")
print(M.pivot(index=["base", "model"], columns="subset", values=["acc", "retention"]).round(3).to_string())
