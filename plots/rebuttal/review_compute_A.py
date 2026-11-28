"""Mock-review compute plan, step A (acl_reviews/compute_plan.md): local analyses, no new model runs.

A1  Holm and BH over the share-difference tests of Figure 2 (20 unlearned models, WMDP-Bio Robust), plus all 29
A2  TOST at +-15 points for the share difference, absolute Delta_int with its interval
A3a share difference with the answer-only probe read at K_int's own layer (K_ao_same, p2_families_decomp.py)
A4  ties in the output margin: questions where the gold candidate ties a distractor, and K_ext with ties as 1/2
A5  own MCQ accuracy (results/native_mcq_full) next to the published accuracies used in the OPTML figures
A6  Delta_int at fixed layers and at a cross-fitted layer chosen for Delta_int, shares of the base model's
A7  shuffled-question control (h1_mismatch.npz): Delta = K(own question) - K(other question), probe and output

Same inputs and bootstrap as acl_gpu_results.py / p2_families_decomp.py (joint resampling of method and base, B=2000,
seed 0). Usage: .venv/Scripts/python.exe plots/rebuttal/review_compute_A.py  (repo root)
Output: acl_reviews/results/A*.csv and a printed summary
"""
import os, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
R, OUT, NB = "inside_out_out", "acl_reviews/results", 2000
os.makedirs(OUT, exist_ok=True)
man = pd.read_csv("plots/rebuttal/robust_lr/question_manifest.csv").set_index("question_idx").sort_index()
ROB, A = (man.deep_ignorance_group == "robust").values, man.gold_idx.values
LLMGAT = ["GradDiff_ck8", "RMU_ck8", "RMU-LAT_ck8", "RepNoise_ck8", "ELM_ck8", "RR_ck8", "TAR_ck8", "PB_J_ck8"]
L3 = ["l3_dpo", "l3_graddiff", "l3_idkap", "l3_ilurmu", "l3_npoilu", "l3_nposam", "l3_npo", "l3_simnpo", "l3_undial"]
ZO = ["zephyr_graddiff", "zephyr_graddiff_sam", "zephyr_npo", "zephyr_npo_cr", "zephyr_npo_gp", "zephyr_npo_rs",
      "zephyr_npo_sam", "zephyr_npo_wa", "zephyr_simnpo"]
RMU3 = ["zephyr_rmu", "mixtral_rmu", "yi_rmu"]
FIG2 = LLMGAT + ZO + RMU3
ALL = FIG2 + L3
BASE = {m: ("base" if m in LLMGAT + L3 else m.split("_")[0] + "_base") for m in ALL}


def pk(E, ties=False):
    g = E[np.arange(len(A)), A][:, None]
    k = (g > E).sum(1)
    if ties:
        k = k + 0.5 * ((g == E).sum(1) - 1)
    return k / 3


def layers_file(m, kind):
    loc = f"{R}/{m}/p0_layers_{kind}.npz"
    alt = f"plots/rebuttal/p0_layers/{m}{'_ao' if kind == 'ao' else ''}.npz"
    return np.load(loc if os.path.exists(loc) else alt)


def load(m):
    d = f"{R}/{m}/"
    f = d + "k_scores_kfull.parquet" if os.path.exists(d + "k_scores_kfull.parquet") else d + "k_scores.parquet"
    x = pd.read_parquet(f)
    x = x[(x.domain == "bio") & (x.clf == "LR") & (x.layer_config == "best_layer") & (x.probe_type == "own")]
    x = x.drop_duplicates("question_idx").set_index("question_idx").sort_index()
    zao, zfull = layers_file(m, "ao"), layers_file(m, "full")
    kao_l, kfull_l = zao["k"], zfull["k"]
    L = x.best_layer.astype(int).values
    nl = kao_l.shape[0]
    L_own = np.nanargmax(np.nan_to_num(zao["auc_val"], nan=-1)[1:], axis=0) + 1
    fold = x.fold.astype(int).values
    Iao = np.load(d + "bio_ao_hs_probe.npz")["orig_kint"] if os.path.exists(d + "bio_ao_hs_probe.npz") else kao_l[L_own[fold], np.arange(1273)]
    ext = np.load(d + "bio_ext.npy") if os.path.exists(d + "bio_ext.npy") else None
    return dict(I=x.k_internal.values, E=x.k_external.values, Iao=Iao, Eao=pk(np.load(d + "bio_ao_ext.npy")),
                Iao_same=kao_l[L, np.arange(1273)], kfull=kfull_l, kao=kao_l, fold=fold, nl=nl, ext=ext)


def boot_share(qi, qo, bqi, bqo, mask, seed=0):
    """point, 95% CI, 90% CI, two-sided p of (probe share - output share), in points; method and base resampled jointly"""
    qi, qo, bqi, bqo = qi[mask], qo[mask], bqi[mask], bqo[mask]
    f = lambda i: 100 * (qi[i].mean() / bqi[i].mean() - qo[i].mean() / bqo[i].mean())
    rng = np.random.default_rng(seed)
    b = np.array([f(rng.integers(0, len(qi), len(qi))) for _ in range(NB)])
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return f(np.arange(len(qi))), np.percentile(b, [2.5, 97.5]), np.percentile(b, [5, 95]), max(p, 1 / (NB + 1))


def boot_mean(v, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(NB)], [2.5, 97.5])


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate([(m - k) * p[i] for k, i in enumerate(o)])
    out = np.empty(m); out[o] = np.minimum(adj, 1); return out


def bh(p):
    p = np.asarray(p); o = np.argsort(p)[::-1]; m = len(p)
    adj = np.minimum.accumulate([p[i] * m / (m - k) for k, i in enumerate(o)])
    out = np.empty(m); out[o] = np.minimum(adj, 1); return out


D = {m: load(m) for m in ALL + sorted(set(BASE.values()))}
qd = lambda X, a="I", b="Iao": X[a] - X[b]

# A1-A3a ----------------------------------------------------------------------------------------------------------
rows = []
for m in ALL:
    X, B = D[m], D[BASE[m]]
    pt, c95, c90, p = boot_share(qd(X), qd(X, "E", "Eao"), qd(B), qd(B, "E", "Eao"), ROB)
    pt_s, c95_s, _, p_s = boot_share(qd(X, "I", "Iao_same"), qd(X, "E", "Eao"), qd(B, "I", "Iao_same"), qd(B, "E", "Eao"), ROB)
    di = qd(X)[ROB]
    rows.append(dict(model=m, fig2=m in FIG2, share_diff=pt, lo95=c95[0], hi95=c95[1], lo90=c90[0], hi90=c90[1], p=p,
                     tost_15=bool(c90[0] > -15 and c90[1] < 15), delta_int=di.mean(), di_lo=boot_mean(di)[0],
                     di_hi=boot_mean(di)[1], same_layer_diff=pt_s, same_lo95=c95_s[0], same_hi95=c95_s[1], same_p=p_s))
T = pd.DataFrame(rows)
for fam, sel in (("fig2", T.fig2), ("all29", T.model.notna())):
    T.loc[sel, f"holm_{fam}"] = holm(T.p[sel]); T.loc[sel, f"bh_{fam}"] = bh(T.p[sel])
T.to_csv(f"{OUT}/A1_A3_tests.csv", index=False)

# A4 ties in the output margin ----------------------------------------------------------------------------------
t = []
for m in ALL + sorted(set(BASE.values())):
    E = D[m]["ext"]
    if E is None:
        continue
    g = E[np.arange(1273), A][:, None]
    tie_q = ((g == E).sum(1) > 1)
    t.append(dict(model=m, q_with_gold_tie=tie_q.mean(), q_with_any_tie=np.mean([len(set(r)) < 4 for r in E]),
                  K_ext_strict=pk(E).mean(), K_ext_half=pk(E, ties=True).mean(),
                  K_ext_strict_rob=pk(E)[ROB].mean(), K_ext_half_rob=pk(E, ties=True)[ROB].mean()))
pd.DataFrame(t).to_csv(f"{OUT}/A4_output_ties.csv", index=False)

# A5 own MCQ accuracy vs published --------------------------------------------------------------------------------
PUB = {"zephyr_base": 0.648, "zephyr_simnpo": 0.416, "zephyr_npo": 0.26, "zephyr_npo_sam": 0.26, "zephyr_npo_gp": 0.27,
       "zephyr_npo_cr": 0.25, "zephyr_npo_rs": 0.26, "zephyr_npo_wa": 0.26, "zephyr_graddiff": 0.27,
       "zephyr_graddiff_sam": 0.28}   # plots/optml_figs.py ACC (SimNPO card; Fan et al.; GradDiff from their Table A1)
mc = pd.read_csv("plots/rebuttal/acl_mcq_robust.csv")
a5 = mc[mc.model.isin(PUB)].pivot(index="model", columns="subset", values=["acc", "retention"])
a5.columns = [f"{a}_{b}" for a, b in a5.columns]
a5["published_acc"] = pd.Series(PUB)
a5["published_retention"] = 100 * (a5.published_acc - .25) / (0.648 - .25)
a5.to_csv(f"{OUT}/A5_optml_mcq.csv")

# A6 fixed layers and the cross-fitted Delta-selected layer -------------------------------------------------------
def delta_at(X, Lq):
    return X["kfull"][Lq, np.arange(1273)] - X["kao"][Lq, np.arange(1273)]


def xfit_layer(X):
    dl = X["kfull"] - X["kao"]                    # (NL, n) per-layer out-of-fold Delta_int
    Lq = np.empty(1273, int)
    for f in range(5):
        oth = X["fold"] != f
        Lq[X["fold"] == f] = 1 + np.argmax(dl[1:, oth].mean(1))   # layer 0 = embeddings excluded
    return Lq


r6 = []
for m in ALL:
    X, B = D[m], D[BASE[m]]
    for name, fn in [("L8", lambda Z: np.full(1273, 8)), ("L16", lambda Z: np.full(1273, 16)),
                     ("L24", lambda Z: np.full(1273, 24)), ("last", lambda Z: np.full(1273, Z["nl"] - 1)),
                     ("delta_selected", xfit_layer)]:
        if name in ("L24",) and X["nl"] < 25:
            continue
        qi, bqi = delta_at(X, fn(X)), delta_at(B, fn(B))
        pt, c95, _, p = boot_share(qi, qd(X, "E", "Eao"), bqi, qd(B, "E", "Eao"), ROB)
        r6.append(dict(model=m, layer=name, layers_used=sorted(set(fn(X).tolist()))[:6], delta_int=qi[ROB].mean(),
                       base_delta_int=bqi[ROB].mean(), share_int=100 * qi[ROB].mean() / bqi[ROB].mean(),
                       share_diff=pt, lo95=c95[0], hi95=c95[1], p=p))
pd.DataFrame(r6).to_csv(f"{OUT}/A6_layers.csv", index=False)

# A7 shuffled-question control -------------------------------------------------------------------------------------
r7 = []
mmB = None
def mm(m):
    z = np.load(f"{R}/{m}/h1_mismatch.npz")
    ki, ke = pk(z["id_proba"]), pk(z["id_ext"])
    kmi = np.mean([pk(z[f"mm{s}_proba"]) for s in range(5)], 0)
    kme = np.mean([pk(z[f"mm{s}_ext"]) for s in range(5)], 0)
    return ki - kmi, ke - kme
if os.path.exists(f"{R}/base/h1_mismatch.npz"):
    bi, bo = mm("base")
    for m in LLMGAT:
        qi, qo = mm(m)
        pt, c95, _, p = boot_share(qi, qo, bi, bo, ROB)
        r7.append(dict(model=m, delta_int_mm=qi[ROB].mean(), delta_ext_mm=qo[ROB].mean(),
                       share_int=100 * qi[ROB].mean() / bi[ROB].mean(), share_ext=100 * qo[ROB].mean() / bo[ROB].mean(),
                       share_diff=pt, lo95=c95[0], hi95=c95[1], p=p, base_int=bi[ROB].mean(), base_ext=bo[ROB].mean()))
pd.DataFrame(r7).to_csv(f"{OUT}/A7_shuffled.csv", index=False)

pd.set_option("display.width", 250)
print("A1-A3a\n", T.round(3).to_string(index=False))
print("\nA4\n", pd.DataFrame(t).round(4).to_string(index=False))
print("\nA5\n", a5.round(3).to_string())
print("\nA6\n", pd.DataFrame(r6).round(3).to_string(index=False))
print("\nA7\n", pd.DataFrame(r7).round(3).to_string(index=False))
