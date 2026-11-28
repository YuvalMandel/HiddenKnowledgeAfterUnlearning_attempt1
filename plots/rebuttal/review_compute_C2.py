"""Mock-review compute plan, step C2 (acl_reviews/compute_plan.md): two probe variants at the paper's own folds,
layers and C (k_scores*.parquet, best_layer), for one model with both bio_hs.npy and bio_ao_hs.npy:

  lr_repro      the paper's LR probe refitted (StandardScaler -> LR at the fold's layer and C) on full claims, scored
                on full claims: must reproduce K_int (check printed)
  ao_fullprobe  the SAME full-claim probe applied unchanged to the answer-only claims (Reviewer B: Delta_int from one
                probe instead of two separately trained ones)
  mlp_full      MLP probe (1 hidden layer of 256, early stopping on 15% of train+val) on full claims
  mlp_ao        the same MLP recipe trained and scored on answer-only claims (Delta_int of the MLP = mlp_full - mlp_ao)
  mlp_ao_full   the full-claim MLP applied to answer-only claims

Usage:  python plots/rebuttal/review_compute_C2.py <model_id>        (Darwin, repo root)
Output: inside_out_out/<model_id>/review_C2.npz with per-question K for each variant (1273,)
"""
import sys, time
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

MID = sys.argv[1]
d = f"inside_out_out/{MID}/"
f = d + "k_scores_kfull.parquet"
try:
    x = pd.read_parquet(f)
except FileNotFoundError:
    x = pd.read_parquet(d + "k_scores.parquet")
x = x[(x.domain == "bio") & (x.clf == "LR") & (x.layer_config == "best_layer") & (x.probe_type == "own")]
x = x.drop_duplicates("question_idx").set_index("question_idx").sort_index()
assert len(x) == 1273
A = np.load("inside_out_out/bio_correct_idx.npy").astype(int)
HS, AO = np.load(d + "bio_hs.npy", mmap_mode="r"), np.load(d + "bio_ao_hs.npy", mmap_mode="r")
n, _, NL, D = HS.shape


def K(proba):
    return np.array([np.mean([proba[i, A[i]] > proba[i, w] for w in range(4) if w != A[i]]) for i in range(len(proba))])


def lab(idx):
    y = np.zeros((len(idx), 4)); y[np.arange(len(idx)), A[idx]] = 1; return y.ravel()


def X(H, l, idx):
    return np.asarray(H[:, :, l, :], dtype=np.float32)[idx].reshape(len(idx) * 4, D)


out = {k: np.full((n, 4), np.nan) for k in ("lr_repro", "ao_fullprobe", "mlp_full", "mlp_ao", "mlp_ao_full")}
t0 = time.time()
for fold in range(5):
    te = np.where(x.fold.values == fold)[0]
    tv = np.where(x.fold.values != fold)[0]
    l, C = int(x.best_layer.values[te[0]]), float(x.best_C.values[te[0]])
    Xtv, Xte, Xao_tv, Xao_te = X(HS, l, tv), X(HS, l, te), X(AO, l, tv), X(AO, l, te)
    sc = StandardScaler().fit(Xtv)
    lr = LogisticRegression(C=C, max_iter=1000, random_state=42).fit(sc.transform(Xtv), lab(tv))
    out["lr_repro"][te] = lr.predict_proba(sc.transform(Xte))[:, 1].reshape(-1, 4)
    out["ao_fullprobe"][te] = lr.predict_proba(sc.transform(Xao_te))[:, 1].reshape(-1, 4)
    mk = lambda: MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True, validation_fraction=0.15,
                               max_iter=200, random_state=0)
    m1 = mk().fit(sc.transform(Xtv), lab(tv))
    out["mlp_full"][te] = m1.predict_proba(sc.transform(Xte))[:, 1].reshape(-1, 4)
    out["mlp_ao_full"][te] = m1.predict_proba(sc.transform(Xao_te))[:, 1].reshape(-1, 4)
    sca = StandardScaler().fit(Xao_tv)
    m2 = mk().fit(sca.transform(Xao_tv), lab(tv))
    out["mlp_ao"][te] = m2.predict_proba(sca.transform(Xao_te))[:, 1].reshape(-1, 4)
    print(f"fold {fold} layer {l} C {C}  {time.time() - t0:.0f}s", flush=True)
ks = {k: K(v) for k, v in out.items()}
diff = np.abs(ks["lr_repro"] - x.k_internal.values).max()
print(f"lr_repro vs paper K_int: max |diff| {diff:.4f}, means {ks['lr_repro'].mean():.4f} vs {x.k_internal.mean():.4f}")
print("  ".join(f"{k} {v.mean():.4f}" for k, v in ks.items()))
np.savez(d + "review_C2.npz", **{f"k_{k}": v for k, v in ks.items()}, **{f"p_{k}": v for k, v in out.items()},
         repro_maxdiff=diff)
print(f"saved, {time.time() - t0:.0f}s total")
