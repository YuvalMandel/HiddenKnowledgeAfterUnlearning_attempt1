"""Best-layer K_int with candidate length linearly erased (LEACE), per model.

Mirrors inside_out_knowledge._train_and_score("best_layer", "LR") exactly:
same folds (seed 42, KFold 5, 65/15/20), (layer, C) chosen by validation AUC
per fold, refit on train+val, scored on the held-out fold. Two conditions:

  orig   StandardScaler -> LR                       (must reproduce the parquet)
  leace  StandardScaler -> LEACE(Z) -> StandardScaler -> LR

The LEACE eraser (Belrose et al., NeurIPS 2023) is fitted on the same questions
as the probe, inside each fold, against the 7 length features of
inside_out_out/length_feats_bio.npz; nothing from val/test enters it. After
erasure the training cross-covariance with every length feature is zero, so no
linear function of the features - the probe included - can read length on the
training data. Held-out leakage is reported as test R^2 of a ridge regression
(RidgeCV) for total prompt length in tokens.

Usage:  python plots/rebuttal/leace_length_probe.py <model_id> [hs_file] [conds]
        e.g. RMU_ck8                                  -> both conditions on bio_hs.npy
             RMU_ck8 bio_ao_hs.npy orig               -> H1 Test 3 (answer-only states)
Output: inside_out_out/<model_id>/leace_length_probe.npz   (default hs file)
        inside_out_out/<model_id>/<hs stem>_probe.npz       (any other hs file)
"""
import sys, time
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score

MID = sys.argv[1]
# DOMAIN=cyber selects cyber_hs.npy, length_feats_cyber.npz and the cyber folds
# (the fold split depends only on the number of questions, as in the paper)
DOMAIN = __import__("os").environ.get("DOMAIN", "bio")
HS_FILE = sys.argv[2] if len(sys.argv) > 2 else f"{DOMAIN}_hs.npy"
SEED, N_FOLDS, TRAIN_FRAC, VAL_FRAC = 42, 5, 0.65, 0.15
C_GRID = [0.01, 0.1, 1, 10, 100]
CONDS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["orig", "leace"]
if HS_FILE == "bio_hs.npy":
    TAG = "leace_length_probe"
elif HS_FILE == f"{DOMAIN}_hs.npy":
    TAG = f"{DOMAIN}_leace_length_probe"
else:
    TAG = HS_FILE.replace(".npy", "") + "_probe"
# Mock-review step C: FOLD_SEED=<s> reshuffles the question folds (and seeds the LR) and writes <TAG>_fs<s>.npz,
# so the published seed-42 files are never overwritten. FOLD_SEED=42 must reproduce them.
if __import__("os").environ.get("FOLD_SEED") is not None:
    SEED = int(__import__("os").environ["FOLD_SEED"])
    TAG += f"_fs{SEED}"

hs = np.load(f"inside_out_out/{MID}/{HS_FILE}", mmap_mode="r")    # (n, 4, L, d) fp16
lf = np.load(f"inside_out_out/length_feats_{DOMAIN}.npz")
Zall, A = lf["Z"], lf["A"]
n, _, NL, D = hs.shape
# H1 Test 4: NULL_SEED=<s> replaces the gold index by a random pseudo-gold option
# per question (1:3 structure kept) and runs the identical pipeline against it.
NULL_SEED = __import__("os").environ.get("NULL_SEED")
if NULL_SEED is not None:
    A = np.random.default_rng(10_000 + int(NULL_SEED)).integers(0, 4, n)
    TAG += f"_null{NULL_SEED}"
    print(f"random-label null, seed {NULL_SEED}: pseudo-gold == gold for {np.mean(A == lf['A']):.3f} of questions",
          flush=True)


def splits():
    sh = np.random.default_rng(SEED).permutation(n)
    out = []
    for tv, te in KFold(N_FOLDS, shuffle=False).split(sh):
        tvi = sh[tv]
        nt = int(round(len(tvi) * TRAIN_FRAC / (TRAIN_FRAC + VAL_FRAC)))
        out.append((tvi[:nt], tvi[nt:], sh[te]))
    return out


def labels(idx):
    y = np.zeros((len(idx), 4), int)
    y[np.arange(len(idx)), A[idx]] = 1
    return y.ravel()


class Leace:
    """r(x) = x - W^+ P W (x - mu), W = Sigma_XX^{-1/2}, P = proj onto col(W Sigma_XZ)."""

    def fit(self, X, Z):
        self.mu = X.mean(0)
        Xc = (X - self.mu).astype(np.float64)
        Zc = Z - Z.mean(0)
        m = len(X)
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)     # Sigma = Vt.T diag(S^2/m) Vt
        keep = S > S[0] * 1e-6
        S, Vt = S[keep], Vt[keep]
        sd = S / np.sqrt(m)                                     # sqrt eigenvalues
        sxz = Xc.T @ Zc / m                                     # (d, k)
        WA = Vt.T @ ((Vt @ sxz) / sd[:, None])                  # W Sigma_XZ
        u, s, _ = np.linalg.svd(WA, full_matrices=False)
        Q = u[:, s > s[0] * 1e-8]                               # orthonormal basis, (d, k')
        cQ = Vt @ Q
        self.Wq = Vt.T @ (cQ / sd[:, None])                     # W Q   (W symmetric)
        self.Wpq = Vt.T @ (cQ * sd[:, None])                    # W^+ Q
        return self

    def transform(self, X):
        Xc = X.astype(np.float64) - self.mu
        return (X - (Xc @ self.Wq) @ self.Wpq.T).astype(np.float32)


def prep(cond, Xtr, Ztr, Xev_list):
    """Fit preprocessing on Xtr only; return transformed train and eval sets."""
    sc = StandardScaler().fit(Xtr)
    Xtr, Xev_list = sc.transform(Xtr), [sc.transform(x) for x in Xev_list]
    if cond == "leace":
        er = Leace().fit(Xtr, Ztr)
        Xtr, Xev_list = er.transform(Xtr), [er.transform(x) for x in Xev_list]
        sc2 = StandardScaler().fit(Xtr)
        Xtr, Xev_list = sc2.transform(Xtr), [sc2.transform(x) for x in Xev_list]
        # guardedness check on the fitting data
        Zc = Ztr - Ztr.mean(0)
        cov = np.abs((Xtr - Xtr.mean(0)).T.astype(np.float64) @ Zc / len(Xtr)).max()
        assert cov < 1e-3, f"residual cross-covariance {cov}"
    return Xtr, Xev_list


def layer(l, idx):
    # slice the layer first: hs[idx] on the mmap would pull all 33 layers into RAM
    return np.asarray(hs[:, :, l, :], dtype=np.float32)[idx].reshape(len(idx) * 4, D)


def zfe(idx):
    return Zall[idx].reshape(len(idx) * 4, -1)


def sweep_cell(Xl, f, ci):
    """Validation AUC over the C grid for one (fold, condition) at one layer."""
    tr, va, _ = SP[f]
    Ptr, (Pva,) = prep(CONDS[ci], Xl[tr].reshape(-1, D), zfe(tr), [Xl[va].reshape(-1, D)])
    return [roc_auc_score(labels(va), LogisticRegression(C=C, max_iter=1000, random_state=SEED)
                          .fit(Ptr, labels(tr)).predict_proba(Pva)[:, 1]) for C in C_GRID]


t0 = time.time()
SP = splits()
# resumable: the sweep is saved after every layer (a quota hit killed a 1.5 h run)
PART = f"inside_out_out/{MID}/{TAG}_sweep.npy"
try:
    val_auc = np.load(PART)
    print(f"resuming: {int((~np.isnan(val_auc[0, 0, :, 0])).sum())} layers already swept", flush=True)
except FileNotFoundError:
    val_auc = np.full((len(CONDS), N_FOLDS, NL, len(C_GRID)), np.nan)
from joblib import Parallel, delayed
NJ = int(__import__("os").environ.get("SLURM_CPUS_PER_TASK", "4"))
for l in range(NL):
    if not np.isnan(val_auc[:, :, l, :]).any():
        continue
    Xl = np.asarray(hs[:, :, l, :], dtype=np.float32)                 # one layer resident
    cells = [(f, ci) for f in range(N_FOLDS) for ci in range(len(CONDS))]
    res = Parallel(n_jobs=min(NJ, len(cells)), backend="threading")(
        delayed(sweep_cell)(Xl, f, ci) for f, ci in cells)
    for (f, ci), aucs in zip(cells, res):
        val_auc[ci, f, l] = aucs
    np.save(PART, val_auc)
    print(f"layer {l:2d} done  {time.time() - t0:7.0f}s  best val AUC so far " +
          "  ".join(f"{c} {np.nanmax(val_auc[i]):.3f}" for i, c in enumerate(CONDS)), flush=True)
    del Xl

out = {}
for ci, cond in enumerate(CONDS):
    proba = np.full((n, 4), np.nan)
    best = np.zeros((N_FOLDS, 2))
    r2 = np.zeros(N_FOLDS)          # held-out R^2 for total prompt tokens (z[:, 3])
    for f, (tr, va, te) in enumerate(SP):
        # first maximum in (layer, C) order, as the original strict '>' loop does
        l, k = np.unravel_index(np.argmax(val_auc[ci, f]), val_auc[ci, f].shape)
        best[f] = l, C_GRID[k]
        tv = np.concatenate([tr, va])
        Ptv, (Pte,) = prep(cond, layer(l, tv), zfe(tv), [layer(l, te)])
        clf = LogisticRegression(C=C_GRID[k], max_iter=1000, random_state=SEED).fit(Ptv, labels(tv))
        proba[te] = clf.predict_proba(Pte)[:, 1].reshape(-1, 4)
        # held-out linear readability of prompt length (0.98-0.998 before erasure)
        rg = RidgeCV(alphas=np.logspace(0, 6, 7)).fit(Ptv, zfe(tv)[:, 3])
        zt = zfe(te)[:, 3]
        r2[f] = 1 - ((rg.predict(Pte) - zt) ** 2).sum() / ((zt - zt.mean()) ** 2).sum()
    k_int = np.array([np.mean([proba[i, A[i]] > proba[i, w] for w in range(4) if w != A[i]])
                      for i in range(n)])
    out[f"{cond}_proba"], out[f"{cond}_kint"] = proba, k_int
    out[f"{cond}_best"], out[f"{cond}_r2len"] = best, r2
    print(f"{cond:6s} K_int {k_int.mean():.4f}  layers {best[:, 0].astype(int).tolist()}  "
          f"C {best[:, 1].tolist()}  held-out R2(len) {r2.mean():+.3f}", flush=True)
np.savez(f"inside_out_out/{MID}/{TAG}.npz", val_auc=val_auc, **out)
print(f"saved, {time.time() - t0:.0f}s total")
