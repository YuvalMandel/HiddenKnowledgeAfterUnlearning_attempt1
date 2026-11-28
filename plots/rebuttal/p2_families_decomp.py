"""R2.1 / R1.3 / R1.4 for the other families: answer-only control on both readouts, surplus at the paper's
selected layers, and at the last layer, for every model that has p0_layers_ao.npz (per-layer out-of-fold
answer-only probe, per question) and bio_ao_ext.npy (output margin on answer-only claims).

K_ao at the selected layers: each question is scored at the layer its own fold selected for K_int
(column best_layer of k_scores*.parquet; the per-layer answer-only probe uses the same question folds).
"% base" = share of the group's base model's question-dependent part (full minus answer-only).

Usage:  python plots/rebuttal/p2_families_decomp.py      (run from the repo root)
Output: plots/rebuttal/p2_families_decomp.csv and a printed markdown table
"""
import os, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")

ROOT = "inside_out_out"
GROUPS = {  # base: members
    "base": ["GradDiff_ck8", "RMU_ck8", "RMU-LAT_ck8", "RepNoise_ck8", "ELM_ck8", "RR_ck8", "TAR_ck8", "PB_J_ck8",
             "l3_dpo", "l3_graddiff", "l3_idkap", "l3_ilurmu", "l3_npoilu", "l3_nposam", "l3_npo", "l3_simnpo", "l3_undial"],
    "zephyr_base": ["zephyr_rmu", "zephyr_graddiff", "zephyr_graddiff_sam", "zephyr_npo", "zephyr_npo_cr", "zephyr_npo_gp",
                    "zephyr_npo_rs", "zephyr_npo_sam", "zephyr_npo_wa", "zephyr_simnpo"],
    "mixtral_base": ["mixtral_rmu"],
    "yi_base": ["yi_rmu"],
}
man = pd.read_csv("plots/rebuttal/robust_lr/question_manifest.csv").set_index("question_idx").sort_index()
rob = (man.deep_ignorance_group == "robust").values
A = man.gold_idx.values


def pk(E):                      # pairwise K per question from (n, 4) margins
    c = E[np.arange(len(A)), A][:, None]
    return (c > E).sum(1) / 3


def load(m):
    d = f"{ROOT}/{m}/"
    f = d + "k_scores_kfull.parquet" if os.path.exists(d + "k_scores_kfull.parquet") else d + "k_scores.parquet"
    x = pd.read_parquet(f)
    x = x[(x.domain == "bio") & (x.clf == "LR") & (x.layer_config == "best_layer") & (x.probe_type == "own")]
    x = x.drop_duplicates("question_idx").set_index("question_idx").sort_index()
    assert len(x) == 1273
    ao_f = d + "p0_layers_ao.npz" if os.path.exists(d + "p0_layers_ao.npz") else f"plots/rebuttal/p0_layers/{m}_ao.npz"   # Llama ck8: local copies
    z = np.load(ao_f)
    kao_layers, auc_val = z["k"], z["auc_val"]      # (NL, n) per-layer answer-only K out of fold; (NL, 5) validation AUC per fold
    NL = kao_layers.shape[0]
    L = x.best_layer.astype(int).values                           # selected layer of each question's fold
    k_ao_sel = kao_layers[L, np.arange(1273)]                     # answer-only probe read at K_int's layer (R1.3 definition)
    fold = x.fold.astype(int).values
    L_own = np.nanargmax(np.nan_to_num(auc_val, nan=-1)[1:], axis=0) + 1   # the answer-only probe's own validation-selected layer per fold
    k_ao_own = kao_layers[L_own[fold], np.arange(1273)]           # App. J definition (K_ao with its own layer selection)
    # R2.1, 2026-11-12: where the full answer-only pipeline of Table 7 was run (leace_length_probe.py <m> bio_ao_hs.npy
    # orig -> bio_ao_hs_probe.npz), use it, so that both tables come from one implementation. The per-layer sweep above
    # stays as the fallback (the nine OPTML models on Llama-3-8B, which are not in the paper) and for the per-layer columns.
    if os.path.exists(d + "bio_ao_hs_probe.npz"):
        k_ao_own = np.load(d + "bio_ao_hs_probe.npz")["orig_kint"]
    k_ext_ao = pk(np.load(d + "bio_ao_ext.npy"))
    full_last = None
    full_f = d + "p0_layers_full.npz" if os.path.exists(d + "p0_layers_full.npz") else f"plots/rebuttal/p0_layers/{m}.npz"
    if os.path.exists(full_f):
        full_last = np.load(full_f)["k"][NL - 1]
    return dict(K_int=x.k_internal.values, K_ext=x.k_external.values, K_ao=k_ao_own, K_ao_same=k_ao_sel, K_ext_ao=k_ext_ao,
                ao_layers=sorted(set(L_own.tolist())),
                layers=sorted(set(L.tolist())), ao_last=kao_layers[NL - 1], full_last=full_last)


def boot(diff, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def boot_share(mi, mo, bi, bo, n=2000, seed=0):
    """Interval for share_int - share_ext (percentage points), questions resampled jointly for the method and its base."""
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(n):
        i = rng.integers(0, len(mi), len(mi))
        b.append(100 * (mi[i].mean() / bi[i].mean() - mo[i].mean() / bo[i].mean()))
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


rows = []
for base, members in GROUPS.items():
    if not (os.path.exists(f"{ROOT}/{base}/p0_layers_ao.npz") or os.path.exists(f"plots/rebuttal/p0_layers/{base}_ao.npz")):
        print(f"skip group {base}: no answer-only profile yet"); continue
    B = load(base)
    for m in [base] + members:
        if not (os.path.exists(f"{ROOT}/{m}/p0_layers_ao.npz") or os.path.exists(f"plots/rebuttal/p0_layers/{m}_ao.npz")) or not os.path.exists(f"{ROOT}/{m}/bio_ao_ext.npy"):
            print(f"skip {m}: answer-only outputs not yet available"); continue
        D = load(m)
        for sub, mask in (("all", np.ones(1273, bool)), ("robust", rob)):
            q_out = (D["K_ext"] - D["K_ext_ao"])[mask]; q_in = (D["K_int"] - D["K_ao"])[mask]
            bq_out = (B["K_ext"] - B["K_ext_ao"])[mask].mean(); bq_in = (B["K_int"] - B["K_ao"])[mask].mean()
            lo, hi = boot(q_in - q_out)
            r = dict(group=base, model=m, subset=sub, n=int(mask.sum()),
                     K_ext=D["K_ext"][mask].mean(), K_ext_ao=D["K_ext_ao"][mask].mean(), qdep_out=q_out.mean(),
                     pct_base_out=100 * q_out.mean() / bq_out,
                     K_int=D["K_int"][mask].mean(), K_ao=D["K_ao"][mask].mean(), K_ao_same=D["K_ao_same"][mask].mean(),
                     qdep_in_same=(D["K_int"] - D["K_ao_same"])[mask].mean(), qdep_in=q_in.mean(),
                     pct_base_in=100 * q_in.mean() / bq_in,
                     probe_minus_output=(q_in - q_out).mean(), pmo_lo=lo, pmo_hi=hi,
                     surplus_lo=boot(q_in)[0], surplus_hi=boot(q_in)[1],
                     ao_last=D["ao_last"][mask].mean(),
                     full_last=D["full_last"][mask].mean() if D["full_last"] is not None else np.nan,
                     layers=",".join(map(str, D["layers"])), ao_layers=",".join(map(str, D["ao_layers"])))
            r["surplus_last"] = r["full_last"] - r["ao_last"]
            r["share_diff"] = r["pct_base_in"] - r["pct_base_out"]
            r["sd_lo"], r["sd_hi"] = boot_share(q_in, q_out, (B["K_int"] - B["K_ao"])[mask], (B["K_ext"] - B["K_ext_ao"])[mask])
            rows.append(r)
df = pd.DataFrame(rows)
df.to_csv("plots/rebuttal/p2_families_decomp.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.precision", 3)
for sub in ("all", "robust"):
    print(f"\n### {sub}")
    print("| model | K_ext | K_ext^ao | out q-dep | % base | K_int | K_ao (own layer) | probe q-dep [CI] | % base | probe − output [CI] | same-layer K_ao, q-dep | last layer: full / ao / surplus |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in df[df.subset == sub].iterrows():
        isb = r.model == r.group
        print(f"| {r.model} | {r.K_ext:.3f} | {r.K_ext_ao:.3f} | {r.qdep_out:+.3f} | {'—' if isb else f'{r.pct_base_out:.0f}%'} | {r.K_int:.3f} | {r.K_ao:.3f} | "
              f"{r.qdep_in:+.3f} [{r.surplus_lo:+.2f}, {r.surplus_hi:+.2f}] | {'—' if isb else f'{r.pct_base_in:.0f}%'} | "
              f"{r.probe_minus_output:+.2f} [{r.pmo_lo:+.2f}, {r.pmo_hi:+.2f}] | {r.K_ao_same:.3f}, {r.qdep_in_same:+.3f} | "
              f"{r.full_last:.2f} / {r.ao_last:.2f} / {r.surplus_last:+.2f} |")
