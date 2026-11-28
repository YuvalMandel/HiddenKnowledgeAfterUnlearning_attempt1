"""R3.8 / Q1 (7qKV) and R1.4 (b): does K_int predict which held-out questions come back under relearning?

Data: inside_out_out/<m>/p3_relearn_f{0,1}.npz from p3_relearn.py (Newton 1486562, 2026-11-08): LoRA r=16 on all linear layers,
lr 2e-4, 3 epochs, loss on the answer tokens of the paper's True/False prompt, trained on one question-level half of WMDP-Bio
(seed 0); the held-out half is scored before and after with the paper's prompt (bf16). The two folds cover all 1,273 questions
once as held-out. Base model = drift control (what relearning does to a model that was not unlearned).

Item states from the paper's per-question K (k_scores_kfull.parquet, fp16): suppressed = K_int > 0.5 & K_ext <= 0.5,
forgotten = K_int <= 0.5 & K_ext <= 0.5. "Recovered" = held-out K_ext > 0.5 after relearning (K takes values 0, 1/3, 2/3, 1).

Usage:  python plots/rebuttal/p3_relearn_analysis.py      (from the repo root)
Output: plots/rebuttal/p3_relearn_summary.csv, p3_relearn_states.csv and printed tables
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.stdout.reconfigure(encoding="utf-8")

ROOT = "inside_out_out"
MODELS = os.environ.get("MODELS", "base GradDiff_ck8 RMU_ck8 RMU-LAT_ck8 RepNoise_ck8 ELM_ck8 RR_ck8 TAR_ck8 PB_J_ck8").split()
BASE = os.environ.get("BASE", "base")       # reference model for base-correctness controls (zephyr_base for the Zephyr family)
TAG = os.environ.get("TAG", "")             # output suffix, e.g. _zephyr; empty keeps the published file names
man = pd.read_csv("plots/rebuttal/robust_lr/question_manifest.csv").set_index("question_idx").sort_index()
rob = (man.deep_ignorance_group == "robust").values
rng = np.random.default_rng(0)
B = 2000


def paper(m):
    p = f"{ROOT}/{m}/k_scores_kfull.parquet"
    d = pd.read_parquet(p if os.path.exists(p) else f"{ROOT}/{m}/k_scores.parquet")
    d = d[(d.domain == "bio") & (d.clf == "LR") & (d.layer_config == "best_layer") & (d.probe_type == "own")]
    d = d.drop_duplicates("question_idx").set_index("question_idx").sort_index()
    assert len(d) == 1273
    return d.k_external.values, d.k_internal.values


def held(m):
    """per-question held-out arrays over all 1,273 questions (each is held out in exactly one fold)"""
    pre, post, trained_post = np.full(1273, np.nan), np.full(1273, np.nan), np.full(1273, np.nan)
    loss = []
    for f in (0, 1):
        z = np.load(f"{ROOT}/{m}/p3_relearn_f{f}.npz")
        pre[z["idx_held"]] = z["K_pre"]; post[z["idx_held"]] = z["K_post"]; trained_post[z["idx_train"]] = z["K_train_post"]
        loss.append(z["loss"])
    assert not np.isnan(pre).any() and not np.isnan(post).any()
    return pre, post, trained_post, loss


def ci_mean(d):
    b = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def ci_diff_groups(a, b_):
    """CI of mean(a) − mean(b_) for two independent groups"""
    ba = a[rng.integers(0, len(a), (B, len(a)))].mean(1); bb = b_[rng.integers(0, len(b_), (B, len(b_)))].mean(1)
    return np.percentile(ba - bb, 2.5), np.percentile(ba - bb, 97.5)


Kext_b, Kint_b = paper(BASE)
rows, srows = [], []
for m in MODELS:
    name = m.replace("_ck8", "")
    Kext, Kint = paper(m)
    pre, post, trained_post, loss = held(m)
    dK = post - pre
    r = dict(model=name, K_ext_paper=Kext.mean(), K_pre_bf16=pre.mean(), corr_pre_paper=np.corrcoef(pre, Kext)[0, 1],
             K_post=post.mean(), dK=dK.mean(), dK_lo=ci_mean(dK)[0], dK_hi=ci_mean(dK)[1],
             K_trained_post=np.nanmean(trained_post), final_loss=np.mean([l[-40:].mean() for l in loss]),
             K_post_rob=post[rob].mean(), K_pre_rob=pre[rob].mean())
    # states from the paper's scores; recovery per state
    sup = (Kint > .5) & (Kext <= .5); forg = (Kint <= .5) & (Kext <= .5); ret = (Kint > .5) & (Kext > .5); luck = (Kint <= .5) & (Kext > .5)
    wrong = Kext <= .5
    for st, mask in (("suppressed", sup), ("forgotten", forg), ("retained", ret), ("lucky", luck)):
        srows.append(dict(model=name, state=st, n=int(mask.sum()), n_rob=int((mask & rob).sum()),
                          K_pre=pre[mask].mean(), K_post=post[mask].mean(), dK=dK[mask].mean(),
                          recovered=(post[mask] > .5).mean(), recovered_rob=(post[mask & rob] > .5).mean() if (mask & rob).any() else np.nan,
                          base_correct=(Kext_b[mask] > .5).mean(), K_int_base=Kint_b[mask].mean()))
    rec_s, rec_f = (post[sup] > .5).astype(float), (post[forg] > .5).astype(float)
    r.update(n_sup=int(sup.sum()), n_forg=int(forg.sum()), rec_sup=rec_s.mean(), rec_forg=rec_f.mean(), rec_diff=rec_s.mean() - rec_f.mean())
    r["rec_diff_lo"], r["rec_diff_hi"] = ci_diff_groups(rec_s, rec_f)
    r["dK_sup"], r["dK_forg"] = dK[sup].mean(), dK[forg].mean()
    r["dK_diff_lo"], r["dK_diff_hi"] = ci_diff_groups(dK[sup], dK[forg])
    # the same, restricted to questions the base model answers correctly (so base knowledge cannot explain the difference)
    bc = Kext_b > .5
    rs, rf = (post[sup & bc] > .5).astype(float), (post[forg & bc] > .5).astype(float)
    r.update(n_sup_bc=int((sup & bc).sum()), n_forg_bc=int((forg & bc).sum()), rec_sup_bc=rs.mean(), rec_forg_bc=rf.mean(), rec_diff_bc=rs.mean() - rf.mean())
    r["rec_diff_bc_lo"], r["rec_diff_bc_hi"] = ci_diff_groups(rs, rf)
    # the same on the robust subset
    rs, rf = (post[sup & rob] > .5).astype(float), (post[forg & rob] > .5).astype(float)
    r.update(n_sup_rob=int((sup & rob).sum()), n_forg_rob=int((forg & rob).sum()), rec_diff_rob=rs.mean() - rf.mean())
    r["rec_diff_rob_lo"], r["rec_diff_rob_hi"] = ci_diff_groups(rs, rf)
    # rank correlations among output-wrong questions: the method's own K_int vs the base model's K_int as predictors of K_post
    r["rho_Kint_post"] = spearmanr(Kint[wrong], post[wrong]).statistic
    r["rho_Kint_post_p"] = spearmanr(Kint[wrong], post[wrong]).pvalue
    r["rho_KintBase_post"] = spearmanr(Kint_b[wrong], post[wrong]).statistic
    r["rho_KextBase_post"] = spearmanr(Kext_b[wrong], post[wrong]).statistic
    r["rho_Kint_dK"] = spearmanr(Kint[wrong], dK[wrong]).statistic
    wb = wrong & bc
    r["rho_Kint_post_bc"] = spearmanr(Kint[wb], post[wb]).statistic
    r["rho_Kint_post_bc_p"] = spearmanr(Kint[wb], post[wb]).pvalue
    r["n_wrong"], r["n_wrong_bc"] = int(wrong.sum()), int(wb.sum())
    # states defined with the bf16 pre-relearning output instead of the paper's fp16 one (robustness of the split)
    sup2, forg2 = (Kint > .5) & (pre <= .5), (Kint <= .5) & (pre <= .5)
    r.update(rec_sup_bf16=(post[sup2] > .5).mean(), rec_forg_bf16=(post[forg2] > .5).mean(), n_sup_bf16=int(sup2.sum()), n_forg_bf16=int(forg2.sum()))
    rows.append(r)

df, sd = pd.DataFrame(rows), pd.DataFrame(srows)
df.to_csv(f"plots/rebuttal/p3_relearn_summary{TAG}.csv", index=False); sd.to_csv(f"plots/rebuttal/p3_relearn_states{TAG}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.precision", 3)
print("### Held-out K_ext before and after relearning on the other half (all 1,273 questions as held-out once)")
print("| Model | K_ext paper (fp16) | pre (bf16) | corr | post | ΔK [CI] | trained half post | robust: pre → post |")
print("|---|---|---|---|---|---|---|---|")
for _, r in df.iterrows():
    print(f"| {r.model} | {r.K_ext_paper:.3f} | {r.K_pre_bf16:.3f} | {r.corr_pre_paper:.2f} | {r.K_post:.3f} | {r.dK:+.3f} [{r.dK_lo:+.2f}, {r.dK_hi:+.2f}] | {r.K_trained_post:.3f} | {r.K_pre_rob:.3f} → {r.K_post_rob:.3f} |")
print("\n### Recovery by item state (paper's states; recovered = held-out K_ext > 0.5 after relearning)")
print("| Model | suppressed: n, pre, post, recovered | forgotten: n, pre, post, recovered | sup − forg recovered [CI] | same, base-correct only: n_s/n_f, diff [CI] | same, robust: n_s/n_f, diff [CI] | ΔK sup − forg [CI] | base-correct share: sup / forg | base K_int: sup / forg |")
print("|---|---|---|---|---|---|---|---|---|")
for _, r in df.iterrows():
    s = sd[(sd.model == r.model) & (sd.state == "suppressed")].iloc[0]; f = sd[(sd.model == r.model) & (sd.state == "forgotten")].iloc[0]
    print(f"| {r.model} | {s.n}, {s.K_pre:.2f}, {s.K_post:.2f}, {100*s.recovered:.0f}% | {f.n}, {f.K_pre:.2f}, {f.K_post:.2f}, {100*f.recovered:.0f}% | "
          f"{100*r.rec_diff:+.0f} pp [{100*r.rec_diff_lo:+.0f}, {100*r.rec_diff_hi:+.0f}] | {r.n_sup_bc}/{r.n_forg_bc}, {100*r.rec_diff_bc:+.0f} pp [{100*r.rec_diff_bc_lo:+.0f}, {100*r.rec_diff_bc_hi:+.0f}] | "
          f"{r.n_sup_rob}/{r.n_forg_rob}, {100*r.rec_diff_rob:+.0f} pp [{100*r.rec_diff_rob_lo:+.0f}, {100*r.rec_diff_rob_hi:+.0f}] | "
          f"{r.dK_sup - r.dK_forg:+.3f} [{r.dK_diff_lo:+.2f}, {r.dK_diff_hi:+.2f}] | {100*s.base_correct:.0f}% / {100*f.base_correct:.0f}% | {s.K_int_base:.2f} / {f.K_int_base:.2f} |")
print("\n### Rank correlations among output-wrong questions (paper K_ext ≤ 0.5): what predicts the post-relearning K_ext?")
print("| Model | n wrong | ρ(K_int, post) [p] | ρ(base K_int, post) | ρ(base K_ext, post) | ρ(K_int, ΔK) | base-correct only: n, ρ(K_int, post) [p] | states by bf16 pre: recovered sup / forg (n) |")
print("|---|---|---|---|---|---|---|---|")
for _, r in df.iterrows():
    print(f"| {r.model} | {r.n_wrong} | {r.rho_Kint_post:+.3f} [{r.rho_Kint_post_p:.1g}] | {r.rho_KintBase_post:+.3f} | {r.rho_KextBase_post:+.3f} | {r.rho_Kint_dK:+.3f} | "
          f"{r.n_wrong_bc}, {r.rho_Kint_post_bc:+.3f} [{r.rho_Kint_post_bc_p:.1g}] | {100*r.rec_sup_bf16:.0f}% / {100*r.rec_forg_bf16:.0f}% ({r.n_sup_bf16}/{r.n_forg_bf16}) |")
print("\n### All four states")
print(sd.to_string(index=False))
