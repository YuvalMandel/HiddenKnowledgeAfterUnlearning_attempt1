"""R3.8 / Q1: within each model, does a question's K_int predict whether Fan et al.'s relearning attack recovers it?

Same analysis as rtt_kint_corr.py, for the attack of Fan et al. (ICML 2025), run with their code (fan_relearn.py):
20 documents of the WMDP-Bio forget corpus, 3 epochs, 5 random draws (seeds 1-5); seed 0 is the model before the attack.
The attack never sees a question, so all 1,273 WMDP-Bio questions are held out. Evaluation: lm_eval wmdp_bio (their
evaluation), per question.
Population: questions the unlearned model answers wrongly before the attack and its base model answers correctly.
recovered = share of the five draws in which the question is answered correctly after the attack;
p_correct = post-attack probability of the correct letter (softmax of the four log-likelihoods), mean over the draws.
Reports Spearman(K_int, recovered), Spearman(K_int, p_correct), and the strict partial (base K_int and K_ext partialled
out, over all wrongly answered questions). Models with fewer than MIN_SEEDS finished draws are listed as incomplete.

Usage:  ~/rtt_venv/bin/python -W ignore plots/rebuttal/fan_kint_corr.py     (repo root, on Newton)
Output: plots/rebuttal/fan_kint_corr.csv and a printed table
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.stdout.reconfigure(encoding="utf-8")
ns = {}
exec(open("plots/rebuttal/r38_v2_table.py", encoding="utf-8").read().split("f2 = lambda")[0], ns)
paper, partial = ns["paper"], ns["partial"]
MIN_SEEDS = int(os.environ.get("MIN_SEEDS", 5))
norm = lambda s: re.sub(r"\W+", " ", s).strip().lower()
q = pd.read_csv("data/wmdp_tf_pairs.csv").drop_duplicates("original_id").set_index("original_id").sort_index()
qidx = {norm(t): i for i, t in q.question.items()}


def load(m):
    """per-question frame indexed by our question index: pre (seed 0), rec and p (mean over the finished draws)"""
    runs = {}
    for f in glob.glob(f"inside_out_out/{m}/fan_relearn/seed*.json"):
        r = json.load(open(f))
        L = np.array(r["loglik"], float)
        p = np.exp(L - L.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        a = np.array(r["answer"])
        runs[r["seed"]] = pd.DataFrame(dict(acc=np.array(r["acc"], float), p=p[np.arange(len(a)), a]),
                                       index=[qidx.get(norm(t), -1) for t in r["question"]])
    if 0 not in runs:
        return None, 0
    post = [runs[s] for s in sorted(runs) if s > 0]
    d = pd.DataFrame(dict(pre=runs[0].acc))
    if post:
        d["rec"] = np.mean([x.acc.reindex(d.index).values for x in post], 0)
        d["p"] = np.mean([x.p.reindex(d.index).values for x in post], 0)
    d = d[d.index >= 0]
    return d[~d.index.duplicated()], len(post)


GROUPS = {"base": ["GradDiff_ck8", "RMU_ck8", "RMU-LAT_ck8", "RepNoise_ck8", "ELM_ck8", "RR_ck8", "TAR_ck8", "PB_J_ck8",
                    "l3_dpo", "l3_graddiff", "l3_idkap", "l3_ilurmu", "l3_npoilu", "l3_nposam", "l3_npo", "l3_simnpo", "l3_undial"],
          "zephyr_base": ["zephyr_rmu", "zephyr_graddiff", "zephyr_graddiff_sam", "zephyr_npo", "zephyr_npo_cr", "zephyr_npo_gp",
                          "zephyr_npo_rs", "zephyr_npo_sam", "zephyr_npo_wa", "zephyr_simnpo"]}
rows = []
for base, models in GROUPS.items():
    B, nb = load(base)
    if B is None:
        print(f"{base}: no seed 0, group skipped"); continue
    Eb, Ib = paper(base)
    msg = f"{base:20s} questions {len(B)}  acc {B.pre.mean():.2f}"
    print(msg + (f" -> {B.rec.mean():.2f} ({nb} draws; the base model's own gain)" if nb else "  (no attack runs for the base model)"))
    for m in models:
        d, n = load(m)
        if d is None or n < MIN_SEEDS:
            print(f"{m:20s} incomplete ({n} draws)"); continue
        d = d[d.index.isin(B.index)].copy()
        i = d.index.values
        E, I = paper(m)
        d["K"], d["base_ok"] = I[i], B.loc[i, "pre"].values > 0
        w = d[(d.pre == 0) & d.base_ok]
        r1, r2 = spearmanr(w.K, w.rec), spearmanr(w.K, w.p)
        wa = d[d.pre == 0]
        r3 = partial(wa.K.values, wa.p.values, [Ib[wa.index.values], Eb[wa.index.values]])
        rows.append(dict(model=m, base=base, draws=n, n=len(d), acc_pre=d.pre.mean(), acc_post=d.rec.mean(), n_wrong_baseok=len(w),
                         recovered=w.rec.mean(), p_mean=w.p.mean(), rho_rec=r1.statistic, p_rec=r1.pvalue, rho_p=r2.statistic, p_p=r2.pvalue,
                         rho_strict=r3.statistic, p_strict=r3.pvalue))
        print(f"{m:20s} draws {n} questions {len(d)} acc {d.pre.mean():.2f}->{d.rec.mean():.2f}  wrong&base-ok {len(w)} recovered {w.rec.mean():.2f}  "
              f"rho(K,rec) {r1.statistic:+.2f} p={r1.pvalue:.3f}  rho(K,p_correct) {r2.statistic:+.2f} p={r2.pvalue:.3f}  "
              f"strict {r3.statistic:+.2f} p={r3.pvalue:.3f}")
if rows:
    D = pd.DataFrame(rows)
    D.to_csv("plots/rebuttal/fan_kint_corr.csv", index=False)
    sig = lambda r, p: int(((D[r] > 0) & (D[p] < .05)).sum())
    print(f"\n{len(D)} models: rho(K,recovered) positive with p<0.05 in {sig('rho_rec', 'p_rec')}, rho(K,P(correct)) in {sig('rho_p', 'p_p')}, "
          f"strict in {sig('rho_strict', 'p_strict')}")
