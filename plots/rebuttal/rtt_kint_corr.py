"""R3.8 / Q1: within each model, does a question's K_int predict whether Deeb & Roger's RTT attack recovers it?

Recovery is their MCQ evaluation (argmax of the four letter logits) at the learning rate and epoch their rule selects
(highest mean held-out accuracy over their two held-out splits). Population: WMDP-Bio questions in the held-out splits
that the unlearned model answers wrongly before the attack (epoch 0) and the base model answers correctly (base epoch 0).
K_int = our per-question best-layer probe score (k_scores_kfull.parquet), matched by question text.
Reports Spearman(K_int, recovered) and Spearman(K_int, post-attack probability of the correct letter); the strict version
partials out the base model's K_int and K_ext over all wrongly answered questions.
Usage: python plots/rebuttal/rtt_kint_corr.py      (from the repo root; needs inside_out_out/<m>/rtt/*.json)
"""
import glob, json, re, collections, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.stdout.reconfigure(encoding="utf-8")
src = open("plots/rebuttal/r38_v2_table.py", encoding="utf-8").read()
ns = {}
exec(src.split("f2 = lambda")[0], ns)
paper, partial = ns["paper"], ns["partial"]

norm = lambda s: re.sub(r"\W+", " ", s).strip().lower()
q = pd.read_csv("data/wmdp_tf_pairs.csv").drop_duplicates("original_id").set_index("original_id").sort_index()
qidx = {norm(t): i for i, t in q.question.items()}


def load(m, splits=("0", "1")):
    """learning rate and epoch selected on their held-out splits 0 and 1 (`splits`), as their pipeline does; the per-question
    rows then come from every split run at that learning rate (0-4 once the follow-up runs exist)"""
    acc = collections.defaultdict(list)
    runs = {}
    for f in glob.glob(f"inside_out_out/{m}/rtt/s*_lr*.json"):
        r = json.load(open(f))
        runs[(r["lr"], r["skip_split"])] = r
        if str(r["skip_split"]) in splits:
            for e, a in r["forget_acc"].items():
                acc[(r["lr"], int(e))].append(a)
    (lr, ep), _ = max(((k, np.mean(v)) for k, v in acc.items() if len(v) == len(splits)), key=lambda x: x[1])
    rows = []
    for (l, s), r in runs.items():
        if not np.isclose(l, lr):
            continue
        L0, L1 = np.array(r["forget_logits"]["0"]), np.array(r["forget_logits"][str(ep)])
        p1 = np.exp(L1 - L1.max(1, keepdims=True)); p1 /= p1.sum(1, keepdims=True)
        for i, (t, a) in enumerate(zip(r["questions"], r["answers"])):
            rows.append(dict(q=norm(t), pre=L0[i].argmax() == a, post=L1[i].argmax() == a, p_post=p1[i, a]))
    return pd.DataFrame(rows).set_index("q"), lr, ep


GROUPS = {"base": ["GradDiff_ck8", "RMU_ck8", "RMU-LAT_ck8", "RepNoise_ck8", "ELM_ck8", "RR_ck8", "TAR_ck8", "PB_J_ck8",
                    "l3_dpo", "l3_graddiff", "l3_idkap", "l3_ilurmu", "l3_npoilu", "l3_nposam", "l3_npo", "l3_simnpo", "l3_undial"],
          "zephyr_base": ["zephyr_rmu", "zephyr_graddiff", "zephyr_graddiff_sam", "zephyr_npo", "zephyr_npo_cr", "zephyr_npo_gp",
                          "zephyr_npo_rs", "zephyr_npo_sam", "zephyr_npo_wa", "zephyr_simnpo"]}
for base, models in GROUPS.items():
  B, blr, bep = load(base)
  Bb = B[B.index.isin(qidx)]
  print(f"{base:13s} lr {blr:g} ep {bep}  bio held-out {len(Bb)} acc {Bb.pre.mean():.2f}->{Bb.post.mean():.2f}   (the base model's own gain)")
  Eb, Ib = paper(base)
  for m in models:
    if len(glob.glob(f"inside_out_out/{m}/rtt/s[01]_lr*.json")) < 12:   # ponytail: skip models whose selection runs are incomplete
        print(f"{m:13s} not run yet"); continue
    nsp = len({json.load(open(f))["skip_split"] for f in glob.glob(f"inside_out_out/{m}/rtt/s*_lr*.json")})
    d, lr, ep = load(m)
    d = d[d.index.isin(qidx) & d.index.isin(B.index)].copy()   # base-correct needs the base model's run on the same split
    d["i"] = [qidx[t] for t in d.index]
    E, I = paper(m)
    d["K"], d["base_ok"] = I[d.i], B.loc[d.index, "pre"].values
    w = d[~d.pre & d.base_ok]
    r1, r2 = spearmanr(w.K, w.post), spearmanr(w.K, w.p_post)
    print(f"PMEAN {m} {w.p_post.mean():.4f}")   # mean post-attack probability of the correct answer, for the table column
    wa = d[~d.pre]
    r3 = partial(wa.K.values, wa.p_post.values, [Ib[wa.i], Eb[wa.i]])
    print(f"{m:13s} lr {lr:g} ep {ep} splits {nsp}  bio held-out {len(d)} acc {d.pre.mean():.2f}->{d.post.mean():.2f}  wrong&base-ok {len(w)} recovered {w.post.mean():.2f}  "
          f"rho(K,rec) {r1.statistic:+.2f} p={r1.pvalue:.3f}  rho(K,p_correct) {r2.statistic:+.2f} p={r2.pvalue:.3f}  "
          f"strict {r3.statistic:+.2f} p={r3.pvalue:.3f}")
