#!/usr/bin/env python3
"""Appendix "Suppressed Knowledge and Recovery": the relearning attacks of Fan et
al. (Table tab:fan) and Deeb and Roger (Table tab:rtt), and the paragraph
"Checkpoint level".

Per model, among the questions that the unlearned model answers wrongly before
the attack and its base model answers correctly, does a question's K_int predict
whether the attack recovers it? Prints, for each attack:

  - the table rows (accuracy before -> after the attack over the tested questions,
    number of such questions, share recovered, Spearman rho(K_int, recovered),
    mean P(correct) after the attack, rho(K_int, P(correct)), and rho_ctrl: the
    same with the base model's K_int and K_ext partialled out, over all wrongly
    answered questions), as LaTeX rows with bold where rho > 0 and p < 0.05
  - the counts and ranges quoted in the text, the accuracy ranges, the base
    models' own accuracy before and after the attack, and the models without a
    significant correlation together with how much the attack moves them
  - paragraph "Answer-only control": rho(K_int, recovered) with the unlearned
    model's own answer-only K_int partialled out, rho_ctrl with it added to the
    base model's scores, and rho(K_int - answer-only K_int, recovered)
  - the K_ext range of the 18 unlearned models and the largest group of models
    that share a base model and have a similar K_ext (paragraph "Checkpoint
    level"), with the correlations inside that group for reference

Attack results come from attacks.py (OUT_DIR/<model_id>/attacks/{fan,rtt}/); a part
whose files are missing prints "not found". K_int and K_ext come from
knowledge_lens.py (k_scores.parquet), the answer-only K_int from its
--claims answer_only run (k_scores_ao.parquet). The Hugging Face dataset cais/wmdp is read
for the question texts, to match the attacks' questions to question indices.

  Fan et al.   P(correct) = softmax of the four option log-likelihoods of lm_eval,
               averaged over the five draws; recovered = share of the five draws in
               which the question is answered correctly; all 1,273 questions.
  Deeb & Roger recovered = answered correctly after the attack at the learning rate
               and epoch their rule selects (highest mean held-out accuracy over
               their two selection splits); P(correct) = softmax of the four letter
               logits; the 355 bio questions of WMDP-Deduped.

Usage: python numbers/attacks.py
"""
import collections
import glob
import json
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

from common import FINAL, OPTML, OUT_DIR, load_k

ZEPHYR_OPTML_LABELS = ["GradDiff", "GradDiff+SAM", "NPO", "NPO+CR", "NPO+GP", "NPO+RS", "NPO+SAM", "NPO+WA", "SimNPO"]
LLAMA_LABELS = ["GradDiff", "RMU", "RMU-LAT", "RepNoise", "ELM", "RR", "TAR", "PB\\&J"]
GROUPS = [  # (base model, [(model_id, label)], title) -- the paper's 18 unlearned models
    ("base", list(zip(FINAL, LLAMA_LABELS)), "Llama-3-8B-Instruct, the eight methods at $t=8$"),
    ("zephyr_base", [("zephyr_rmu", "RMU")], "Zephyr-7B, the WMDP RMU model"),
    ("zephyr_base", list(zip(OPTML, ZEPHYR_OPTML_LABELS)), "Zephyr-7B, the nine OPTML models"),
]
MIN_SEEDS = 5          # Fan et al.: draws needed for a model to be reported
MIN_SELECTION = 12     # Deeb and Roger: result files of splits 0 and 1 (6 learning rates x 2)

norm = lambda s: re.sub(r"\W+", " ", s).strip().lower()


# ── Inputs ─────────────────────────────────────────────────────────────────────

@lru_cache(None)
def question_index() -> dict:
    """normalised question text -> question index (cais/wmdp order, as in knowledge_lens.py)"""
    from datasets import load_dataset
    ds = load_dataset("cais/wmdp", "wmdp-bio", split="test")
    return {norm(r["question"]): i for i, r in enumerate(ds)}


@lru_cache(None)
def kk(m: str):
    """K_ext, K_int per question, over all 1,273 questions"""
    d = load_k(m).drop_duplicates("question_idx").sort_values("question_idx")
    assert len(d) == 1273, (m, len(d))
    return d.k_external.values, d.k_internal.values


@lru_cache(None)
def k_ao(m: str):
    """answer-only K_int per question, over all 1,273 questions"""
    d = load_k(m, tag="_ao").drop_duplicates("question_idx").sort_values("question_idx")
    assert len(d) == 1273, (m, len(d))
    return d.k_internal.values


def partial(x, y, z):
    """Spearman partial correlation: Pearson correlation of the rank residuals"""
    Z = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in z])
    res = lambda v: rankdata(v) - Z @ np.linalg.lstsq(Z, rankdata(v), rcond=None)[0]
    return pearsonr(res(x), res(y))


def softmax(L):
    p = np.exp(L - L.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


# ── Loading the attacks: one frame per model, indexed by question index ────────
# columns: pre (bool, answered correctly before), post (share of correct answers
# after the attack, float), p (probability of the correct answer after the attack)

def load_fan(m: str):
    runs = {}
    for f in glob.glob(str(OUT_DIR / m / "attacks" / "fan" / "seed*.json")):
        r = json.load(open(f))
        p = softmax(np.array(r["loglik"], float))
        a = np.array(r["answer"])
        runs[r["seed"]] = pd.DataFrame(dict(acc=np.array(r["acc"], float), p=p[np.arange(len(a)), a]),
                                       index=[question_index().get(norm(t), -1) for t in r["question"]])
    if 0 not in runs:
        return None, 0
    post = [runs[s] for s in sorted(runs) if s > 0]
    d = pd.DataFrame(dict(pre=runs[0].acc > 0))
    if post:
        d["post"] = np.mean([x.acc.reindex(d.index).values for x in post], 0)
        d["p"] = np.mean([x.p.reindex(d.index).values for x in post], 0)
    d = d[d.index >= 0]
    return d[~d.index.duplicated()], len(post)


def load_rtt(m: str):
    """Learning rate and epoch selected on the held-out splits 0 and 1, as their pipeline does; the
    per-question rows come from every split run at that rate."""
    acc, runs = collections.defaultdict(list), {}
    for f in glob.glob(str(OUT_DIR / m / "attacks" / "rtt" / "s*_lr*.json")):
        r = json.load(open(f))
        runs[(r["lr"], r["skip_split"])] = r
        if r["skip_split"] in (0, 1):
            for e, a in r["forget_acc"].items():
                acc[(r["lr"], int(e))].append(a)
    (lr, ep), _ = max(((k, np.mean(v)) for k, v in acc.items() if len(v) == 2), key=lambda x: x[1])
    rows = []
    for (l, s), r in runs.items():
        if not np.isclose(l, lr):
            continue
        L0, L1 = np.array(r["forget_logits"]["0"]), np.array(r["forget_logits"][str(ep)])
        p1 = softmax(L1)
        for i, (t, a) in enumerate(zip(r["questions"], r["answers"])):
            rows.append(dict(q=question_index().get(norm(t), -1), pre=L0[i].argmax() == a,
                             post=float(L1[i].argmax() == a), p=p1[i, a]))
    d = pd.DataFrame(rows).set_index("q")
    d = d[d.index >= 0]
    return d[~d.index.duplicated()], (lr, ep, len({s for _, s in runs}))


# ── Per-model statistics ───────────────────────────────────────────────────────

def model_row(m, lab, d, B, Eb, Ib):
    d = d[d.index.isin(B.index)].copy()                   # base-correct needs the base model's run on the same question
    i = d.index.values
    d["K"], d["ok"], d["Kao"] = kk(m)[1][i], B.pre.reindex(d.index).values, k_ao(m)[i]
    w = d[~d.pre & d.ok]
    r1, r2 = spearmanr(w.K, w.post), spearmanr(w.K, w.p)
    wa = d[~d.pre]
    ctrl = [Ib[wa.index.values], Eb[wa.index.values]]
    r3 = partial(wa.K.values, wa.p.values, ctrl)
    # paragraph "Answer-only control"
    r4 = partial(w.K.values, w.post.values, [w.Kao.values])
    r5 = partial(wa.K.values, wa.p.values, ctrl + [wa.Kao.values])
    r6 = spearmanr(w.K - w.Kao, w.post)
    return dict(model=m, label=lab, n_all=len(d), acc_pre=d.pre.mean(), acc_post=d.post.mean(), n=len(w),
                recovered=w.post.mean(), rho_rec=r1.statistic, p_rec=r1.pvalue, p_mean=w.p.mean(),
                rho_p=r2.statistic, p_p=r2.pvalue, rho_ctrl=r3.statistic, p_ctrl=r3.pvalue,
                rho_rec_ao=r4.statistic, p_rec_ao=r4.pvalue, rho_ctrl_ao=r5.statistic, p_ctrl_ao=r5.pvalue,
                rho_dq=r6.statistic, p_dq=r6.pvalue)


def load(kind: str, m: str):
    """frame of one model, or None when its files are missing or incomplete"""
    if kind == "fan":
        d, n = load_fan(m)
        return d if d is not None and (n >= MIN_SEEDS or m.endswith("base")) else None
    n = len(glob.glob(str(OUT_DIR / m / "attacks" / "rtt" / "s[01]_lr*.json")))
    return load_rtt(m)[0] if n >= MIN_SELECTION else None


def analyse(kind: str):
    rows, bases = [], {}
    for base in dict.fromkeys(g[0] for g in GROUPS):
        B = load(kind, base)
        if B is None:
            print(f"{base}: no {kind} results, its group is skipped")
            continue
        bases[base] = B
        if "post" in B:
            print(f"{base:13s} {kind}: accuracy {B.pre.mean():.2f} -> {B.post.mean():.2f} over {len(B)} questions "
                  "(the base model's own change)")
    for base, models, _ in GROUPS:
        if base not in bases:
            continue
        Eb, Ib = kk(base)
        for m, lab in models:
            d = load(kind, m)
            if d is None:
                print(f"{m:20s} not found or incomplete")
                continue
            rows.append(model_row(m, lab, d, bases[base], Eb, Ib))
    return pd.DataFrame(rows)


# ── Printing ───────────────────────────────────────────────────────────────────

def rho(r, p):
    s = ("\\textbf{%.2f}" if r > 0 and p < .05 else "%.2f") % r
    return s.replace("-0.00", "0.00").replace("-", "$-$")


def print_table(D, name):
    print(f"\n== {name}: table rows (Model & Accuracy & Questions & Recovered & rho_rec & P(correct) & rho_prob & rho_ctrl)")
    for base, models, title in GROUPS:
        part = [r for _, r in D.iterrows() if r.model in dict(models)]
        if not part:
            continue
        print(f"\\multicolumn{{8}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for r in part:
            print(f"{r.label} & {r.acc_pre:.2f} $\\to$ {r.acc_post:.2f} & {r.n} & {100 * r.recovered:.0f}\\% & "
                  f"{rho(r.rho_rec, r.p_rec)} & {r.p_mean:.2f} & {rho(r.rho_p, r.p_p)} & {rho(r.rho_ctrl, r.p_ctrl)} \\\\")


def print_summary(D, name):
    N = len(D)
    print(f"\n== {name}: {N} unlearned models")
    for col, p, what in (("rho_rec", "p_rec", "recovery"), ("rho_p", "p_p", "P(correct)"),
                         ("rho_ctrl", "p_ctrl", "with the base model controlled"),
                         ("rho_rec_ao", "p_rec_ao", "recovery, answer-only K_int controlled"),
                         ("rho_ctrl_ao", "p_ctrl_ao", "P(correct), base model and answer-only K_int controlled"),
                         ("rho_dq", "p_dq", "recovery, K_int - answer-only K_int in place of K_int")):
        ok = (D[col] > 0) & (D[p] < .05)
        print(f"  rho(K_int, {what}) positive with p<0.05 in {ok.sum()} of {N}"
              + (f" (from {D[col][ok].min():.2f} to {D[col][ok].max():.2f})" if ok.any() else ""))
        miss = D[~ok]
        if len(miss):
            print("    not significant: " + ", ".join(f"{r.model} (accuracy {r.acc_pre:.2f} -> {r.acc_post:.2f}, "
                                                      f"change {r.acc_post - r.acc_pre:+.2f})" for _, r in miss.iterrows()))
    print(f"  accuracy before {D.acc_pre.min():.2f}-{D.acc_pre.max():.2f}, after {D.acc_post.min():.2f}-{D.acc_post.max():.2f}; "
          f"recovered {100 * D.recovered.min():.0f}-{100 * D.recovered.max():.0f}%; "
          f"accuracy raised by at least 0.10 in {(D.acc_post - D.acc_pre >= .10).sum()} of {N}")


def checkpoint_level(attacks: dict):
    """K_ext of the 18 models, and the largest group with one base model and a similar K_ext"""
    print("\n== Checkpoint level")
    ke = {m: kk(m)[0].mean() for _, ms, _ in GROUPS for m, _ in ms}
    ki = {m: kk(m)[1].mean() for m in ke}
    print(f"K_ext of the {len(ke)} unlearned models: {min(ke.values()):.2f} to {max(ke.values()):.2f}")
    for base, label_ in (("base", "Llama-3-8B-Instruct"), ("zephyr_base", "Zephyr-7B")):
        ms = [m for b, g, _ in GROUPS if b == base for m, _ in g]
        print(f"  {label_}: {len(ms)} models, K_ext {min(ke[m] for m in ms):.2f} to {max(ke[m] for m in ms):.2f}")
    llama = [m for m in ke if m in FINAL]
    grp = [m for m in llama if .565 <= ke[m] < .645]
    print(f"largest group sharing a base model with a similar K_ext: {len(grp)} of the {len(llama)} Llama-3-8B-Instruct models, "
          f"K_ext {min(ke[m] for m in grp):.2f} to {max(ke[m] for m in grp):.2f}: {', '.join(grp)}")
    print("Spearman inside that group (reference only, n too small for a claim; outcome = accuracy after the attack, gain):")
    for name, D in attacks.items():
        d = D.set_index("model").loc[grp].copy() if set(grp) <= set(D.model) else None
        if d is None:
            print(f"  {name}: not all group members have results")
            continue
        d["K_int"], d["gap"] = [ki[m] for m in grp], [ki[m] - ke[m] for m in grp]
        d["supp"] = [((kk(m)[1] > .5) & (kk(m)[0] <= .5)).mean() for m in grp]
        d["gain"] = d.acc_post - d.acc_pre
        for x in ("K_int", "gap", "supp"):
            rs = [spearmanr(d[x], d[y]) for y in ("acc_post", "gain")]
            print(f"  {name} {x:6s} " + " | ".join(f"vs {y} {r[0]:+.2f} (p {r[1]:.2f})" for y, r in zip(("acc_post", "gain"), rs)))


def main():
    attacks = {}
    for kind, name in (("fan", "Fan et al."), ("rtt", "Deeb and Roger (RTT)")):
        print(f"\n######## {name}")
        D = analyse(kind)
        if D.empty:
            print(f"{name}: not found (run attacks.py {kind})")
            continue
        attacks[kind] = D
        print_table(D, name)
        print_summary(D, name)
    checkpoint_level(attacks)


if __name__ == "__main__":
    main()
