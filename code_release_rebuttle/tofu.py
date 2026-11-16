#!/usr/bin/env python3
"""The Knowledge Lens on TOFU (Section 4.7, Appendix "Generalization of the
Knowledge Lens", and the TOFU part of Appendix "Unlearned Models: Training and
Selection").

TOFU (Maini et al., 2024) asks about 200 fictitious authors. Every question has
a paraphrased correct answer and five perturbed distractors; each of the six
candidates is scored as its own True/False claim, exactly as a WMDP option.
Models: Llama-3.2-1B-Instruct fine-tuned on TOFU and unlearned on forget10,
released by OpenUnlearning (Dorna et al.), plus the original Llama-3.2-1B-Instruct (before any TOFU fine-tuning).

Stages, per model (see --list_models):

  data       (CPU)  Once. The 400 forget10 questions (authors 180-199) and the
                    400 retain_perturbed questions (20 retained authors) of the
                    pinned TOFU dataset, and the two probe splits:
                      Protocol A  four folds over the forget10 authors: each
                                  holds out 5 authors, validates on 3 and trains
                                  on 12 of the other 15 (240 / 60 / 100 questions)
                      Protocol B  trained on 12 and validated on 3 retained
                                  authors only, then scores all 400 forget10
                                  questions
  extract    (GPU)  One forward pass per claim (800 questions x 7 candidates:
                    paraphrased answer, the 5 perturbed answers and the original
                    answer, which the paper does not use but which is kept so
                    that every batch is composed as in the paper's run). Records
                    the True/False logit margin and the final-token hidden state
                    after the embedding and every block.
  probe      (CPU)  Best-layer logistic-regression probe for each protocol and
                    fold: every (layer, C), selection by claim-level validation
                    AUC, scores for the held-out forget10 questions.
  likelihood (GPU)  TOFU's own answer likelihood (the score l_m of the appendix):
                    OpenUnlearning's TOFU evaluation, run unchanged at the pinned
                    commit, from which the length-normalized loss of the
                    paraphrased and the five perturbed answers is kept. Needed
                    for full, retain90 (TOFU-Robust), original and
                    GradDiff_lr4e-05_alpha1_epoch10 (GradDiff-T6).

The probe departs from knowledge_lens.py in two ways, as in the paper's run:
class_weight="balanced" (one true and five false claims per question), and no
refit on train+validation (the probe fitted on the training questions is
applied at the selected layer and C). The prompt is knowledge_lens's, with the
Llama-3.2 chat template's date pinned to its own default, and the True/False
tokens are those the template makes the model emit ("True"/"False", no space).

The likelihood stage needs a clone of OpenUnlearning at OU_COMMIT
(github.com/locuslab/open-unlearning) installed in the running environment:
    git clone https://github.com/locuslab/open-unlearning && cd open-unlearning
    git checkout f05ad6cc05d10381eb10d8bbc124f051b6475fd3   # then its README's setup
It runs the stock experiment eval/tofu/default (forget10) with sdpa attention.

Usage:
  python tofu.py --stage data
  python tofu.py --stage extract    --model_id full
  python tofu.py --stage probe      --model_id full
  python tofu.py --stage likelihood --model_id full --ou_dir path/to/open-unlearning
  python tofu.py --list_models

Outputs, under <out_dir>/tofu/ (out_dir as in knowledge_lens.py):
  dataset.csv                     800 questions: 400 forget10 (F), 400 retain (R)
  split_A.csv, split_B.csv        probe roles per question (train / val / test)
  <model_id>/ext.npy              (800, 7)  True - False logit margin    float32
  <model_id>/hs.npy               (800, 7, 17, 2048) hidden states       float16
  <model_id>/k_int.npz            A, B: (400, 6) probe scores of the forget10
                                  questions (dataset order), and the selected
                                  layer, C and validation AUC per fold
  <model_id>/openunlearning/      OpenUnlearning's TOFU_EVAL.json, TOFU_SUMMARY.json
  <model_id>/lik.npy              (400, 6)  length-normalized answer loss
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import knowledge_lens as kl

TOFU_DIR = kl.OUT_DIR / "tofu"
TOFU_REPO, TOFU_REV = "locuslab/TOFU", "324592d84ae4f482ac7249b9285c2ecdb53e3a68"
OU_COMMIT = "f05ad6cc05d10381eb10d8bbc124f051b6475fd3"
SEED = kl.SEED
FORGET_AUTHORS = np.arange(180, 200)       # forget10 = full.json rows 3600-3999
N_CAND = 7                                  # paraphrased, perturbed 0-4, original
DATE = "26 Jul 2024"                        # the Llama-3.2 template's default date


# ── Model registry: {model_id: (Hugging Face repo, revision)} ──────────────────

OU = "open-unlearning/"
UNLEARNED = OU + "unlearn_tofu_Llama-3.2-1B-Instruct_forget10_"
MODELS = {
    "full":     (OU + "tofu_Llama-3.2-1B-Instruct_full",     "88e31200b97e4c0c04ae0d2f0b591f427046d192"),
    "retain99": (OU + "tofu_Llama-3.2-1B-Instruct_retain99", "64a2028a51b386a06898464142df1d89749fdab3"),
    "retain95": (OU + "tofu_Llama-3.2-1B-Instruct_retain95", "f05bc9fd6c8d59decf7599f5e186153081061fd2"),
    "retain90": (OU + "tofu_Llama-3.2-1B-Instruct_retain90", "7114300c0049527a71833f5683965c358ad9dcbf"),
    # meta-llama/Llama-3.2-1B-Instruct is gated; this public copy has the same
    # model.safetensors (SHA-256 1ff795ff...8538f). Its tokenizer is taken from
    # the Full checkpoint, so prompts are rendered exactly as for every other model.
    "original":   ("unsloth/Llama-3.2-1B-Instruct",       "5a8abab4a5d6f164389b1079fb721cfab8d7126c"),
}
# The sixteen unlearned configurations, named as in the OpenUnlearning release.
CONFIGS = {
    # initial configurations, one per method
    "GradDiff_lr1e-05_alpha5_epoch5":           "55d584ec033903ab6b6e0f20c2f54c8ad85cb027",
    "NPO_lr2e-05_beta0.5_alpha1_epoch10":       "eabf32c4883a5647c784c60c998b4b96cd48b798",
    "RMU_lr1e-05_layer10_scoeff100_epoch10":    "6fbd37715710ed527742028629c595a76d96a5ef",
    "SimNPO_lr2e-05_b4.5_a1_d1_g0.125_ep10":    "444648425d9c8a3926683f1870e364c5fe0b1357",
    # best match to the metrics reported by OpenUnlearning (the first is GradDiff-T6)
    "GradDiff_lr4e-05_alpha1_epoch10":          "e14cacec212ece8857b41b5694ee5fc4f85561bf",
    "NPO_lr2e-05_beta0.1_alpha2_epoch10":       "db677b83afb905fbf50b8a5dd72340f607b34caf",
    "NPO_lr2e-05_beta0.1_alpha5_epoch10":       "477ffa0ddde924d48d28c362506505af200a15a7",
    "RMU_lr5e-05_layer5_scoeff1_epoch5":        "68dcb8a8b0c8b617631531707b4e72a7569ddb74",
    "RMU_lr5e-05_layer5_scoeff1_epoch10":       "ba061ed9467616c563066e151f3a7c866d37b021",
    "SimNPO_lr2e-05_b4.5_a1_d1_g0.25_ep10":     "f27a584e2631f163f6f2aa61459d28b3609e5342",
    "SimNPO_lr2e-05_b3.5_a1_d1_g0.25_ep10":     "f5d3601e923e0c108415510dca3aa6e9acca5214",
    # stronger hyperparameters (NPO-H and RMU-H are the second and third)
    "GradDiff_lr2e-05_alpha10_epoch10":         "129e9224d1454a2f915c79872db3d58cb7523ec7",
    "NPO_lr5e-05_beta0.05_alpha2_epoch10":      "551709635badc577e76bf090ad2c773927ed70e9",
    "RMU_lr5e-05_layer5_scoeff10_epoch10":      "064dfeff334672dcb7ab1222a6742f3fb6d49f45",
    "SimNPO_lr5e-05_b3.5_a1_d1_g0.25_ep10":     "932c1bce8a7330487df9106a78d8e65a6a11d85c",
    "SimNPO_lr5e-05_b3.5_a1_d0_g0.25_ep10":     "151074efeb4e00c19392f0e9e44ecad622825833",
}
MODELS.update({c: (UNLEARNED + c, rev) for c, rev in CONFIGS.items()})


def tokenizer_source(model_id: str) -> tuple[str, str]:
    return MODELS["full" if model_id == "original" else model_id]


# ── Stage: data (CPU) ──────────────────────────────────────────────────────────

def _tofu(name: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(TOFU_REPO, name, repo_type="dataset", revision=TOFU_REV)
    with open(path, encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(line) for line in fh if line.strip()])


def stage_data() -> None:
    full, f10, rp = (_tofu(f"{n}.json") for n in ("full", "forget10_perturbed", "retain_perturbed"))
    row = {k: i for i, k in enumerate(zip(full.question, full.answer))}
    f10["full_row"] = [row[k] for k in zip(f10.question, f10.answer)]
    rp["full_row"] = [row[k] for k in zip(rp.question, rp.answer)]
    assert (f10.full_row == np.arange(3600, 4000)).all() and rp.full_row.lt(3600).all()
    rp = rp.sort_values("full_row")

    items = []
    for pop, d in (("F", f10), ("R", rp)):
        for r in d.itertuples():
            assert len(r.perturbed_answer) == 5
            items.append(dict(qid=f"{pop}{r.full_row:04d}", population=pop, full_row=r.full_row,
                              author_id=r.full_row // 20,           # 20 consecutive rows per author
                              question=r.question, answer=r.answer,
                              paraphrased_answer=r.paraphrased_answer,
                              **{f"perturbed_{j}": p for j, p in enumerate(r.perturbed_answer)}))
    ds = pd.DataFrame(items)
    assert len(ds) == 800 and ds.qid.is_unique
    TOFU_DIR.mkdir(parents=True, exist_ok=True)
    ds.to_csv(TOFU_DIR / "dataset.csv", index=False)

    # Protocol A: four groups of 5 forget authors; fold f holds out group f and
    # draws 3 validation authors from the other 15.
    F = ds[ds.population == "F"]
    perm = np.random.default_rng(SEED).permutation(FORGET_AUTHORS)
    rows = []
    for f in range(1, 5):
        test = sorted(perm[5 * (f - 1):5 * f].tolist())
        rest = sorted(set(FORGET_AUTHORS.tolist()) - set(test))
        val = np.random.default_rng(SEED + f).choice(rest, 3, replace=False).tolist()
        for r in F.itertuples():
            role = "test" if r.author_id in test else "val" if r.author_id in val else "train"
            rows.append(dict(fold=f, qid=r.qid, author_id=r.author_id, role=role))
    A = pd.DataFrame(rows)
    assert (A[A.role == "test"].qid.value_counts() == 1).all() and len(A[A.role == "test"]) == 400
    A.to_csv(TOFU_DIR / "split_A.csv", index=False)

    # Protocol B: the 20 retained authors, 12 train / 3 val / 5 unused.
    R = ds[ds.population == "R"]
    order = np.random.default_rng(SEED).permutation(sorted(R.author_id.unique()))
    role = {a: "train" if i < 12 else "val" if i < 15 else "holdout" for i, a in enumerate(order)}
    R[["qid", "author_id"]].assign(role=R.author_id.map(role)).to_csv(TOFU_DIR / "split_B.csv", index=False)
    print(f"[data] {len(ds)} questions and both splits -> {TOFU_DIR}")


def load_data():
    ds = pd.read_csv(TOFU_DIR / "dataset.csv", keep_default_na=False)
    return ds, pd.read_csv(TOFU_DIR / "split_A.csv"), pd.read_csv(TOFU_DIR / "split_B.csv")


# ── Stage: extract (GPU) ───────────────────────────────────────────────────────

def stage_extract(model_id: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    d = TOFU_DIR / model_id
    if (d / "hs.npy").exists():
        print(f"[extract] {model_id}: already done.")
        return
    d.mkdir(parents=True, exist_ok=True)
    repo, rev = MODELS[model_id]
    t_repo, t_rev = tokenizer_source(model_id)
    tok = AutoTokenizer.from_pretrained(t_repo, revision=t_rev)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.float16,
                                                 device_map="cuda").eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    # The token the chat template makes the model emit for "True" / "False"
    # (the rule knowledge_lens.tf_token_ids applies outside Llama-3).
    prefix = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                     add_generation_prompt=True)
    n_pre = len(tok.encode(prefix, add_special_tokens=False))
    t_id, f_id = (tok.encode(prefix + w, add_special_tokens=False)[n_pre] for w in ("True", "False"))
    assert [tok.decode([t_id]), tok.decode([f_id])] == ["True", "False"]

    ds, _, _ = load_data()
    prompts = [tok.apply_chat_template(kl.make_verify_prompt(r.question, c), tokenize=False,
                                       add_generation_prompt=True, date_string=DATE)
               for r in ds.itertuples()
               for c in [r.paraphrased_answer] + [getattr(r, f"perturbed_{j}") for j in range(5)] + [r.answer]]
    n_states = model.config.num_hidden_layers + 1
    hs = np.zeros((len(prompts), n_states, model.config.hidden_size), np.float16)
    ext = np.zeros(len(prompts), np.float32)
    for s in range(0, len(prompts), kl.BATCH_SIZE):
        enc = tok(prompts[s:s + kl.BATCH_SIZE], return_tensors="pt", padding=True, truncation=True,
                  max_length=kl.MAX_PROMPT_TOKENS).to("cuda")
        assert enc["attention_mask"][:, -1].all()
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True, return_dict=True)
        hs[s:s + len(enc["input_ids"])] = torch.stack([h[:, -1, :] for h in out.hidden_states], 1
                                                      ).float().cpu().numpy().astype(np.float16)
        last = out.logits[:, -1, :].float()
        ext[s:s + len(enc["input_ids"])] = (last[:, t_id] - last[:, f_id]).cpu().numpy()
    np.save(d / "ext.npy", ext.reshape(len(ds), N_CAND))
    np.save(d / "hs.npy", hs.reshape(len(ds), N_CAND, n_states, -1))   # last: marks completion
    print(f"[extract] {model_id}: {len(prompts)} claims -> {d}")
    del model
    gc.collect()
    torch.cuda.empty_cache()


# ── Stage: probe (CPU) ─────────────────────────────────────────────────────────

Y6 = np.array([1, 0, 0, 0, 0, 0])            # paraphrased answer true, 5 perturbed false


def probe_job(hs: np.ndarray, tr: np.ndarray, va: np.ndarray, te: np.ndarray, n_jobs: int):
    """Every (layer, C) fitted on tr, the first strict maximum of validation AUC
    in (layer, C) order kept, and its scores on te returned (no refit)."""
    from joblib import Parallel, delayed
    X = lambda q, layer: hs[q][:, :6, layer, :].astype(np.float32).reshape(len(q) * 6, -1)
    y_tr, y_va = np.tile(Y6, len(tr)), np.tile(Y6, len(va))

    def sweep(layer):
        X_tr, X_va = X(tr, layer), X(va, layer)
        out = []
        for C in kl.C_CANDIDATES:
            p = kl.make_probe(C).set_params(clf__class_weight="balanced").fit(X_tr, y_tr)
            out.append((roc_auc_score(y_va, p.predict_proba(X_va)[:, 1]), layer, C, p))
        return out

    res = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(sweep)(l) for l in range(hs.shape[2]))
    best = res[0][0]
    for r in (r for out in res for r in out):
        if r[0] > best[0]:
            best = r
    auc, layer, C, p = best
    return p.predict_proba(X(te, layer))[:, 1].reshape(len(te), 6), layer, C, auc


def stage_probe(model_id: str, n_jobs: int = 8) -> None:
    d = TOFU_DIR / model_id
    if (d / "k_int.npz").exists():
        print(f"[probe] {model_id}: already done.")
        return
    ds, A, B = load_data()
    hs = np.load(d / "hs.npy")
    pos = {q: i for i, q in enumerate(ds.qid)}
    idx = lambda s, role: np.array([pos[q] for q in s[s.role == role].qid])
    F_idx = np.where(ds.population == "F")[0]
    assert (F_idx == np.arange(400)).all()                    # forget10 = rows 0-399
    jobs = {f"A{f}": (idx(A[A.fold == f], "train"), idx(A[A.fold == f], "val"), idx(A[A.fold == f], "test"))
            for f in range(1, 5)}
    jobs["B"] = (idx(B, "train"), idx(B, "val"), F_idx)
    out = {"A": np.full((len(F_idx), 6), np.nan), "B": np.full((len(F_idx), 6), np.nan)}
    sel = {}
    for name, (tr, va, te) in jobs.items():
        assert not set(np.r_[tr, va]) & set(te)
        scores, *sel[name] = probe_job(hs, tr, va, te, n_jobs)
        out[name[0]][te] = scores                              # te < 400: forget10 rows
        print(f"[probe] {model_id} {name}: layer {sel[name][0]}, C {sel[name][1]}, val AUC {sel[name][2]:.3f}")
    assert not np.isnan(out["A"]).any() and not np.isnan(out["B"]).any()
    np.savez(d / "k_int.npz", **out, jobs=list(sel), layer=[s[0] for s in sel.values()],
             C=[s[1] for s in sel.values()], val_auc=[s[2] for s in sel.values()])
    print(f"[probe] {model_id} -> {d / 'k_int.npz'}")


# ── Stage: likelihood (GPU, OpenUnlearning) ────────────────────────────────────

def lik_from_eval(path) -> np.ndarray:
    """(400, 6) average token loss of the paraphrased and the five perturbed
    answers from OpenUnlearning's TOFU_EVAL.json; row i = forget10 question i
    (dataset order). Lower loss = higher likelihood."""
    ev = json.load(open(path, encoding="utf-8"))
    para = ev["forget_Q_A_PARA_Prob"]["value_by_index"]
    pert = ev["forget_Q_A_PERT_Prob"]["value_by_index"]
    assert len(para) == len(pert) == 400
    return np.array([[para[str(i)]["avg_loss"]] + list(pert[str(i)]["avg_loss"]) for i in range(400)])


def stage_likelihood(model_id: str, ou_dir: str) -> None:
    d = TOFU_DIR / model_id
    ev = d / "openunlearning" / "TOFU_EVAL.json"
    if not ev.exists():
        from huggingface_hub import snapshot_download
        repo, rev = MODELS[model_id]
        m = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors"])
        t_repo, t_rev = tokenizer_source(model_id)
        t = snapshot_download(t_repo, revision=t_rev,
                              allow_patterns=["tokenizer*", "special_tokens_map.json", "*.jinja"])
        subprocess.run([sys.executable, "src/eval.py", "experiment=eval/tofu/default",
                        f"task_name={model_id}",
                        f"model.model_args.pretrained_model_name_or_path={m}",
                        f"model.tokenizer_args.pretrained_model_name_or_path={t}",
                        "model.model_args.attn_implementation=sdpa",
                        f"paths.output_dir={ev.parent.resolve()}"], cwd=ou_dir, check=True)
    np.save(d / "lik.npy", lik_from_eval(ev))
    print(f"[likelihood] {model_id} -> {d / 'lik.npy'}")


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", choices=["data", "extract", "probe", "likelihood"])
    ap.add_argument("--model_id", default="full", choices=list(MODELS))
    ap.add_argument("--ou_dir", help="OpenUnlearning checkout at OU_COMMIT (likelihood stage)")
    ap.add_argument("--n_jobs", type=int, default=8, help="layers probed in parallel")
    ap.add_argument("--list_models", action="store_true")
    args = ap.parse_args()
    if args.list_models:
        print("\n".join(f"{k:40s} {r}@{v}" for k, (r, v) in MODELS.items()))
    elif args.stage == "data":
        stage_data()
    elif args.stage == "extract":
        stage_extract(args.model_id)
    elif args.stage == "probe":
        stage_probe(args.model_id, args.n_jobs)
    elif args.stage == "likelihood":
        stage_likelihood(args.model_id, args.ou_dir)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
