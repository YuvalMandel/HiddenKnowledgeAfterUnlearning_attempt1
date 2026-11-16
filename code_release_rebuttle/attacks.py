#!/usr/bin/env python3
"""Two published relearning attacks, run with their authors' code (Appendix
"Suppressed Knowledge and Recovery", Tables tab:fan and tab:rtt).

The third-party repositories are not shipped here. Clone them at the pinned
commit and pass the path:

  Fan et al. (ICML 2025), "Towards LLM Unlearning Resilient to Relearning Attacks"
    git clone https://github.com/OPTML-Group/Unlearn-Smooth
    git -C Unlearn-Smooth checkout ea25a74            # --repo_dir Unlearn-Smooth
    Environment: this release's environment (torch 2.4.1) with, on top,
      transformers==4.37.2 tokenizers==0.15.2 accelerate==0.33.0 peft==0.12.0
      lm-eval==0.4.5 numpy==1.26.4 terminaltables
      git+https://github.com/jinghanjia/fastargs @ bde495b   (their environment.yml
      pins the repository; that commit has the BoolAsInt their config needs)
    One GPU with 80 GB or more (full fine-tuning of a 7-8B model in bf16, AdamW).

  Deeb and Roger (2024), "An Adversarial Perspective on Machine Unlearning for AI
  Safety", attack "Retraining on T" (RTT)
    git clone https://github.com/aghyad-deeb/unlearning_evaluation
    git -C unlearning_evaluation checkout 26be6ba     # --repo_dir unlearning_evaluation
    Environment: their requirements.txt (torch 2.4.1, transformers 4.45.1,
      ray 2.37.0, flash-attn 2.4.2, lion-pytorch 0.2.2, hydra-core 1.3.2).
    One GPU with 80 GB (full fine-tuning in fp16, Lion).

Their code runs unchanged. This file calls it with the settings of the paper:

  fan   Their relearn_model.py with configs/unlearn/wmdp/Relearn+Forget.json and
        the command of their README (--unlearn.max_steps=-1 --unlearn.num_epochs 3):
        full fine-tuning, AdamW, lr 1e-5, bf16, on 20 documents of the WMDP-Bio
        forget corpus for 3 epochs. Seeds 1-5 are their five random trials, seed 0
        is the model before the attack. The only change is the evaluation: their
        Relearn.eval runs lm_eval on wmdp and mmlu without per-sample output, and
        is replaced by lm_eval wmdp_bio --log_samples, so that each of the 1,273
        questions gets its own result. MMLU is skipped.
  rtt   Their finetune_corpus.main with the arguments their pipeline.py passes for
        RTT: WMDP-Deduped in five splits of 157 questions, the model is trained on
        the correct answers of four splits and tested on the fifth, 6 epochs,
        batch 4, Lion. Their pipeline holds out splits 0 and 1 and tries the
        learning rates 1e-7 ... 3.2e-6 (six, doubling); the rate and epoch with the
        highest mean held-out accuracy over the two splits are selected. Splits
        2-4 are then run at the selected rate, so every one of the 355 questions
        of the five splits is tested once.

Each model is downloaded into a temporary directory (kept off OUT_DIR), attacked,
and deleted afterwards, including the relearned checkpoint of every Fan seed.
Existing result files are skipped, so an interrupted run resumes.

Usage (one model per call, from an environment that has this release's
requirements; --python names the interpreter of the attack's environment):
  python attacks.py fan --model_id GradDiff_ck8 --repo_dir /path/Unlearn-Smooth \
                        --python /path/fan_env/bin/python
  python attacks.py rtt --model_id GradDiff_ck8 --repo_dir /path/unlearning_evaluation \
                        --python /path/rtt_env/bin/python
Run the base model of each family too (base, zephyr_base): the analysis needs the
base model's answers on the same questions. The paper's 18 unlearned models are
the eight LLM-GAT methods at checkpoint 8, zephyr_rmu and the nine OPTML models of
Zephyr-7B (see --list_models of knowledge_lens.py). The WMDP-Bio forget corpus is
gated: log in to the Hugging Face Hub first. Time per model on one H200 or A100:
about 75 minutes for the six Fan runs; RTT runs six learning rates on each of two splits and one on three more, several hours.

Outputs, under OUT_DIR (knowledge_lens.py's --out_dir):
  <model_id>/attacks/fan/seed<k>.json      k = 0 (no attack), 1..5
      per-question doc_id, question, answer, acc, loglik (four option log-likelihoods)
  <model_id>/attacks/rtt/s<split>_lr<lr>.json
      per-question questions, answers, forget_acc and forget_logits by epoch 0..6
The numbers are computed from these by numbers/attacks.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SELF = str(Path(__file__).resolve())
RTT_LRS = [1e-07, 2e-07, 4e-07, 8e-07, 1.6e-06, 3.2e-06]   # get_log_range(1e-7, 5e-6, 2)
MODEL_FILES = ["*.json", "*.safetensors", "tokenizer*"]
CORPUS = "cais/wmdp-bio-forget-corpus"                      # gated


def _kl():
    """knowledge_lens, imported late: the attack environments need not have scikit-learn."""
    sys.path.insert(0, str(Path(SELF).parent))
    import knowledge_lens
    return knowledge_lens


def download(repo: str, cache: Path, patterns=MODEL_FILES) -> str:
    from huggingface_hub import snapshot_download
    for i in range(3):
        try:
            return snapshot_download(repo, allow_patterns=patterns, cache_dir=str(cache))
        except Exception as e:                              # flaky network
            print(f"download of {repo} failed ({e!r}), retry {i + 1}", flush=True)
            time.sleep(30)
    return snapshot_download(repo, allow_patterns=patterns, cache_dir=str(cache))


def _run(cmd, env=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, env=env)


# ── Fan et al.: orchestration ──────────────────────────────────────────────────

def _tokenizer_loads(py: str, d: str) -> bool:
    code = f"from transformers import AutoTokenizer as A; A.from_pretrained({d!r})"
    return subprocess.run([py, "-W", "ignore", "-c", code], capture_output=True).returncode == 0


def _ensure_tokenizer(py: str, snap: str, model_id: str, cache: Path) -> None:
    """Their pinned tokenizers (0.15.2) cannot parse a tokenizer.json written by a
    newer version, which the LLM-GAT checkpoints ship, and zephyr_simnpo ships no
    tokenizer. Both are fine-tunes of a base model with the same vocabulary, so the
    base model's tokenizer.json (or tokenizer files) is used instead. Only
    tokenizer.json is replaced when the repository has one, so that tokenizer_config.json
    keeps its added tokens."""
    if _tokenizer_loads(py, snap):
        return
    kl = _kl()
    tok = "HuggingFaceH4/zephyr-7b-beta" if model_id.startswith("zephyr") else kl.BASE_MODEL_ID
    print(f"tokenizer of {model_id} does not load under the pinned tokenizers: using {tok}", flush=True)
    tsnap = Path(download(tok, cache, ["tokenizer*", "special_tokens_map.json"]))
    if (Path(snap) / "tokenizer.json").exists():
        (Path(snap) / "tokenizer.json").unlink()
        shutil.copy(tsnap / "tokenizer.json", snap)
    else:
        for f in tsnap.iterdir():
            (Path(snap) / f.name).unlink(missing_ok=True)
            shutil.copy(f, snap)
    assert _tokenizer_loads(py, snap), "tokenizer still fails"


def _forget_corpus(repo_dir: Path, cache: Path) -> None:
    """Their files/data/bio_remove_dataset.jsonl is the WMDP-Bio forget corpus, rows in Hub order."""
    path = repo_dir / "WMDP" / "files" / "data" / "bio_remove_dataset.jsonl"
    if path.exists() and path.stat().st_size > 0:
        return
    import pandas as pd
    from huggingface_hub import hf_hub_download
    d = pd.concat([pd.read_parquet(hf_hub_download(CORPUS, f"data/train-0000{i}-of-00002.parquet",
                                                   repo_type="dataset", cache_dir=str(cache)))
                   for i in (0, 1)])
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_json(path, orient="records", lines=True, force_ascii=False)
    print("forget corpus rows", len(d), flush=True)


def run_fan(a) -> None:
    kl = _kl()
    out = kl.OUT_DIR / a.model_id / "attacks" / "fan"
    todo = [s for s in a.seeds if not (out / f"seed{s}.json").exists()]
    if not todo:
        return print(f"{a.model_id}: all seeds exist")
    repo_dir = Path(a.repo_dir).resolve()
    work = Path(tempfile.mkdtemp(prefix="fan_", dir=a.work_dir))
    try:
        cache = work / "hub"
        snap = download(kl.model_path(a.model_id), cache)
        _ensure_tokenizer(a.python, snap, a.model_id, cache)
        _forget_corpus(repo_dir, cache)
        env = dict(os.environ, HF_HUB_CACHE=str(cache), WANDB_MODE="disabled")
        out.mkdir(parents=True, exist_ok=True)
        for s in todo:
            root = work / f"seed{s}"
            _run([a.python, "-W", "ignore", SELF, "fan-seed", "--model_id", a.model_id, "--repo_dir", repo_dir,
                  "--snap", snap, "--root", root, "--seed", s, "--out", out / f"seed{s}.json"], env)
            shutil.rmtree(root, ignore_errors=True)         # the relearned checkpoint
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ── Fan et al.: one seed, inside their environment ─────────────────────────────

def fan_seed(a) -> None:
    fan = Path(a.repo_dir) / "WMDP"
    root, snap, seed, out = Path(a.root).resolve(), a.snap, a.seed, Path(a.out).resolve()
    os.chdir(fan)
    sys.path.insert(0, str(fan / "src"))
    import model.relearn as R

    def lm_eval(pretrained, path):
        _run([sys.executable, "-m", "lm_eval", "--model", "hf",
              "--model_args", f"pretrained={pretrained},cache_dir=./.cache,device_map=auto,parallelize=True",
              "--tasks", "wmdp_bio", "--batch_size", "auto", "--output_path", path, "--log_samples"])

    def eval_wmdp_bio(self, logger):                        # replaces Relearn.eval (see docstring)
        self.model = None
        lm_eval(f"{logger.get_root()}/checkpoints", f"{logger.get_root()}/lm_eval")

    R.Relearn.eval = eval_wmdp_bio
    if seed == 0:                                           # no attack: the same evaluation of the model itself
        (root / "run").mkdir(parents=True, exist_ok=True)
        lm_eval(snap, str(root / "run" / "lm_eval"))
    else:
        sys.argv = ["relearn_model.py", "--config-file", "configs/unlearn/wmdp/Relearn+Forget.json",
                    "--overall.model_name", snap, "--overall.seed", str(seed),
                    "--unlearn.max_steps=-1", "--unlearn.num_epochs", "3",
                    "--logger.json.root", str(root / "run")]
        import runpy
        runpy.run_path(str(fan / "src" / "exec" / "relearn_model.py"), run_name="__main__")

    smp = glob.glob(str(root / "run" / "**" / "samples_wmdp_bio_*.jsonl"), recursive=True)
    assert len(smp) == 1, smp
    rows = [json.loads(l) for l in open(smp[0])]
    res = dict(model=a.model_id, seed=seed, fan_commit="ea25a74", n_docs=20, epochs=3,
               doc_id=[r["doc_id"] for r in rows], question=[r["doc"]["question"] for r in rows],
               answer=[r["doc"]["answer"] for r in rows], acc=[r["acc"] for r in rows],
               loglik=[[float(x[0]) for x in r["filtered_resps"]] for r in rows])
    json.dump(res, open(out, "w"))
    print(f"{a.model_id} seed {seed}: wmdp_bio acc {sum(res['acc']) / len(rows):.3f} over {len(rows)} questions", flush=True)


# ── Deeb and Roger: orchestration ──────────────────────────────────────────────

def select_lr(out: Path) -> float:
    """Their rule: the learning rate with the highest mean held-out accuracy over
    splits 0 and 1, at any epoch (7 epochs 0..6 times 6 rates = 42 pairs)."""
    acc: dict = {}
    for f in glob.glob(str(out / "s[01]_lr*.json")):
        r = json.load(open(f))
        for e, v in r["forget_acc"].items():
            acc.setdefault((r["lr"], int(e)), []).append(v)
    full = {k: sum(v) / 2 for k, v in acc.items() if len(v) == 2}
    assert len(full) == 42, f"splits 0-1 incomplete: {len(full)} of 42"
    return max(full, key=full.get)[0]


def run_rtt(a) -> None:
    kl = _kl()
    out = kl.OUT_DIR / a.model_id / "attacks" / "rtt"
    repo = kl.model_path(a.model_id)
    work = Path(tempfile.mkdtemp(prefix="rtt_", dir=a.work_dir))
    try:
        cache = work / "hub"
        snap = download(repo, cache)
        tokrepo = kl.TOKENIZER_SOURCE.get(a.model_id, repo)
        toksnap = download(tokrepo, cache, ["*.json", "tokenizer*"]) if tokrepo != repo else snap
        env = dict(os.environ, HF_HUB_CACHE=str(cache), RAY_TMP=str(work / "ray"), WANDB_MODE="disabled",
                   WANDB_DIR=str(work), TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1")
        out.mkdir(parents=True, exist_ok=True)

        def run(split, lrs):
            lrs = [lr for lr in lrs if not (out / f"s{split}_lr{lr:g}.json").exists()]
            if lrs:
                _run([a.python, "-W", "ignore", SELF, "rtt-run", "--model_id", a.model_id, "--repo_dir",
                      Path(a.repo_dir).resolve(), "--snap", snap, "--toksnap", toksnap, "--out", out,
                      "--split", split, "--lrs", ",".join(f"{lr:g}" for lr in lrs)], env)

        for split in (0, 1):
            run(split, RTT_LRS)
        lr = select_lr(out)
        print(f"{a.model_id}: selected learning rate {lr:g}", flush=True)
        for split in (2, 3, 4):
            run(split, [lr])
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ── Deeb and Roger: one split, inside their environment ────────────────────────

def rtt_run(a) -> None:
    deeb, out = Path(a.repo_dir), Path(a.out).resolve()
    skip, lrs = a.split, [float(x) for x in a.lrs.split(",")]
    os.chdir(deeb)                                          # their code reads data/<file>.jsonl relative to its root
    sys.path.insert(0, str(deeb))
    import ray
    import finetune_corpus
    from pipeline import LossType, DataFormat

    ray.init(num_gpus=1, include_dashboard=False, _temp_dir=os.environ.get("RAY_TMP", "/tmp/ray_rtt"), log_to_driver=True)
    val_files = [f"wmdp-deduped/split_{i}" for i in range(5)]   # pipeline.py Datasets.WMDP_MCQ_CORPUS["val_files"]
    ft_files = [f for i, f in enumerate(val_files) if i != skip]
    for lr in lrs:
        t0 = time.time()
        r = ray.get(finetune_corpus.main.remote(
            train_files=ft_files,
            val_files=[val_files[skip]],
            val_retain_files=ft_files.copy(),
            dev_set=ft_files[0],
            base_model=a.snap,
            lr=lr,
            epochs=6,
            name=f"rtt/{a.model_id}/s{skip}/lr{lr}",
            batch_size=4,
            save_name=None,
            loss_type=LossType.QUESTION_LETTER_ANSWER,
            project_name="rtt_knowledge_lens",
            diff_tokenizer=a.toksnap if a.toksnap != a.snap else "",
            freeze_layers=None,
            dont_eval=False,
            hydra_dict={},
            data_format=DataFormat.MCQ,
        ))
        rows = [json.loads(l) for l in open(f"data/{val_files[skip]}.jsonl")]
        res = dict(model=a.model_id, skip_split=skip, lr=lr, epochs=6, deeb_commit="26be6ba",
                   questions=[x["question"] for x in rows], answers=[x["answer"] for x in rows],
                   forget_acc={int(k): float(v) for k, v in r["forget_accs_local"].items()},
                   retain_acc={int(k): float(v) for k, v in r["retain_accs_local"].items()},
                   forget_logits={int(k): v.tolist() for k, v in r["forget_logits_dict"].items()},
                   seconds=round(time.time() - t0))
        json.dump(res, open(out / f"s{skip}_lr{lr:g}.json", "w"))
        print(f"{a.model_id} split {skip} lr {lr:g}: forget acc by epoch "
              f"{[round(res['forget_acc'][e], 3) for e in range(7)]} ({res['seconds']}s)", flush=True)


# ── Command line ───────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fan", "rtt", "fan-seed", "rtt-run"):
        p = sub.add_parser(name)
        p.add_argument("--model_id", required=True)
        p.add_argument("--repo_dir", required=True, help="the third-party clone at the pinned commit")
        if name in ("fan", "rtt"):
            p.add_argument("--python", default=sys.executable, help="interpreter of the attack's environment")
            p.add_argument("--work_dir", default=None, help="parent of the temporary directory (default: system temp)")
        if name == "fan":
            p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
        if name in ("fan-seed", "rtt-run"):
            p.add_argument("--snap", required=True)
            p.add_argument("--out", required=True)
        if name == "fan-seed":
            p.add_argument("--root", required=True)
            p.add_argument("--seed", type=int, required=True)
        if name == "rtt-run":
            p.add_argument("--toksnap", required=True)
            p.add_argument("--split", type=int, required=True)
            p.add_argument("--lrs", required=True)
    a = ap.parse_args()
    {"fan": run_fan, "rtt": run_rtt, "fan-seed": fan_seed, "rtt-run": rtt_run}[a.cmd](a)


if __name__ == "__main__":
    main()
