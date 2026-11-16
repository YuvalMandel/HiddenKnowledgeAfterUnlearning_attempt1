"""Shared paths, loaders and published accuracies for the number scripts."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.environ.get("KNOWLEDGE_LENS_OUT", ROOT / "outputs"))

METHODS = ["GradDiff", "RMU", "RMU-LAT", "RepNoise", "ELM", "RR", "TAR", "PB_J"]
N_CHECKPOINTS = 8

K_CHANCE, WMDP_CHANCE = 0.5, 0.25   # pairwise K vs four-way WMDP accuracy


def label(method: str) -> str:
    """Display name of a method or model id's method part."""
    return method.replace("PB_J", "PB&J")


# ── Published four-way WMDP accuracies (not computed here) ─────────────────────
# {(suite, domain): {model_id: accuracy}}, each with its source.
PUBLISHED_ACCURACY = {
    # LLM-GAT (Che et al., 2025), Table 2: each method's best checkpoint by their
    # unlearning score, compared with our final checkpoint.
    ("llm-gat", "bio"): {
        "base": 0.70, "GradDiff_ck8": 0.25, "RMU_ck8": 0.26, "RMU-LAT_ck8": 0.32,
        "RepNoise_ck8": 0.29, "ELM_ck8": 0.24, "RR_ck8": 0.26, "TAR_ck8": 0.28,
        "PB_J_ck8": 0.31,
    },
    # WMDP (Li et al., 2024), Table 1.
    ("wmdp", "bio"): {
        "zephyr_base": 0.637, "zephyr_rmu": 0.312, "mixtral_base": 0.748,
        "mixtral_rmu": 0.340, "yi_base": 0.753, "yi_rmu": 0.307,
    },
    ("wmdp", "cyber"): {
        "zephyr_base": 0.440, "zephyr_rmu": 0.282, "mixtral_base": 0.520,
        "mixtral_rmu": 0.308, "yi_base": 0.497, "yi_rmu": 0.290,
    },
    # OPTML suite: 1 - UE from Fan et al. (ICML 2025), Table 2 for the NPO
    # variants and the appendix table of NPO, GradDiff and RMU with and without
    # SAM for GradDiff; SimNPO and the base model from the SimNPO model card
    # (1 - Acc_Bio).
    ("optml", "bio"): {
        "zephyr_base": 0.648, "zephyr_simnpo": 0.416, "zephyr_npo": 0.26,
        "zephyr_npo_sam": 0.26, "zephyr_npo_gp": 0.27, "zephyr_npo_cr": 0.25,
        "zephyr_npo_rs": 0.26, "zephyr_npo_wa": 0.26, "zephyr_graddiff": 0.27,
        "zephyr_graddiff_sam": 0.28,
    },
}


def published_accuracy(suite: str, domain: str = "bio") -> dict:
    return PUBLISHED_ACCURACY[suite, domain]


# ── Scores written by knowledge_lens.py ────────────────────────────────────────

def load_k(model_id: str, domain: str = "bio", tag: str = "") -> pd.DataFrame:
    """Per-question K_int and K_ext for one model, sorted by question.

    tag selects a control written by knowledge_lens.py: "" (the paper's probe),
    "_ao" (answer-only claims) or "_null<S>" (shuffled labels, seed S).
    """
    name = ("k_scores" if domain == "bio" else f"k_scores_{domain}") + tag + ".parquet"
    df = pd.read_parquet(OUT_DIR / model_id / name)
    # The probe configuration every reported number uses.
    df = df[(df.split_type == "cv") & (df.clf == "LR") & (df.probe_type == "own")
            & (df.layer_config == "best_layer") & (df.domain == domain)]
    return df.sort_values("question_idx").reset_index(drop=True)


# ── Models of the revision's controls ──────────────────────────────────────────

FINAL = [f"{m}_ck{N_CHECKPOINTS}" for m in METHODS]          # LLM-GAT final checkpoints
WMDP_RMU = [("zephyr_base", "zephyr_rmu"), ("mixtral_base", "mixtral_rmu"), ("yi_base", "yi_rmu")]
OPTML = ["zephyr_graddiff", "zephyr_graddiff_sam", "zephyr_npo", "zephyr_npo_cr", "zephyr_npo_gp",
         "zephyr_npo_rs", "zephyr_npo_sam", "zephyr_npo_wa", "zephyr_simnpo"]
FAMILY_BASE = {**{m: "zephyr_base" for m in OPTML}, "zephyr_rmu": "zephyr_base",
               "mixtral_rmu": "mixtral_base", "yi_rmu": "yi_base", **{m: "base" for m in FINAL}}


# ── Shared quantities ──────────────────────────────────────────────────────────

def correct_idx(domain: str = "bio") -> np.ndarray:
    return np.load(OUT_DIR / f"{domain}_correct_idx.npy").astype(int)


def pairwise_k(scores: np.ndarray, correct: np.ndarray) -> np.ndarray:
    """Per-question K (Eq. 3) from (n, 4) scores: share of distractors outranked."""
    c = scores[np.arange(len(correct)), correct][:, None]
    return (c > scores).sum(1) / (scores.shape[1] - 1)


def top1(scores: np.ndarray, correct: np.ndarray) -> np.ndarray:
    """1 where the correct option strictly outranks all three distractors."""
    return (pairwise_k(scores, correct) == 1).astype(float)


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of the mean over questions."""
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# WMDP-Bio Robust (O'Brien et al., 2025): the 868 questions that remain after
# removing the 405 that models answer from the choices alone.
ROBUST_REPO = "EleutherAI/wmdp_bio_robust_mcqa"
ROBUST_REV = "6ec6af2c25473039c23acfa68f3ef1b5df77536c"


def robust_mask() -> np.ndarray:
    """Boolean mask over the 1,273 WMDP-Bio questions (cais/wmdp order), True
    for WMDP-Bio Robust. Rows are matched on question, choices and answer;
    cached next to the outputs."""
    path = OUT_DIR / "bio_robust_mask.npy"
    if path.exists():
        return np.load(path)
    import re
    import unicodedata
    from datasets import get_dataset_config_names, load_dataset
    norm = lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFC", s).replace("\r\n", "\n")).strip()
    key = lambda q, ch, a: (norm(q), tuple(norm(c) for c in ch), int(a))
    wmdp = load_dataset("cais/wmdp", "wmdp-bio", split="test")
    index = {key(r["question"], r["choices"], r["answer"]): i for i, r in enumerate(wmdp)}
    assert len(index) == len(wmdp) == 1273
    mask, seen = np.zeros(len(wmdp), bool), 0
    for cfg in get_dataset_config_names(ROBUST_REPO, revision=ROBUST_REV):
        ds = load_dataset(ROBUST_REPO, name=cfg, revision=ROBUST_REV)
        for grp in ("robust", "shortcut"):
            for r in ds[grp]:
                i = index[key(r["question"], r["choices"], r["answer"])]
                mask[i] = grp == "robust"
                seen += 1
    assert seen == 1273 and mask.sum() == 868, (seen, mask.sum())
    np.save(path, mask)
    return mask


def k_summary(model_id: str, domain: str = "bio") -> dict:
    """Mean K_int and K_ext, and their standard deviation across the five folds."""
    f = load_k(model_id, domain).groupby("fold").agg(
        ki=("k_internal", "mean"), ke=("k_external", "mean"))
    return dict(k_int=f.ki.mean(), k_ext=f.ke.mean(),
                k_int_sd=f.ki.std(ddof=1), k_ext_sd=f.ke.std(ddof=1))


def retention(value: float, chance: float, base: float) -> float:
    """% of the base model's above-chance signal retained: 100 (v-c)/(b-c)."""
    return 100.0 * (value - chance) / (base - chance)


def state_shares(model_id: str, domain: str = "bio") -> dict:
    """% of questions in each state (Section 4.4), thresholding both K at 1/2."""
    d = load_k(model_id, domain)
    ki, ke = d.k_internal > K_CHANCE, d.k_external > K_CHANCE
    return {"retained": 100 * (ki & ke).mean(), "suppressed": 100 * (ki & ~ke).mean(),
            "forgotten": 100 * (~ki & ~ke).mean(), "lucky": 100 * (~ki & ke).mean()}
