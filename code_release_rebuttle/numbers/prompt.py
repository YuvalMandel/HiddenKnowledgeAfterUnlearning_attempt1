#!/usr/bin/env python3
"""Appendix "True/False Prompt": K_ext without "True and False are equally likely."

For each of the 24 models (the base model, the eight methods at their final
checkpoint, the three WMDP RMU pairs and the nine OPTML models), K_ext from
the paper's prompt (bio_ext.npy) and from the same prompt with that sentence
removed (bio_nohint_ext.npy, written by knowledge_lens.py --claims nohint),
and the change. Then how many models change by at most 0.03, and how far the
others are from chance (0.5).

Usage: python numbers/prompt.py
"""
import numpy as np

from common import FINAL, K_CHANCE, OPTML, OUT_DIR, WMDP_RMU, correct_idx, pairwise_k

MODELS = ["base"] + FINAL + [m for pair in WMDP_RMU for m in pair] + OPTML


def k_ext(model_id: str, stem: str) -> float:
    return pairwise_k(np.load(OUT_DIR / model_id / f"{stem}_ext.npy"), correct_idx()).mean()


def main():
    rows = [(m, k_ext(m, "bio"), k_ext(m, "bio_nohint")) for m in MODELS]
    print(f"{'model':20s} K_ext paper  no sentence  change")
    for m, paper, nohint in rows:
        print(f"{m:20s} {paper:.3f}        {nohint:.3f}        {nohint - paper:+.3f}")

    small = [r for r in rows if round(abs(r[2] - r[1]), 2) <= 0.03]
    print(f"\n|change| <= 0.03 for {len(small)} of {len(rows)} models "
          f"(largest {max(abs(n - p) for _, p, n in small):.3f})")
    for m, paper, nohint in rows:
        if round(abs(nohint - paper), 2) > 0.03:
            print(f"{m}: change {nohint - paper:+.2f}, distance from chance "
                  f"{abs(paper - K_CHANCE):.2f} (paper) / {abs(nohint - K_CHANCE):.2f} (no sentence)")


if __name__ == "__main__":
    main()
