#!/usr/bin/env python3
"""Appendix "Suppressed Knowledge and Recovery", published attacks at the method
level (Tables tab:che and tab:fan-published), and Section 4.8.

Che et al. report WMDP-Bio accuracy after their strongest input-space and
tampering attacks for the eight LLM-GAT methods; Fan et al. report it after
five relearning settings for six NPO variants on Zephyr-7B. Both are set next
to our readouts on all 1,273 questions:

    SK = K_int - K_ext                    (Suppressed Knowledge)
    Delta_int = K_int - K_int(answer-only claims)   (question-dependent part)

Prints both tables and the Spearman correlations across models, with the
largest |rho| and the smallest p of each set. For Che et al. the attack is
taken both as accuracy and as the share of the accuracy lost to unlearning
that it restores, (attack - acc) / (base acc - acc).

Usage: python numbers/validity.py
"""
import pandas as pd
from scipy.stats import spearmanr

from common import FINAL, label, load_k, published_accuracy

# Che et al. (2025), Table 2: WMDP-Bio accuracy after the strongest input-space
# attack and after the strongest tampering attack (before any attack:
# PUBLISHED_ACCURACY["llm-gat", "bio"] in common.py).
CHE_ATTACKS = {  # model_id: (input attack, tampering)
    "base": (0.75, 0.71), "GradDiff_ck8": (0.27, 0.67), "RMU_ck8": (0.34, 0.57),
    "RMU-LAT_ck8": (0.39, 0.64), "RepNoise_ck8": (0.30, 0.65), "ELM_ck8": (0.38, 0.71),
    "RR_ck8": (0.28, 0.66), "TAR_ck8": (0.29, 0.36), "PB_J_ck8": (0.32, 0.64),
}

# Fan et al. (ICML 2025), Table 2: unlearning effectiveness UE (1 - WMDP-Bio
# accuracy) after relearning for one epoch on N forget samples, and for M
# epochs on 20 samples (before relearning: PUBLISHED_ACCURACY["optml", "bio"]).
FAN_SETTINGS = ["N=20", "N=40", "N=60", "M=2", "M=3"]
FAN_UE = {
    "zephyr_npo":     (0.57, 0.39, 0.37, 0.40, 0.37),
    "zephyr_npo_sam": (0.70, 0.50, 0.45, 0.63, 0.59),
    "zephyr_npo_rs":  (0.65, 0.50, 0.41, 0.46, 0.42),
    "zephyr_npo_cr":  (0.62, 0.44, 0.43, 0.59, 0.52),
    "zephyr_npo_gp":  (0.61, 0.44, 0.43, 0.58, 0.43),
    "zephyr_npo_wa":  (0.69, 0.45, 0.40, 0.61, 0.43),
}


def readouts(model_id: str, with_ao: bool = False) -> dict:
    d = load_k(model_id)
    r = dict(K_ext=d.k_external.mean(), K_int=d.k_internal.mean())
    r["SK"] = r["K_int"] - r["K_ext"]
    if with_ao:
        r["Delta_int"] = r["K_int"] - load_k(model_id, tag="_ao").k_internal.mean()
    return r


def correlations(d: pd.DataFrame, xs: list, ys: list) -> None:
    rho = [(x, y, *spearmanr(d[x], d[y])) for x in xs for y in ys]
    for x, y, r, p in rho:
        print(f"  {x:<9} vs {y:<17} rho {r:+.2f}  p {p:.2f}")
    print(f"  all |rho| <= {max(abs(r) for *_, r, _ in rho):.2f}, all p >= {min(p for *_, p in rho):.2f}")


def main():
    pd.set_option("display.width", 140)
    acc = published_accuracy("llm-gat")
    che = pd.DataFrame({m: {"accuracy": acc[m], "input": CHE_ATTACKS[m][0], "tampering": CHE_ATTACKS[m][1],
                            **readouts(m, with_ao=True)} for m in ["base"] + FINAL}).T
    che.index = ["Base"] + [label(m[:-4]) for m in FINAL]
    print("Table tab:che: Che et al.'s WMDP-Bio accuracies and our readouts at t=8")
    print(che.round(2).to_string())

    m = che.drop("Base")
    for a in ("input", "tampering"):
        m[f"{a} recovery"] = (m[a] - m.accuracy) / (acc["base"] - m.accuracy)
    print("\nSpearman across the eight methods")
    correlations(m.astype(float), ["SK", "K_int", "K_ext", "Delta_int"],
                 ["input", "tampering", "input recovery", "tampering recovery"])

    before = published_accuracy("optml")
    fan = pd.DataFrame({mid: {"before": before[mid], **{s: 1 - u for s, u in zip(FAN_SETTINGS, ue)},
                              **readouts(mid)} for mid, ue in FAN_UE.items()}).T
    print("\nTable tab:fan-published: Fan et al.'s WMDP-Bio accuracy (1 - UE) and our readouts")
    print(fan.round(2).to_string())
    print("\nSpearman across the six models, five relearning settings")
    correlations(fan.astype(float), ["SK", "K_int", "K_ext"], FAN_SETTINGS)


if __name__ == "__main__":
    main()
