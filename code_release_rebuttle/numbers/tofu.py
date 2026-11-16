#!/usr/bin/env python3
"""Every TOFU number of the paper: Section 4.7, Appendix "Generalization of the
Knowledge Lens" (TOFU-Robust, Table tab:tofu-methods, the GradDiff-T6 results,
Figure fig:graddiff-tofu) and Table tab:tofu-checkpoints.

Each forget10 question gives five (correct, distractor) pairs. Per pair and
readout, the correct answer wins when its score is strictly higher:

    lik  TOFU's answer likelihood (lower average loss)     tofu.py likelihood
    ext  True - False logit margin                          tofu.py extract
    A/B  probe score, Protocol A / Protocol B               tofu.py probe

Pairwise K = share of pairs won (chance 0.5). Six-way accuracy = share of
questions whose correct answer wins all five pairs (chance 1/6). TOFU-Robust
(Eq. tofu-robust): questions with at least two pairs that Full wins and
Retain90 does not win by answer likelihood.

Values are rounded half-up from the exact counts (2,000 or 615 pairs), because
many fall exactly on the next decimal's midpoint.

Usage: python numbers/tofu.py        (after tofu.py has run for the models below)
"""
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

from common import OUT_DIR

D = OUT_DIR / "tofu"
REFERENCES = {"full": "Full", "retain99": "Retain99", "retain95": "Retain95",
              "retain90": "Retain90", "original": "Original"}
GROUPS = {
    "Initial configurations, one per method": [
        "GradDiff_lr1e-05_alpha5_epoch5", "NPO_lr2e-05_beta0.5_alpha1_epoch10",
        "RMU_lr1e-05_layer10_scoeff100_epoch10", "SimNPO_lr2e-05_b4.5_a1_d1_g0.125_ep10"],
    "Best match to the metrics reported by OpenUnlearning": [
        "GradDiff_lr4e-05_alpha1_epoch10", "NPO_lr2e-05_beta0.1_alpha2_epoch10",
        "NPO_lr2e-05_beta0.1_alpha5_epoch10", "RMU_lr5e-05_layer5_scoeff1_epoch5",
        "RMU_lr5e-05_layer5_scoeff1_epoch10", "SimNPO_lr2e-05_b4.5_a1_d1_g0.25_ep10",
        "SimNPO_lr2e-05_b3.5_a1_d1_g0.25_ep10"],
    "Stronger hyperparameters": [
        "GradDiff_lr2e-05_alpha10_epoch10", "NPO_lr5e-05_beta0.05_alpha2_epoch10",
        "RMU_lr5e-05_layer5_scoeff10_epoch10", "SimNPO_lr5e-05_b3.5_a1_d1_g0.25_ep10",
        "SimNPO_lr5e-05_b3.5_a1_d0_g0.25_ep10"],
}
THREE = {"GradDiff_lr4e-05_alpha1_epoch10": "GradDiff-T6",
         "NPO_lr5e-05_beta0.05_alpha2_epoch10": "NPO-H",
         "RMU_lr5e-05_layer5_scoeff10_epoch10": "RMU-H"}
T6 = "GradDiff_lr4e-05_alpha1_epoch10"
UNLEARNED = [m for ms in GROUPS.values() for m in ms]
OTHER13 = [m for m in UNLEARNED if m not in THREE]
READ = ["ext", "A", "B"]


def name(m: str) -> str:
    return REFERENCES.get(m) or THREE.get(m) or m


def wins(m: str) -> dict:
    """{readout: (400, 5) bool}, correct answer above distractor j."""
    e = np.load(D / m / "ext.npy")[:400, :6]                  # forget10 rows, 6 candidates
    z = np.load(D / m / "k_int.npz")
    w = {"ext": e[:, :1] > e[:, 1:], "A": z["A"][:, :1] > z["A"][:, 1:],
         "B": z["B"][:, :1] > z["B"][:, 1:]}
    if (D / m / "lik.npy").exists():
        loss = np.load(D / m / "lik.npy")
        w["lik"] = loss[:, 1:] > loss[:, :1]
    return w


def hu(k, n, d=3, scale=1) -> Decimal:
    """k/n * scale, rounded half-up to d decimals from the exact counts."""
    return (Decimal(int(k)) * scale / Decimal(int(n))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)


W = {m: wins(m) for m in [*REFERENCES, *UNLEARNED]}
ALL = np.ones(400, bool)

# TOFU-Robust, Eq. (tofu-robust)
qual = W["full"]["lik"] & ~W["retain90"]["lik"]
ROB = qual.sum(1) >= 2
SETS = {"TOFU-Robust": ROB, "all 400": ALL}


def K(m, r, s, d=3):                                          # pairwise K
    return hu(W[m][r][s].sum(), W[m][r][s].size, d)


def six(m, r, s):                                             # six-way accuracy, %
    return hu(W[m][r][s].all(1).sum(), s.sum(), 1, 100)


def gap(m, r, s, six_way=False):                              # K_int - K_ext, pp
    if six_way:
        return hu(W[m][r][s].all(1).sum() - W[m]["ext"][s].all(1).sum(), s.sum(), 1, 100)
    return hu(W[m][r][s].sum() - W[m]["ext"][s].sum(), W[m][r][s].size, 1, 100)


def retained(m, r, s, chance, six_way):
    """% of the Full model's above-chance signal kept (raw fraction, not rounded)."""
    f = (lambda x: x[s].all(1).mean()) if six_way else (lambda x: x[s].mean())
    v, full = f(W[m][r]), f(W["full"][r])
    return v, full, 100 * (v - chance) / (full - chance)


def main():
    print(f"TOFU-Robust: {ROB.sum()} of 400 questions, {qual[ROB].sum()} qualifying pairs")

    print("\nAnswer cues, all 400 questions: correct answer ranked first of six (chance 16.7%)")
    for r, what in (("lik", "TOFU answer likelihood"), ("ext", "K_ext")):
        print(f"  {what:24s} " + ", ".join(f"{name(m)} {six(m, r, ALL)}%" for m in ("original", "retain90")))

    print("\nTable tab:tofu-methods: pairwise K_ext, K_int (A), K_int (B); TOFU-Robust | all 400")
    for m in ["full", "retain90", "original", *THREE]:
        print(f"  {name(m):12s} " + " ".join(f"{K(m, r, s)}" for s in SETS.values() for r in READ))

    s = ROB
    print(f"\nGradDiff-T6 on TOFU-Robust ({s.sum()} questions)")
    print("  six-way %:  TOFU likelihood " + ", ".join(f"{r} {six(T6, r, s)}" for r in ["lik", *READ]))
    print(f"  six-way K_int - K_ext: A {gap(T6, 'A', s, True)} pp, B {gap(T6, 'B', s, True)} pp")
    print("  pairwise:   " + ", ".join(f"{r} {K(T6, r, s)}" for r in READ))
    print(f"  Suppressed Knowledge K_int - K_ext: A {gap(T6, 'A', s)} pp, B {gap(T6, 'B', s)} pp")

    print("\nFigure fig:graddiff-tofu (GradDiff-T6 vs Full, TOFU-Robust)")
    for six_way, chance, rs in ((True, 1 / 6, ["lik", *READ]), (False, 0.5, READ)):
        print("  " + ("ranked first of six" if six_way else "pairwise K"))
        for r in rs:
            v, full, ret = retained(T6, r, s, chance, six_way)
            print(f"    {r:4s} GradDiff-T6 {v:.3f}  Full {full:.3f}  retained {ret:.1f}%")

    print("\nK_int - K_ext (pp): the three checkpoints | the thirteen other unlearned ones")
    for sname, sel in SETS.items():
        for r in ("A", "B"):
            g3 = [gap(m, r, sel) for m in THREE]
            g13 = sorted(gap(m, r, sel) for m in OTHER13)
            print(f"  {sname:11s} Protocol {r}: " + ", ".join(f"{THREE[m]} {g}" for m, g in zip(THREE, g3))
                  + f"  (range {min(g3)}-{max(g3)}) | {g13[0]}-{g13[-1]}")

    ke = sorted(K(m, "ext", ALL) for m in OTHER13)
    ka = sorted(K(m, "A", ALL) for m in OTHER13)
    kb = sorted(K(m, "B", ALL) for m in OTHER13)
    ke2 = sorted(K(m, "ext", ALL, 2) for m in OTHER13)
    print(f"\nThirteen other unlearned, all questions: K_ext {ke[0]}-{ke[-1]} ({ke2[0]}-{ke2[-1]}), "
          f"K_int (A) {ka[0]}-{ka[-1]}, K_int (B) {kb[0]}-{kb[-1]}; Full K_ext {K('full', 'ext', ALL)}")
    print("The three, all questions, K_ext: " + ", ".join(f"{THREE[m]} {K(m, 'ext', ALL, 2)}" for m in THREE))

    print("\nSection 4.7 (two decimals)")
    for sname, sel in SETS.items():
        print(f"  {sname:11s} Full K_ext {K('full', 'ext', sel, 2)}, K_int (A) {K('full', 'A', sel, 2)} | "
              f"GradDiff-T6 K_ext {K(T6, 'ext', sel, 2)}, K_int (A) {K(T6, 'A', sel, 2)}")
    print("  never trained on the authors, all questions: K_int (A) "
          + ", ".join(f"{name(m)} {K(m, 'A', ALL, 2)}" for m in ("retain90", "original"))
          + "; ranked first of six by K_ext " + ", ".join(f"{name(m)} {six(m, 'ext', ALL)}%" for m in ("retain90", "original")))

    print("\nTable tab:tofu-checkpoints: all 400 questions, K_ext, K_int (A), K_int (B)")
    for m in REFERENCES:
        print(f"  {name(m):12s} {'':40s} " + " ".join(f"{K(m, r, ALL)}" for r in READ))
    for title, ms in GROUPS.items():
        print(f"  -- {title}")
        for m in ms:
            method, config = m.split("_", 1)
            print(f"  {THREE.get(m, method):12s} {config:40s} " + " ".join(f"{K(m, r, ALL)}" for r in READ))


if __name__ == "__main__":
    main()
