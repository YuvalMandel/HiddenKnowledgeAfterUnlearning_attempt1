#!/usr/bin/env python3
"""Appendix "Comparison with the WMDP Linear Probe" (Table tab:li-comparison)
and its sentence in Section 4.5 (18.7% and 21.3% vs 58.6% and 47.9%).

Reads <model_id>/li_layers.npz written by li_comparison.py for Zephyr-7B and
Yi-34B, base and RMU. Each probe is reported at its best layer: the layer with
the highest mean over the five test splits, chosen per model and per metric
(Limitations paragraph). Retention is R(M) = 100 (M - chance) / (base - chance)
against the same architecture's base model, chance 0.25 for four-way top-1 and
0.5 for pairwise K.

Prints the table (base, RMU, retention), the retention added by each step
between probes (Findings), and the spread of the top-1 readouts before and
after unlearning.

Usage: python numbers/li_comparison.py
"""
import numpy as np

from common import K_CHANCE, OUT_DIR, WMDP_CHANCE, retention

FAMILIES = {"Zephyr-7B": "zephyr", "Yi-34B": "yi"}
# readout -> column of li_layers.npz R, or the name of a scalar it stores
TOP1 = {"Model output, MCQ letter": "mcq_letter_acc", "Model output, s_ext": "tf_top1",
        "Probe I: four-way, MCQ prompt": 0, "Probe II: per-candidate target": 1,
        "Probe III: claim format, raw text": 3, "Probe IV: chat template + system": 5}
PAIRWISE = {"K_ext": "tf_K", "Probe II": 2, "Probe III": 4, "Probe IV (= K_int)": 6}


def readouts(model_id: str) -> dict:
    z = np.load(OUT_DIR / model_id / "li_layers.npz")
    best = np.nanmax(z["R"].mean(1), axis=0)            # per column, best layer by split mean
    return {name: float(z[col]) if isinstance(col, str) else best[col]
            for name, col in {**TOP1, **PAIRWISE}.items()}


def main():
    ret = {}
    for fam, key in FAMILIES.items():
        b, u = readouts(f"{key}_base"), readouts(f"{key}_rmu")
        ret[fam] = {}
        print(f"\n{fam}{'':<26}base   RMU   retention")
        for block, chance in ((TOP1, WMDP_CHANCE), (PAIRWISE, K_CHANCE)):
            print(f"  [{'four-way top-1' if block is TOP1 else 'pairwise K'}, chance {chance}]")
            for name in block:
                r = retention(u[name], chance, b[name])
                ret[fam][name, chance] = r
                print(f"  {name:<36} {b[name]:.2f}  {u[name]:.2f}  {r:6.1f}%")
        top = list(TOP1)
        for when, v in (("before", b), ("after", u)):
            lo, hi = min(v[n] for n in top), max(v[n] for n in top)
            print(f"  top-1 readouts {when} unlearning: {lo:.2f}-{hi:.2f} (spread {hi - lo:.2f})")

    print("\nRetention added by each step (points), Zephyr-7B / Yi-34B")
    t = lambda fam, name: ret[fam][name, WMDP_CHANCE]
    k = lambda fam, name: ret[fam][name, K_CHANCE]
    p1, p2, p3, p4 = list(TOP1)[2:]
    k2, k3, k4 = list(PAIRWISE)[1:]
    steps = [("target   (I -> II),  top-1", t, p1, p2), ("format   (II -> III), top-1", t, p2, p3),
             ("wrapper  (III -> IV), top-1", t, p3, p4), ("format   (II -> III), K", k, k2, k3),
             ("wrapper  (III -> IV), K", k, k3, k4)]
    # differences of the table's one-decimal retentions, so the text can be checked against the table
    for name, f, a, c in steps:
        print(f"  {name}: " + " / ".join(f"{round(f(fam, c), 1) - round(f(fam, a), 1):+.1f}" for fam in FAMILIES))

    print(f"\nSection 4.5: four-way top-1 retention, Li et al.'s protocol (Probe I) "
          + " / ".join(f"{t(f, p1):.1f}%" for f in FAMILIES)
          + ", our claims (Probe IV) " + " / ".join(f"{t(f, p4):.1f}%" for f in FAMILIES))


if __name__ == "__main__":
    main()
