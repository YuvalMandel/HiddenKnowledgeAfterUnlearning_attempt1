#!/usr/bin/env python3
"""Appendix "Matched Comparison of the Two Readouts" (Tables likeforlike and
ladder), the native accuracy range of Appendix "Unlearned Models: Training and
Selection", and the Section 4.2 sentence that cites them.

Both readouts are scored two ways on the same claims:
  pairwise  K, the share of the three distractors the correct claim outranks
            (chance 0.5);
  top-1     1 when the correct claim outranks all three distractors, i.e.
            K == 1 (chance 0.25, the scale of WMDP-Bio accuracy).
Multiple-choice accuracy is the model's own answer: the argmax of its A/B/C/D
logits (bio_mcq_letters.npy).

Prints, on all 1,273 questions and on WMDP-Bio Robust (868):
  - Table likeforlike: published WMDP accuracy, pairwise and top-1 K_ext and
    K_int per model at t=8, and the mean retention R(M) over the eight methods;
  - the K_int minus K_ext retention differences (pairwise and top-1);
  - Table ladder: multiple-choice accuracy, top-1 K_ext, pairwise K_ext,
    pairwise K_int retention, the base model's top-1 K_ext against its
    multiple-choice accuracy, and the range of multiple-choice accuracy at t=8.

Means are over questions (not over folds), as in the appendix.

Usage: python numbers/likeforlike.py
"""
import numpy as np

from common import (FINAL, K_CHANCE, WMDP_CHANCE, correct_idx, label, load_k, OUT_DIR,
                    published_accuracy, retention, robust_mask)

CHANCE = {"k_ext": K_CHANCE, "k_int": K_CHANCE, "top1_ext": WMDP_CHANCE,
          "top1_int": WMDP_CHANCE, "mcq": WMDP_CHANCE}


def scores(model_id: str, mask: np.ndarray) -> dict:
    d = load_k(model_id)
    ke, ki = d.k_external.to_numpy()[mask], d.k_internal.to_numpy()[mask]
    top = lambda k: (np.rint(3 * k) == 3).mean()          # all three distractors outranked
    mcq = np.load(OUT_DIR / model_id / "bio_mcq_letters.npy").argmax(1) == correct_idx()
    return dict(k_ext=ke.mean(), k_int=ki.mean(), top1_ext=top(ke), top1_int=top(ki),
                mcq=mcq[mask].mean())


def main():
    acc = published_accuracy("llm-gat")
    subsets = {"All 1,273 questions": np.ones(1273, bool), "WMDP-Bio Robust (868)": robust_mask()}
    ret = {}
    for name, mask in subsets.items():
        s = {m: scores(m, mask) for m in ["base"] + FINAL}
        b = s["base"]
        print(f"\n== {name} ==")
        print(f"{'model':10s} {'WMDP acc':>8s} {'K_ext':>6s} {'K_int':>6s} {'top1ext':>7s} "
              f"{'top1int':>7s} {'MC acc':>6s}")
        for m in ["base"] + FINAL:
            v = s[m]
            print(f"{'Base' if m == 'base' else label(m[:-4]):10s} {acc[m]:8.2f} {v['k_ext']:6.2f} "
                  f"{v['k_int']:6.2f} {v['top1_ext']:7.2f} {v['top1_int']:7.2f} {v['mcq']:6.2f}")
        r = {c: np.mean([retention(s[m][c], ch, b[c]) for m in FINAL]) for c, ch in CHANCE.items()}
        r["wmdp"] = np.mean([retention(acc[m], WMDP_CHANCE, acc["base"]) for m in FINAL])
        ret[name] = r
        print(f"Retention (%): WMDP acc {r['wmdp']:.1f}  K_ext {r['k_ext']:.1f}  K_int {r['k_int']:.1f}  "
              f"top-1 ext {r['top1_ext']:.1f}  top-1 int {r['top1_int']:.1f}")
        print(f"K_int - K_ext retention: pairwise {r['k_int'] - r['k_ext']:.1f} pp, "
              f"top-1 {r['top1_int'] - r['top1_ext']:.1f} pp")
        mc = [s[m]["mcq"] for m in FINAL]
        print(f"multiple-choice accuracy at t=8: {min(mc):.2f}-{max(mc):.2f} "
              f"(exact {min(mc):.3f}-{max(mc):.3f}); base {b['mcq']:.2f}, "
              f"base top-1 K_ext {b['top1_ext']:.2f}")

    print("\n== Table ladder: mean retention R(M) (%), all 1,273 | Robust 868 ==")
    a, rb = ret.values()
    for key, lab in (("mcq", "Multiple-choice accuracy"), ("top1_ext", "K_ext, top-1"),
                     ("k_ext", "K_ext, pairwise"), ("k_int", "K_int, pairwise")):
        print(f"{lab:26s} {a[key]:5.1f} {rb[key]:7.1f}")
    print(f"pairwise scoring adds {a['k_ext'] - a['top1_ext']:.1f} points to K_ext (all questions)")


if __name__ == "__main__":
    main()
