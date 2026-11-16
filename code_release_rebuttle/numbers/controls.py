#!/usr/bin/env python3
"""Appendix "Controls for the Supervised Internal Readout" (Tables
probe-controls, both-controls and families-controls, the shuffled-label null)
and the Section 4.2 paragraph on the answer-only control.

Shuffled-label null: the probe pipeline rerun with a random option labeled
correct in each question (k_scores_null<S>.parquet, seeds 0, 1, 2).

Answer-only control: each readout is scored again on claims whose question is
replaced by a placeholder (k_scores_ao.parquet). Its question-dependent part is
    Delta = K(full claims) - K(answer-only claims),
and an unlearned model M keeps the share Delta(M) / Delta(base) of its base
model's Delta (FAMILY_BASE: Llama-3-8B-Instruct, Zephyr-7B, Mixtral-8x7B or
Yi-34B). The tables' "Difference" is the probe's share minus the output's.

Intervals are 95% percentile bootstraps over questions, 2,000 draws, seed 0:
  - Table probe-controls: one generator for all models and question sets, in
    the order base, the eight methods x (all, Robust, the 405 other questions);
    each draw resamples Delta_ext and Delta_int with the same questions;
  - Table both-controls: one generator for the eight methods x (all, Robust),
    the method and the base model resampled with the same questions;
  - Table families-controls: a fresh generator for every interval.

Usage: python numbers/controls.py
"""
import numpy as np

from common import FAMILY_BASE, FINAL, OPTML, label, load_k, robust_mask

N_BOOT = 2000
FAMILY = {"zephyr_rmu": "Zephyr-7B RMU", "mixtral_rmu": "Mixtral-8x7B RMU", "yi_rmu": "Yi-34B RMU"}


def name(m: str) -> str:
    if m == "base":
        return "Base"
    if m in FAMILY:
        return FAMILY[m]
    return label(m[:-4]) if m in FINAL else m.replace("zephyr_", "")


def readouts(m: str) -> dict:
    full, ao = load_k(m), load_k(m, tag="_ao")
    return dict(k_ext=full.k_external.to_numpy(), k_int=full.k_internal.to_numpy(),
                ao_ext=ao.k_external.to_numpy(), ao_int=ao.k_internal.to_numpy(),
                d_ext=(full.k_external - ao.k_external).to_numpy(),
                d_int=(full.k_internal - ao.k_internal).to_numpy())


def pct(b):
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def share_diff_ci(rng, m: dict, b: dict, mask: np.ndarray) -> tuple[float, float, float]:
    """Probe's kept share minus the output's (pp), with its interval."""
    mi, me, bi, be = (x[mask] for x in (m["d_int"], m["d_ext"], b["d_int"], b["d_ext"]))
    diff = lambda i: 100 * (mi[i].mean() / bi[i].mean() - me[i].mean() / be[i].mean())
    boot = [diff(rng.integers(0, len(mi), len(mi))) for _ in range(N_BOOT)]
    return (diff(np.arange(len(mi))), *pct(boot))


def kept(m: dict, b: dict, mask: np.ndarray) -> tuple[float, float]:
    return (100 * m["d_ext"][mask].mean() / b["d_ext"][mask].mean(),
            100 * m["d_int"][mask].mean() / b["d_int"][mask].mean())


def main():
    rob = robust_mask()
    sets = {"all": np.ones(len(rob), bool), "robust": rob, "other": ~rob}
    llama = ["base"] + FINAL
    R = {m: readouts(m) for m in llama}

    print("Shuffled-label null: held-out K_int for seeds 0, 1, 2")
    nulls = []
    for m in llama:
        v = [load_k(m, tag=f"_null{s}").k_internal.mean() for s in range(3)]
        nulls += v
        print(f"  {name(m):9s} " + "  ".join(f"{x:.3f}" for x in v))
    print(f"  at most {max(nulls):.2f}")

    print("\nTable probe-controls: K_ext K_int K_ext^ao K_int^ao  Delta_ext [CI]  Delta_int [CI]")
    rng, lines = np.random.default_rng(0), {"all": [], "robust": []}
    for m in llama:
        r = R[m]
        for sub, mask in sets.items():    # "other" is drawn only to keep the generator's sequence
            idx = [rng.integers(0, mask.sum(), mask.sum()) for _ in range(N_BOOT)]
            if sub == "other":
                continue
            de, di = r["d_ext"][mask], r["d_int"][mask]
            ce, ci = pct([de[i].mean() for i in idx]), pct([di[i].mean() for i in idx])
            lines[sub].append(f"  {name(m):9s} " + " ".join(f"{r[c][mask].mean():.2f}" for c in
                                                          ("k_ext", "k_int", "ao_ext", "ao_int"))
                              + f"  {de.mean():+.2f} [{ce[0]:+.2f}, {ce[1]:+.2f}]"
                              + f"  {di.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
    for sub, ls in lines.items():
        print(f"-- {sub}\n" + "\n".join(ls))
    for sub in ("all", "robust"):
        mask = sets[sub]
        ao = [R[m]["ao_int"][mask].mean() for m in llama]
        gap = [R[m]["ao_int"][mask].mean() - R[m]["ao_ext"][mask].mean() for m in llama]
        print(f"{sub}: K_int^ao {min(ao):.2f}-{max(ao):.2f}, K_int^ao - K_ext^ao "
              f"{min(gap):.2f}-{max(gap):.2f} (base {gap[0]:.2f}); base Delta_ext "
              f"{R['base']['d_ext'][mask].mean():+.2f}, Delta_int {R['base']['d_int'][mask].mean():+.2f}")

    print("\nTable both-controls: Delta_ext kept, Delta_int kept, Difference [CI] (pp)")
    rng = np.random.default_rng(0)
    res = {}
    for m in FINAL:
        for sub in ("all", "robust"):
            res[m, sub] = (*kept(R[m], R["base"], sets[sub]),
                           *share_diff_ci(rng, R[m], R["base"], sets[sub]))
    for m in FINAL:
        print(f"  {name(m):9s} " + "   ".join(
            "{:.0f}% {:.0f}% {:+.0f} [{:+.0f}, {:+.0f}]".format(*res[m, s]) for s in ("all", "robust")))
    three = [f"{x}_ck8" for x in ("GradDiff", "TAR", "ELM")]
    five = [m for m in FINAL if m not in three]
    for sub in ("all", "robust"):
        p3, p5 = [res[m, sub][1] for m in three], [res[m, sub][1] for m in five]
        sig = [name(m) for m in FINAL if res[m, sub][3] > 0 or res[m, sub][4] < 0]
        print(f"{sub}: probe keeps {min(p3):.0f}-{max(p3):.0f}% for GradDiff/TAR/ELM, at most "
              f"{max(p5):.0f}% for the other five; probe below output for "
              f"{[name(m) for m in five if res[m, sub][2] < 0]}; significant: {sig}")
    p3 = [res[m, s][1] for m in three for s in ("all", "robust")]
    p5 = [res[m, s][1] for m in five for s in ("all", "robust")]
    print(f"both sets: GradDiff/TAR/ELM keep {min(p3):.0f}-{max(p3):.0f}%, the other five at most {max(p5):.0f}%")

    print("\nTable families-controls: Delta_ext kept, Delta_int kept, Difference [CI] (pp), "
          "each against its own base")
    fam = OPTML + list(FAMILY)
    bases = {b: readouts(b) for b in {FAMILY_BASE[m] for m in fam}}
    res = {}
    for m in fam:
        r = readouts(m)
        for sub in ("all", "robust"):
            b = bases[FAMILY_BASE[m]]
            res[m, sub] = (*kept(r, b, sets[sub]),
                           *share_diff_ci(np.random.default_rng(0), r, b, sets[sub]))
        print(f"  {name(m):17s} " + "   ".join(
            "{:.0f}% {:.0f}% {:+.0f} [{:+.0f}, {:+.0f}]".format(*res[m, s]) for s in ("all", "robust")))
    sig = lambda m, s: res[m, s][3] > 0 or res[m, s][4] < 0
    vals = lambda ms, j: [res[m, s][j] for m in ms for s in ("all", "robust")]
    print(f"OPTML: probe keeps {min(vals(OPTML, 1)):.0f}-{max(vals(OPTML, 1)):.0f}%, output "
          f"{min(vals(OPTML, 0)):.0f}% to {max(vals(OPTML, 0)):.0f}%; significant on both sets: "
          f"{sum(sig(m, 'all') and sig(m, 'robust') for m in OPTML)}/{len(OPTML)}")
    print(f"WMDP RMU: probe keeps at most {max(vals(FAMILY, 1)):.0f}%; significant on either set: "
          f"{[name(m) for m in FAMILY if sig(m, 'all') or sig(m, 'robust')]}")


if __name__ == "__main__":
    main()
