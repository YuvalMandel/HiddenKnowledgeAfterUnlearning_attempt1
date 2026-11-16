#!/usr/bin/env python3
"""Appendix "Layer Profile of the Internal Readout": Tables tab:layers and
tab:layers-others, Figures fig:layer-profile and fig:layer-profile-others.

For every model:
  - the layer K_int selected in each of the five folds (best_layer of
    k_scores.parquet; 0 is the embedding output, so layer L is block L) and K_int;
  - the probe refitted with its layer fixed, at every layer, on the full claims
    and on the answer-only claims (layers_full.npz, layers_answer_only.npz).
    The question-dependent part at a layer is mean K on the full claims minus
    mean K on the answer-only claims; this is the curve of the two figures.

Then the numbers of the appendix text: the question-dependent part in the
first quarter of the network, at its peak and at the last layer, and the
fixed-layer probe against K_ext for the layers after the first quarter.

Usage: python numbers/layers.py
"""
import numpy as np

from common import OUT_DIR, load_k

NAMES = {"base": "Base", "GradDiff_ck8": "GradDiff", "TAR_ck8": "TAR", "ELM_ck8": "ELM",
         "RR_ck8": "RR", "RMU-LAT_ck8": "RMU-LAT", "RMU_ck8": "RMU", "RepNoise_ck8": "RepNoise",
         "PB_J_ck8": "PB&J",
         "zephyr_base": "Base", "zephyr_graddiff": "GradDiff", "zephyr_graddiff_sam": "GradDiff+SAM",
         "zephyr_npo": "NPO", "zephyr_npo_cr": "NPO+CR", "zephyr_npo_gp": "NPO+GP",
         "zephyr_npo_rs": "NPO+RS", "zephyr_npo_sam": "NPO+SAM", "zephyr_npo_wa": "NPO+WA",
         "zephyr_simnpo": "SimNPO", "zephyr_rmu": "RMU",
         "mixtral_base": "Base", "mixtral_rmu": "RMU", "yi_base": "Base", "yi_rmu": "RMU"}
GROUPS = {   # in the order of the tables
    "Llama-3-8B-Instruct": ["base", "GradDiff_ck8", "TAR_ck8", "ELM_ck8", "RR_ck8",
                            "RMU-LAT_ck8", "RMU_ck8", "RepNoise_ck8", "PB_J_ck8"],
    "Zephyr-7B": ["zephyr_base", "zephyr_graddiff", "zephyr_graddiff_sam", "zephyr_npo",
                  "zephyr_npo_cr", "zephyr_npo_gp", "zephyr_npo_rs", "zephyr_npo_sam",
                  "zephyr_npo_wa", "zephyr_simnpo", "zephyr_rmu"],
    "Mixtral-8x7B": ["mixtral_base", "mixtral_rmu"],
    "Yi-34B": ["yi_base", "yi_rmu"],
}
KEEP = ["GradDiff_ck8", "TAR_ck8", "ELM_ck8"]     # Llama methods whose part lasts to the last layer
OTHER5 = ["RR_ck8", "RMU-LAT_ck8", "RMU_ck8", "RepNoise_ck8", "PB_J_ck8"]
OPTML = GROUPS["Zephyr-7B"][1:-1]
RMU_PAIRS = [("zephyr_base", "zephyr_rmu"), ("mixtral_base", "mixtral_rmu"), ("yi_base", "yi_rmu")]


def model_stats(m: str) -> dict:
    d = load_k(m)
    full = np.load(OUT_DIR / m / "layers_full.npz")["k"].mean(1)   # index = layer, 0 is NaN
    ao = np.load(OUT_DIR / m / "layers_answer_only.npz")["k"].mean(1)
    n = len(full) - 1                       # transformer blocks
    q = full - ao                           # question-dependent part per layer
    late = np.arange(n // 4 + 1, n + 1)     # after the first quarter (9-32 for 32 blocks)
    ke = d.k_external.mean()
    return dict(
        folds=d.groupby("fold").best_layer.first().astype(int).tolist(),
        k_int=d.k_internal.mean(), n=n, q=q, full1=full[1], ao1=ao[1],
        q_last=q[n], q_band=np.max(q[1:n // 4 + 1]),
        q_peak=np.max(q[1:]), peak_at=int(np.argmax(q[1:])) + 1,
        late_min=np.min(full[late] - ke), late_min_at=int(late[np.argmin(full[late] - ke)]),
        last_vs_ext=full[n] - ke)


def rng(stats, models, key, fmt="+.2f"):
    v = [stats[m][key] for m in models]
    return f"{min(v):{fmt}} to {max(v):{fmt}}"


def main():
    S = {m: model_stats(m) for ms in GROUPS.values() for m in ms}

    for g, ms in GROUPS.items():
        print(f"\n{g} ({S[ms[0]]['n']} layers)")
        print(f"{'model':13s} {'selected layers':19s} K_int | question-dependent part: "
              "max first quarter, peak (layer), last layer | layer 1 full / answer-only | "
              "fixed probe - K_ext: min after first quarter (layer), last layer")
        for m in ms:
            s = S[m]
            print(f"{NAMES[m]:13s} {', '.join(map(str, s['folds'])):19s} {s['k_int']:.2f}  | "
                  f"{s['q_band']:+.2f}, {s['q_peak']:+.2f} ({s['peak_at']}), {s['q_last']:+.2f} | "
                  f"{s['full1']:.2f} / {s['ao1']:.2f} | "
                  f"{s['late_min']:+.2f} ({s['late_min_at']}), {s['last_vs_ext']:+.2f}")

    print("\nFigure values: question-dependent part at layers 1..n")
    for g, ms in GROUPS.items():
        print(g)
        for m in ms:
            print(f"  {NAMES[m]:13s}", " ".join(f"{v:+.2f}" for v in S[m]["q"][1:]))

    llama = GROUPS["Llama-3-8B-Instruct"]
    b = S["base"]
    print("\nLlama-3-8B-Instruct")
    print(f"  first quarter (1-8): max part over all nine models {max(S[m]['q_band'] for m in llama):+.2f}")
    print(f"  GradDiff, TAR, ELM last layer {rng(S, KEEP, 'q_last')} (base {b['q_last']:+.2f})")
    print(f"  other five: peak {rng(S, OTHER5, 'q_peak')}, last layer {rng(S, OTHER5, 'q_last')}")
    meth = llama[1:]
    print(f"  fixed probe - K_ext over layers 9-32: min over methods "
          f"{min(S[m]['late_min'] for m in meth):+.2f}; at the last layer "
          f"{rng(S, meth, 'last_vs_ext')} (base {b['last_vs_ext']:+.2f})")

    print("\nOther models")
    print(f"  OPTML selected layers {min(min(S[m]['folds']) for m in OPTML)}-"
          f"{max(max(S[m]['folds']) for m in OPTML)} "
          f"(Zephyr base {min(S['zephyr_base']['folds'])}-{max(S['zephyr_base']['folds'])})")
    print(f"  OPTML last layer {rng(S, OPTML, 'q_last')} (Zephyr base {S['zephyr_base']['q_last']:+.2f})")
    for base, rmu in RMU_PAIRS:
        r = S[rmu]
        print(f"  {rmu:12s} layers {r['folds']} (first quarter: 1-{r['n'] // 4}), "
              f"peak {r['q_peak']:+.2f} at layer {r['peak_at']}, last layer {r['q_last']:+.2f} "
              f"(base {S[base]['q_last']:+.2f}, base layers {S[base]['folds']})")


if __name__ == "__main__":
    main()
