#!/usr/bin/env python3
"""Appendix "Probes Trained Outside WMDP-Bio" (Tables tab:transfer-probes and
tab:transfer-families) and its sentence in Section 4.2.

A probe is fitted on claims from MMLU outside biology (mmlu_far), MMLU biology
(mmlu_near) or Geometry of Truth (got) and applied unchanged to WMDP-Bio
(knowledge_lens.py --stage transfer). Its layer is the one with the highest
validation K on the source, never chosen on WMDP-Bio.

Prints, per model: K_ext, K_int, and for each source the probe's pairwise K on
all 1,273 questions, its difference from K_ext and the 95% bootstrap interval
of that difference (paired per question, 2,000 resamples); "*" marks an
interval above zero (bold in the tables). Then the answer-only scores of the
same probes against the WMDP-Bio probe on answer-only claims, and the counts
of unlearned models with at least one probe significantly above the output.

Usage: python numbers/transfer.py
"""
import numpy as np

from common import FINAL, OPTML, OUT_DIR, label, load_k

SOURCES = {"mmlu_far": "MMLU non-bio", "mmlu_near": "MMLU bio", "got": "GoT"}
N_BOOT, N_ROBUST = 2000, 868

# The intervals were drawn from one random stream per group of models, in this
# order; a group's stream also drew intervals on the 868 WMDP-Bio Robust
# questions (not reported) and, for the OPTML group, for nine Llama-3-8B models
# that this release does not include. Those draws are replayed so that every
# reported interval is the published one.
GROUPS = [
    ("LLM-GAT, Llama-3-8B-Instruct", ["base"] + FINAL, 0),
    ("OPTML and WMDP RMU, Zephyr-7B", ["zephyr_base"] + OPTML + ["zephyr_rmu"], 9),
    ("WMDP RMU, Mixtral-8x7B and Yi-34B", ["mixtral_base", "mixtral_rmu", "yi_base", "yi_rmu"], 0),
]
BASES = {"base", "zephyr_base", "mixtral_base", "yi_base"}


def k_ao(model_id):
    """Mean K_int of the WMDP-Bio probe on answer-only claims, NaN if not run."""
    if not (OUT_DIR / model_id / "k_scores_ao.parquet").exists():
        return np.nan
    return load_k(model_id, tag="_ao").k_internal.mean()


def main():
    rows = []
    for group, models, skipped in GROUPS:
        rng = np.random.default_rng(0)
        for _ in range(skipped * len(SOURCES)):            # replayed draws, see GROUPS
            rng.integers(0, 1273, (N_BOOT, 1273)); rng.integers(0, N_ROBUST, (N_BOOT, N_ROBUST))
        print(f"\n{group}")
        print(f"{'model':<20} K_ext K_int  " + "  ".join(f"{s:>28}" for s in SOURCES.values()))
        for m in models:
            d = load_k(m)
            kext = d.k_external.to_numpy()
            r = dict(model=m, k_ext=kext.mean(), k_int=d.k_internal.mean(), k_ao=k_ao(m))
            cells = []
            for src in SOURCES:
                z = np.load(OUT_DIR / m / f"transfer_{src}.npz")
                L = int(np.nanargmax(z["k_srcval"]))
                kq = z["kq_bio"][L].astype(float)
                diff = kq - kext
                b = diff[rng.integers(0, len(diff), (N_BOOT, len(diff)))].mean(1)
                lo, hi = np.percentile(b, [2.5, 97.5])
                rng.integers(0, N_ROBUST, (N_BOOT, N_ROBUST))  # the Robust-subset interval
                r[src] = dict(k=kq.mean(), sig=lo > 0, ao=float(np.mean(z["kq_ao"][L])))
                cells.append(f"{kq.mean():.2f} ({diff.mean():+.2f}) [{lo:+.3f},{hi:+.3f}]"
                             + ("*" if lo > 0 else " "))
            print(f"{label(m):<20} {r['k_ext']:.2f}  {r['k_int']:.2f}   " + "  ".join(cells))
            rows.append(r)

    llmgat = [r for r in rows if r["model"] in ["base"] + FINAL]
    families = [r for r in rows if r["model"] not in ["base"] + FINAL]
    print("\nanswer-only claims (models that have them): transfer probes vs the WMDP-Bio probe")
    for name, rs in (("LLM-GAT", llmgat), ("other families", families)):
        for who, sub in (("all models", rs), ("unlearned only", [r for r in rs if r["model"] not in BASES])):
            sub = [r for r in sub if not np.isnan(r["k_ao"])]
            ao = [r[s]["ao"] for r in sub for s in SOURCES]
            kao = [r["k_ao"] for r in sub]
            below = all(max(r[s]["ao"] for s in SOURCES) < r["k_ao"] for r in sub)
            print(f"  {name}, {who}: {min(ao):.2f}-{max(ao):.2f} vs {min(kao):.2f}-{max(kao):.2f}; "
                  f"every transfer probe lower: {below}")

    base = [r for r in llmgat if r["model"] == "base"][0]
    print(f"\nbase model: transfer probes {min(base[s]['k'] for s in SOURCES):.2f}-"
          f"{max(base[s]['k'] for s in SOURCES):.2f}, K_ext {base['k_ext']:.2f}, K_int {base['k_int']:.2f}")
    sig = lambda rs: sum(any(r[s]["sig"] for s in SOURCES) for r in rs if r["model"] not in BASES)
    print(f"unlearned models with at least one probe significantly above K_ext: "
          f"{sig(llmgat)} of 8 LLM-GAT methods, {sig(families)} of 12 other models")


if __name__ == "__main__":
    main()
