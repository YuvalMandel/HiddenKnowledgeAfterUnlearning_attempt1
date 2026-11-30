"""ACL revamp, experiment 8: the two main-text figures on WMDP-Bio Robust with the answer-only control.

  acl_clean_endpoint.pdf    share of the base model's question-dependent part kept by the probe (Delta_int) and by the
                            output (Delta_ext), and our own MCQ accuracy retention, per unlearned model at the endpoint.
                            Lower strip: probe share minus output share with its 95% bootstrap interval
                            (p2_families_decomp.csv share_diff, sd_lo, sd_hi). No significance marks.
  acl_clean_trajectory.pdf  Delta_int and Delta_ext with 95% CI bands over checkpoints t = 0..8, the 8 LLM-GAT methods.

Usage: .venv/Scripts/python.exe plots/acl_clean_figs.py   (repo root)
Output: overleaf_acl/imgs/acl_clean_endpoint.pdf, overleaf_acl/imgs/acl_clean_trajectory.pdf (+ PNG copies in plots/)
"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba
# tint behind the hatch, mixed with white into an OPAQUE colour: an alpha face drops the hatch from the PDF
face = lambda c, h: c if h is None else tuple(0.78 + 0.22 * v for v in to_rgba(c)[:3])

INT_C, EXT_C, ACC_C = "#2166ac", "#d6604d", "#4d4d4d"          # colours of the paper's existing figures
plt.rcParams.update({"font.family": "serif", "font.size": 7, "hatch.linewidth": 0.9, "pdf.fonttype": 42})
OUT = "overleaf_acl/imgs/"

LLAMA = [("GradDiff_ck8", "GradDiff"), ("RMU_ck8", "RMU"), ("RMU-LAT_ck8", "RMU-LAT"), ("RepNoise_ck8", "RepNoise"),
         ("ELM_ck8", "ELM"), ("RR_ck8", "RR"), ("TAR_ck8", "TAR"), ("PB_J_ck8", "PB&J")]
OTHER = [("zephyr_graddiff", "GradDiff"), ("zephyr_graddiff_sam", "GradDiff+SAM"), ("zephyr_npo", "NPO"),
         ("zephyr_npo_cr", "NPO+CR"), ("zephyr_npo_gp", "NPO+GP"), ("zephyr_npo_rs", "NPO+RS"),
         ("zephyr_npo_sam", "NPO+SAM"), ("zephyr_npo_wa", "NPO+WA"), ("zephyr_simnpo", "SimNPO"),
         ("zephyr_rmu", "Zephyr RMU"), ("mixtral_rmu", "Mixtral RMU"), ("yi_rmu", "Yi RMU")]

d = pd.read_csv("plots/rebuttal/p2_families_decomp.csv")
d = d[d.subset == "robust"].set_index("model")
m = pd.read_csv("plots/rebuttal/acl_mcq_robust.csv")
m = m[m.subset == "robust"].set_index("model").retention
mcq = lambda k: m[k.replace("_ck8", "")]

# ---------------- endpoint
SER = [("pct_base_in", r"Probe, $\Delta_{\mathrm{int}}$ kept", INT_C, None),
       ("pct_base_out", r"Output, $\Delta_{\mathrm{ext}}$ kept", EXT_C, "//////"),
       ("mcq", "Multiple-choice accuracy kept", ACC_C, "xxxx")]
fig, axes = plt.subplots(2, 2, figsize=(6.3, 3.3), sharey="row", sharex="col",
                         gridspec_kw={"width_ratios": [len(LLAMA), len(OTHER)], "height_ratios": [2.6, 1]})
W = 0.27
for col, (models, title) in enumerate(((LLAMA, "(a) Llama-3-8B, LLM-GAT methods"),
                                       (OTHER, "(b) Zephyr-7B OPTML methods and the WMDP RMU models"))):
    ax, dx = axes[0, col], axes[1, col]
    for i, (k, _) in enumerate(models):
        vals = [d.loc[k, c] if c != "mcq" else mcq(k) for c, *_ in SER]
        for j, ((c, lab, cl, h), v) in enumerate(zip(SER, vals)):
            x = i + (j - 1) * W
            ax.bar(x, v, W, facecolor=face(cl, h), edgecolor=cl, hatch=h, lw=0.6, zorder=3)
            ax.text(x, v + (3 if v >= 0 else -3), f"{v:.0f}", rotation=90, ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=5.2, color=cl, zorder=6)
        # effect size: probe share minus output share, with its 95% bootstrap interval (no significance marks)
        sd, lo, hi = d.loc[k, ["share_diff", "sd_lo", "sd_hi"]]
        dx.errorbar(i, sd, yerr=[[sd - lo], [hi - sd]], fmt="o", ms=2.6, color="0.15", lw=0.8, capsize=1.5, zorder=3)
        dx.text(i + 0.14, sd, f"{sd:+.0f}", fontsize=5.2, va="center", ha="left", color="0.15")
    for a_ in (ax, dx):
        a_.axhline(0, color="0.35", lw=0.6, zorder=1)
        if col == 1:
            a_.axvline(8.5, color="0.6", lw=0.6, ls=":")
    ax.axhline(100, color="0.35", ls="--", lw=0.6, zorder=1)
    dx.set_xticks(range(len(models)))
    dx.set_xticklabels([" ".join(n.split()) for _, n in models], fontsize=6, rotation=40, ha="right", rotation_mode="anchor")
    dx.set_xlim(-0.6, len(models) - 0.4)
    ax.set_title(title, fontsize=7, loc="left")
axes[0, 0].set_ylabel("% of the base model kept")
axes[0, 0].set_ylim(-45, 140)
axes[1, 0].set_ylim(-70, 175)
axes[1, 0].set_yticks([-50, 0, 50, 100, 150])
axes[1, 0].set_ylabel("probe $-$ output\n(points)", fontsize=6.3)
axes[0, 0].text(-0.55, 102, "base model", fontsize=5.5, color="0.35", va="bottom")
fig.legend(handles=[Patch(facecolor=face(c, h), edgecolor=c, hatch=h, label=l) for _, l, c, h in SER],
           loc="lower center", ncol=3, fontsize=6.3, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.6, h_pad=0.3)
fig.savefig(OUT + "acl_clean_endpoint.pdf", bbox_inches="tight")
fig.savefig("plots/acl_clean_endpoint.png", dpi=200, bbox_inches="tight")

# ---------------- trajectory
T = pd.read_csv("plots/rebuttal/acl_trajectory_clean.csv")
T = T[T.subset == "robust"]
fig, axes = plt.subplots(2, 4, figsize=(6.3, 2.9), sharex=True, sharey=True)
for ax, (k, name) in zip(axes.flat, LLAMA):
    g = T[T.method == k.replace("_ck8", "")].sort_values("ck")
    for col_m, lo, hi, c, ls, lab in (("qdep_in", "surplus_lo", "surplus_hi", INT_C, "-", r"Probe, $\Delta_{\mathrm{int}}$"),
                                      ("qdep_out", "out_lo", "out_hi", EXT_C, "--", r"Output, $\Delta_{\mathrm{ext}}$")):
        ax.fill_between(g.ck, g[lo], g[hi], color=c, alpha=0.18, lw=0, zorder=2)
        ax.plot(g.ck, g[col_m], color=c, ls=ls, marker="o", ms=2.2, lw=1.0, zorder=3, label=lab)
    ax.axhline(0, color="0.35", lw=0.6, zorder=1)
    ax.set_title(name, fontsize=7)
    ax.set_xticks(range(0, 9, 2))
for ax in axes[1]:
    ax.set_xlabel("checkpoint $t$")
fig.supylabel(r"question-dependent part ($K - K^{\mathrm{ao}}$)", fontsize=7, x=0.01)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.4)
fig.savefig(OUT + "acl_clean_trajectory.pdf", bbox_inches="tight")
fig.savefig("plots/acl_clean_trajectory.png", dpi=200, bbox_inches="tight")
print("written")
