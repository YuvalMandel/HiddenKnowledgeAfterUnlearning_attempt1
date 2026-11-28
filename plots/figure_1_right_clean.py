"""Figure 1, right panel, redrawn with the clean measure (ACL revamp). The left panels are kept as they are, cropped from
overleaf_acl/imgs/figure_1.pdf in LaTeX. Same panel size (198 x 156 pt), fill and Times text as the original panel.

Per LLM-GAT method at t=8, on WMDP-Bio Robust: share of the base model's question-dependent part kept by the probe
(Delta_int) and by the output (Delta_ext), and our own multiple-choice accuracy kept (p2_families_decomp.csv,
acl_mcq_robust.csv). * = probe share significantly above output share (sd_lo > 0).

Usage: .venv/Scripts/python.exe plots/figure_1_right_clean.py   (repo root)
Output: overleaf_acl/imgs/figure_1_right_clean.pdf
"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

INT_C, EXT_C, ACC_C, BAR_C = "#2166ac", "#d6604d", "#4d4d4d", "#c6dbef"
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "pdf.fonttype": 42})
M = [("GradDiff", "GradDiff"), ("RMU", "RMU"), ("RMU-LAT", "RMU-LAT"), ("RepNoise", "RepNoise"), ("ELM", "ELM"),
     ("RR", "RR"), ("TAR", "TAR"), ("PB_J", "PB&J")]
d = pd.read_csv("plots/rebuttal/p2_families_decomp.csv")
d = d[(d.subset == "robust")].set_index("model")
m = pd.read_csv("plots/rebuttal/acl_mcq_robust.csv")
m = m[m.subset == "robust"].set_index("model").retention
rows = [(n, d.loc[k + "_ck8", "pct_base_in"], d.loc[k + "_ck8", "pct_base_out"], m[k], d.loc[k + "_ck8", "sd_lo"] > 0)
        for k, n in M]
mean = ("mean", *(sum(r[i] for r in rows) / len(rows) for i in (1, 2, 3)), False)

W, H = 198 / 72, 156 / 72
fig = plt.figure(figsize=(W, H))
fig.patches.append(Rectangle((1.5 / 198, 3 / 156), 193.5 / 198, 150 / 156, transform=fig.transFigure,
                             fc=(0.9529, 0.9569, 0.9647), ec="none", zorder=-5))
fig.text(7 / 198, 1 - 7 / 156, "What remains after unlearning", fontsize=8.25, fontweight="bold", va="top")
st = fig.text(7 / 198, 1 - 18 / 156, "Question-dependent evidence, WMDP-Bio Robust", fontsize=5.6, va="top", color="0.3")
ax = fig.add_axes([30 / 198, 34 / 156, 158 / 198, 84 / 156])
MS = {"o": 4.0, "s": 3.5, "D": 3.4}                 # near-equal sizes, stacked back to front
ax.set_facecolor("none")
ax.set_zorder(2)
for i, (n, pi, po, mc, sig) in enumerate(rows + [mean]):
    x = i + (0.4 if n == "mean" else 0)
    if pi > po and n != "mean":   # shaded exactly where the probe share is significantly larger (caption)
        ax.add_patch(Rectangle((x - 0.13, po), 0.26, pi - po, fc=BAR_C, ec="none", zorder=1))
    # shapes and sizes as well as colours (ACL: figures must not rely on colour alone). Largest marker at the back,
    # smallest in front, with a thin white edge, so overlapping markers all stay visible.
    for v, mk, c, ms, z in ((pi, "o", INT_C, MS["o"], 3), (po, "s", EXT_C, MS["s"], 4)):
        ax.plot(x, v, mk, color=c, ms=ms, mec="white", mew=0.3, zorder=z)
    ax.plot(x, mc, "D", mfc="none", mec=ACC_C, ms=MS["D"], mew=0.8, zorder=5)   # hollow, so markers behind it show
    if n == "mean":
        # labels sorted by value and pushed apart so they never overlap
        labs = sorted(((pi, INT_C), (po, EXT_C), (mc, ACC_C)), key=lambda t: -t[0])
        ys, SEP = [], 9
        for v, _ in labs:
            ys.append(min(v, ys[-1] - SEP) if ys else v)
        for (v, c), yl in zip(labs, ys):
            ax.text(x + 0.35, yl, f"{v:.0f}", color=c, fontsize=5.6, va="center", fontweight="bold")
ax.axvline(7.7, color="0.75", lw=0.5, ls=":")
ax.axhline(100, color="0.45", ls="--", lw=0.6, zorder=0)
ax.axhline(0, color="0.45", ls="-", lw=0.4, zorder=0)
ax.text(-0.5, 101.5, "before unlearning", fontsize=5.2, color="0.35", va="bottom")
ax.set_ylim(-15, 108)
ax.set_xlim(-0.6, 9.2)
ax.set_yticks([0, 50, 100])
ax.tick_params(axis="y", labelsize=5.2, length=2, pad=1)
ax.set_ylabel("% of base kept", fontsize=5.6, labelpad=1)
ax.set_xticks([i for i in range(8)] + [8.4])
ax.set_xticklabels([r[0] for r in rows] + ["mean"], rotation=40, ha="right", rotation_mode="anchor", fontsize=5.4)
ax.get_xticklabels()[-1].set_fontweight("bold")
ax.tick_params(axis="x", length=2, pad=1)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_linewidth(0.5)
leg = [Line2D([], [], color=INT_C, marker="o", ms=MS["o"] * 1.2, ls="none", label=r"probe, $\Delta_{\mathrm{int}}$"),
       Line2D([], [], color=EXT_C, marker="s", ms=MS["s"] * 1.2, ls="none", label=r"output, $\Delta_{\mathrm{ext}}$"),
       Line2D([], [], color=ACC_C, marker="D", mfc="none", mew=0.8, ms=MS["D"] * 1.2, ls="none", label="MCQ accuracy")]
# legend in the empty top-right corner, beside the title, so the plot can start right under the subtitle
lg = fig.legend(handles=leg, loc="upper right", bbox_to_anchor=(1 - 6 / 198, 1 - 6 / 156), ncol=1, borderpad=0,
                handlelength=1.0, fontsize=6.4, frameon=False, handletextpad=0.3, labelspacing=0.2, borderaxespad=0)
# equal white space above the plot (to the subtitle or legend) and below it (tick labels to the panel's bottom edge)
GAP, BG_BOTTOM, TITLE_X = 6 / 156, 3 / 156, 7 / 198
for _ in range(3):                                   # tick-label depth depends slightly on the axes size, so iterate
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    leg_y0 = min(inv.transform(lg.get_window_extent())[0, 1], inv.transform(st.get_window_extent())[0, 1])
    lab_y0 = min(inv.transform(t.get_window_extent())[0, 1] for t in ax.get_xticklabels())
    ylab_x0 = inv.transform(ax.yaxis.label.get_window_extent())[0, 0]
    p = ax.get_position()
    depth = p.y0 - lab_y0                            # tick labels below the axis
    y0 = BG_BOTTOM + GAP + depth
    x0 = p.x0 + (TITLE_X - ylab_x0)                  # the y-axis label starts where the title starts
    ax.set_position([x0, y0, p.x1 - x0, leg_y0 - GAP - y0])
fig.savefig("overleaf_acl/imgs/figure_1_right_clean.pdf")
fig.savefig("plots/figure_1_right_clean.png", dpi=300)
print("mean", [round(v, 1) for v in mean[1:4]])
