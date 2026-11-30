"""ISCOL 2026 poster figures, drawn at true A0 size (338 mm = one poster column's inner width) with transparent
backgrounds so they sit on the poster's grey bubbles. Same visual language as Figure 1's right panel: blue = probe
(K_int), red = output (K_ext), dark grey = WMDP accuracy, pale blue band = the gap.

Numbers: post-rebuttal paper (overleaf_rebuttal). Trajectory from v6_k_trajectory_mean.csv; item states from
Table "Item-level states after unlearning"; RMU families from rmu_families_two_panel.pdf panel (b) and
wmdp_cyber_knowledge_lens_side_by_side.pdf panel (b).

Usage:  python plots/iscol_poster_figs.py   (repo root)
Output: overleaf_iscol_poster/imgs/fig_{trajectory,states,replicates}.pdf
"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = "overleaf_iscol_poster/imgs"
MM = 1 / 25.4
W = 338
INT_C, EXT_C, ACC_C, BAND, INK, GREY = "#2166ac", "#d6604d", "#4d4d4d", "#c6dbef", "#1e1e1e", "#6b6b6b"
FS, FS_S = 30, 26                                   # poster body is ~34 pt
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "pdf.fonttype": 42, "font.size": FS,
                     "axes.edgecolor": "0.45", "axes.linewidth": 1.6, "xtick.major.width": 1.6,
                     "ytick.major.width": 1.6, "xtick.major.size": 8, "ytick.major.size": 8,
                     "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "savefig.transparent": True})
KI, KE = r"$K_{\mathrm{int}}$", r"$K_{\mathrm{ext}}$"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_facecolor("none")


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    print("wrote", f"{OUT}/{name}.pdf")


# ───────────── trajectory: mean over the 8 methods, min-max band
rows = list(csv.DictReader(open("plots/v6_k_trajectory_mean.csv")))
get = lambda ax_, col: [float(r[col]) for r in rows if r["axis"].endswith(ax_ + "}$")]   # "\text" also contains "ext"
x = list(range(9))
fig, ax = plt.subplots(figsize=(W * MM, 125 * MM))
fig.subplots_adjust(left=0.13, right=0.86, bottom=0.235, top=0.97)
ki, ke = get("int", "mean"), get("ext", "mean")
ax.fill_between(x, ke, ki, color=BAND, lw=0, zorder=1)
for v, lo, hi, c in ((ki, get("int", "min"), get("int", "max"), INT_C), (ke, get("ext", "min"), get("ext", "max"), EXT_C)):
    ax.fill_between(x, lo, hi, color=c, alpha=0.10, lw=0, zorder=0)
    ax.plot(x, v, "-o", color=c, lw=4, ms=13, mec="white", mew=2, zorder=3)
ax.axhline(0.5, color=GREY, ls=":", lw=2)
ax.text(8.25, 0.5, "chance", color=GREY, fontsize=FS_S, va="center")
ax.text(8.25, ki[-1], KI, color=INT_C, va="center", fontweight="bold")
ax.text(8.25, ke[-1], KE, color=EXT_C, va="center", fontweight="bold")
ax.annotate("", xy=(8.0, ki[-1]), xytext=(8.0, ke[-1]), annotation_clip=False,
            arrowprops=dict(arrowstyle="<->", lw=2.2, color=INK, shrinkA=6, shrinkB=6))
ax.text(7.85, (ki[-1] + ke[-1]) / 2, f"gap {100 * (ki[-1] - ke[-1]):.1f} pts", ha="right", va="center", fontsize=FS_S)
ax.text(0.25, 0.835, f"base gap {100 * (ki[0] - ke[0]):.1f} pts", ha="left", va="center", fontsize=FS_S)
ax.set_xticks(x, ["base"] + [str(i) for i in x[1:]])
ax.set_xlabel("unlearning checkpoint")
ax.set_ylabel("mean pairwise $K$")
ax.set_ylim(0.46, 0.86)
ax.set_yticks([0.5, 0.6, 0.7, 0.8])
ax.set_xlim(-0.3, 8.0)
clean(ax)
save(fig, "fig_trajectory")

# ───────────── item states: base + 8 methods, stacked horizontal bars
STATES = [  # name, Retained, Suppressed, Forgotten, Lucky   (Table: item-level states at t=8)
    ("Base", 73.9, 8.9, 11.3, 5.9), ("GradDiff", 56.2, 21.8, 12.0, 9.9), ("RMU", 44.9, 25.8, 13.1, 16.3),
    ("RMU-LAT", 45.9, 25.5, 11.9, 16.7), ("RepNoise", 37.8, 31.3, 14.8, 16.1), ("ELM", 46.7, 28.0, 13.0, 12.3),
    ("RR", 48.2, 25.8, 10.8, 15.2), ("TAR", 46.5, 26.9, 15.2, 11.4), ("PB&J", 42.7, 27.5, 14.5, 15.4)]
# order: suppressed and forgotten first, so the two numbers that matter share a left edge
SEG = [("Suppressed", 2, INT_C, "white"), ("Forgotten", 3, ACC_C, "white"),
       ("Retained", 1, "#c9ced6", INK), ("Lucky", 4, "#ebe6dc", INK)]
fig, ax = plt.subplots(figsize=(W * MM, 165 * MM))
fig.subplots_adjust(left=0.19, right=0.99, bottom=0.03, top=0.87)
ys = [0] + [i + 0.6 for i in range(1, len(STATES))]   # a gap separates the base model from the methods
for y, row in zip(ys, STATES):
    left = 0
    for name, k, c, tc in SEG:
        v = row[k]
        ax.barh(y, v, left=left, color=c, height=0.78, lw=0)
        if k in (2, 3):
            ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", color=tc, fontsize=FS_S, fontweight="bold")
        left += v
ax.set_yticks(ys, [r[0] for r in STATES])
ax.get_yticklabels()[0].set_fontweight("bold")
ax.tick_params(axis="y", length=0)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xticks([])
for s in ax.spines.values():
    s.set_visible(False)
ax.set_facecolor("none")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in SEG],
           labels=[n for n, *_ in SEG], loc="upper center", ncol=4, frameon=False, fontsize=FS_S,
           handlelength=1.0, columnspacing=1.2, handletextpad=0.4, bbox_to_anchor=(0.58, 1.0))
save(fig, "fig_states")

# ───────────── replicates: 3 RMU families x 2 domains, % of each base's above-chance signal kept
FAM = [  # domain, model, accuracy, K_ext, K_int
    ("Bio", "Zephyr", 16, 27, 55), ("Bio", "Mixtral", 18, 22, 56), ("Bio", "Yi-34B", 11, 0, 54),
    ("Cyber", "Zephyr", 17, 44, 90), ("Cyber", "Mixtral", 21, 19, 81), ("Cyber", "Yi-34B", 16, 0, 79)]
xs = [0, 1, 2, 3.6, 4.6, 5.6]
fig, ax = plt.subplots(figsize=(W * MM, 150 * MM))
fig.subplots_adjust(left=0.15, right=0.99, bottom=0.25, top=0.84)
for xx, (_, _, acc, ke_, ki_) in zip(xs, FAM):
    ax.plot([xx, xx], [ke_, ki_], color=BAND, lw=26, solid_capstyle="butt", zorder=1)
    ax.plot(xx, acc, "D", mfc="none", mec=ACC_C, mew=3, ms=15, zorder=4)
    ax.plot(xx, ke_, "s", color=EXT_C, ms=19, mec="white", mew=2, zorder=5)
    ax.plot(xx, ki_, "o", color=INT_C, ms=21, mec="white", mew=2, zorder=6)
    ax.text(xx + 0.2, ki_, f"{ki_}", color=INT_C, va="center", fontsize=FS_S, fontweight="bold")
ax.axhline(100, color=GREY, ls="--", lw=2)
ax.axhline(0, color=GREY, ls=":", lw=2)
ax.text(5.95, 101, "before unlearning", color=GREY, fontsize=FS_S, ha="right", va="bottom")
ax.text(-0.45, -3, "chance", color=GREY, fontsize=FS_S, va="top")
ax.axvline(2.8, color="0.7", lw=1.6)
for xc, lab in ((1, "WMDP-Bio"), (4.6, "WMDP-Cyber")):
    ax.text(xc, -34, lab, ha="center", va="top", fontweight="bold")
ax.set_xticks(xs, [f[1] for f in FAM], fontsize=FS_S)
ax.set_ylim(-14, 110)
ax.set_yticks([0, 50, 100])
ax.set_xlim(-0.5, 6.1)
ax.set_ylabel("% of base signal kept")
clean(ax)
fig.legend(handles=[Line2D([], [], marker="o", ls="none", color=INT_C, ms=19, label=f"probe {KI}"),
                    Line2D([], [], marker="s", ls="none", color=EXT_C, ms=17, label=f"output {KE}"),
                    Line2D([], [], marker="D", ls="none", mfc="none", mec=ACC_C, mew=3, ms=14, label="WMDP accuracy")],
           loc="upper center", ncol=3, frameon=False, fontsize=FS_S, handletextpad=0.2, columnspacing=1.4,
           bbox_to_anchor=(0.57, 1.0))
save(fig, "fig_replicates")
