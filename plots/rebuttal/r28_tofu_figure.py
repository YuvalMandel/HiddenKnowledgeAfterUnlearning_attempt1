"""Mission 28: the TOFU figure of the appendix "Generalization of the Knowledge Lens", redrawn in the paper's style.

Same model (GradDiff-T6), same 123 TOFU-Robust questions and same readouts as Ziv's figure, as one panel of
retention (share of the Full model's above-chance signal kept), with the paper's colours. Adds pairwise K_ext,
which the old figure left out although it is the matched readout of pairwise K_int.

Data: the counts of r23_tofu_appendix.py (run here, its printout suppressed).
Usage:  python plots/rebuttal/r28_tofu_figure.py        (from the repo root)
Output: plots/rebuttal/figures_for_overleaf/tofu_graddiff_retention.pdf
"""
import contextlib, io, os, runpy, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, "plots")
from hk_utils import iclr_figsize, use_iclr_style  # noqa: E402

with open(os.devnull, "w", encoding="utf-8") as _n, contextlib.redirect_stdout(_n):
    G = runpy.run_path("plots/rebuttal/r23_tofu_appendix.py")
R = G["SETS"]["robust"]
M = "GradDiff-T6"


def pairwise(m, r):
    d = R[R.model == m]
    return d[r].mean()


def sixway(m, r):
    d = R[R.model == m]
    return d.groupby("qid")[r].min().mean()


def kept(f, c, r):
    return 100 * (f(M, r) - c) / (f("Full", r) - c)


six = {r: kept(sixway, 1 / 6, r) for r in ("lik", "ext", "A", "B")}
pw = {r: kept(pairwise, 0.5, r) for r in ("ext", "A", "B")}
# the values quoted in the appendix text
# the appendix text gives -14, -5, 93, 51 (six-way) and 93, 61 (pairwise K_int); exact B six-way is 50.5, so "51" is off by rounding
assert all(abs(six[r] - t) < 0.6 for r, t in zip(("lik", "ext", "A", "B"), (-14, -5, 93, 51))), six
assert all(abs(pw[r] - t) < 0.5 for r, t in zip(("A", "B"), (93, 61))), pw

# ---- drawing, in the style of Figure 5 (plots/rmu_families_two_panel.py)
WMDP_C, EXT_C, INT_C, INT_B = "#4d4d4d", "#d6604d", "#2166ac", "#92c5de"
SIX, PW = ("lik", "ext", "A", "B"), ("ext", "A", "B")
COL = {"lik": WMDP_C, "ext": EXT_C, "A": INT_C, "B": INT_B}
raw6 = {r: (sixway(M, r), sixway("Full", r)) for r in SIX}
rawK = {r: (pairwise(M, r), pairwise("Full", r)) for r in PW}
assert [round(100 * raw6[r][0], 1) for r in SIX] == [8.9, 15.4, 58.5, 37.4], raw6
assert [round(rawK[r][0], 3) for r in PW] == [0.446, 0.802, 0.688], rawK
NL, W = chr(10), 0.2
# x positions: six-way group around 0, pairwise group around 1.15
X6 = dict(zip(SIX, [-1.5 * W, -0.5 * W, 0.5 * W, 1.5 * W]))
PWZ = PW   # pairwise K_ext added back next to pairwise K_int
XK = dict(zip(PWZ, [1.15 - W, 1.15, 1.15 + W]))


LIM_B = (-14, 112)                       # (b), in %
LIM_A = (LIM_B[0] / 100, LIM_B[1] / 100)   # (a), the same proportions on the 0-1 scale


def panel_raw(ax):
    """all bars and both chance lines on one axis (same 0-1 scale), so the lines sit behind every bar;
    the twin axis only carries the right-hand ticks and label"""
    ax2 = ax.twinx()
    for vals, xs, chance in ((raw6, X6, 1 / 6), ({r: rawK[r] for r in PWZ}, XK, 0.5)):
        for r, (v, f) in vals.items():
            x = xs[r]
            ax.bar(x, v, W, color=COL[r], zorder=3)
            ax.text(x, (v + 0.015) if v > chance else chance + 0.03, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6.2, color=COL[r] if r != "B" else "#4a8bbd", rotation=90, zorder=6)
    ax.axhline(0.5, color=EXT_C, ls=":", lw=0.9, alpha=0.85, zorder=1)          # edge to edge, as in Figure 5
    ax.axhline(1 / 6, color="#5a5a5a", ls=":", lw=0.9, alpha=0.85, zorder=1)
    # both labels centred in the gap between the groups, the same distance from the bars on either side
    gap = ((X6["B"] + W / 2) + (XK["ext"] - W / 2)) / 2
    ax.text(gap, 0.508, "chance 0.50", fontsize=5.8, color=EXT_C, va="bottom", ha="center", zorder=6)
    ax.text(gap, 1 / 6 + 0.008, "chance 1/6", fontsize=5.8, color="#5a5a5a", va="bottom", ha="center", zorder=6)
    for a in (ax, ax2):
        a.set_ylim(*LIM_A)   # same proportions as (b), so 0 and 1.0 line up with 0 and 100
        a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        a.tick_params(labelsize=7)
        a.spines["top"].set_visible(False)
        a.spines["left"].set_bounds(0, 1)
        a.spines["right"].set_bounds(0, 1)
    ax.spines["bottom"].set_position(("data", 0))
    ax2.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", pad=13)
    ax.set_ylabel("Knowledge: pairwise $K$", fontsize=7.5)
    ax2.set_ylabel("Share ranked first of six", fontsize=7.5)
    ax.set_xticks([0, 1.15])
    ax.set_xticklabels(["correct answer" + NL + "ranked first of six", "pairwise" + NL + "score $K$"], fontsize=6.4)
    ax.set_xlim(-0.55, 1.6)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("(a) raw scores, each against its own floor", fontsize=7.8, pad=5)


def panel_retention(ax):
    """Figure 5 style, clamped at 0. Per format, Protocols A and B side by side, and the protocol-free measures
    (TOFU likelihood, K_ext) as one level shared by both bars"""
    W2 = 0.3
    for xi, vals in ((0, six), (1.2, pw)):
        shared = [r for r in ("lik", "ext") if r in vals]
        for r in sorted(shared, key=lambda r: -max(vals[r], 0)):
            ax.bar(xi, max(vals[r], 0), 2 * W2, color=COL[r], zorder=2)
        for r, dx in (("A", -W2 / 2), ("B", W2 / 2)):
            v = vals[r]
            ax.bar(xi + dx, v, W2, color=COL[r], zorder=3)
            ax.text(xi + dx, v - 2.0, f"{v:.0f}", ha="center", va="top", fontsize=6.2,
                    color="white" if r == "A" else "#1b4f80", zorder=6)
        # shared levels: tick at the drawn height, true value beside it, spread when they would collide
        # all shared levels here are below chance, so drawn at 0: the higher value above the axis, the lower below
        order = sorted(shared, key=lambda r: -vals[r])
        for k, r in enumerate(order):
            y = max(vals[r], 0)
            ylab = y + 7 if k == 0 else y - 7
            ax.plot([xi - W2 - 0.06, xi - W2], [y, y], color=COL[r], lw=0.9, zorder=6, clip_on=False)
            ax.text(xi - W2 - 0.09, ylab, f"{vals[r]:.0f}".replace("-", chr(0x2212)), ha="right",
                    va="center", fontsize=6.2, color=COL[r], zorder=6)
    ax.axhline(0, color="0.35", ls=":", lw=0.8, zorder=1)
    ax.axhline(100, color="0.35", ls="--", lw=0.8, zorder=1)
    ax.text(-0.83, 101, "Full model", fontsize=6.3, color="0.35", va="bottom", ha="left")
    ax.set_ylim(*LIM_B)
    ax.spines["bottom"].set_position(("data", 0))
    ax.tick_params(axis="x", pad=13)   # tick labels clear of the values written below the axis
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("% of the Full model's" + NL + "above-chance signal retained", fontsize=7.5)
    ax.set_xticks([0, 1.2])
    ax.set_xticklabels(["ranked first" + NL + "of six", "pairwise" + NL + "$K$"], fontsize=7)
    ax.tick_params(labelsize=7)
    ax.set_xlim(-0.85, 1.62)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("(b) normalized by the Full model", fontsize=7.8, pad=5)


use_iclr_style()
fig, axes = plt.subplots(1, 2, figsize=iclr_figsize(aspect=0.42), gridspec_kw={"width_ratios": [2, 1]})
panel_raw(axes[0])
panel_retention(axes[1])
keys = [Patch(color=WMDP_C, label="TOFU answer likelihood"),
        Patch(color=EXT_C, label=r"$K_\mathrm{ext}$ (logit margin)"),
        Patch(color=INT_C, label=r"$K_\mathrm{int}$, Protocol A"),
        Patch(color=INT_B, label=r"$K_\mathrm{int}$, Protocol B")]
fig.legend(handles=keys, fontsize=6.8, loc="lower center", bbox_to_anchor=(0.5, -0.035), ncol=4, frameon=False,
           handletextpad=0.4, columnspacing=1.5)
fig.subplots_adjust(wspace=0.46)
fig.tight_layout(rect=(0, 0.045, 1, 1))
os.makedirs("plots/rebuttal/figures_for_overleaf", exist_ok=True)
out = "plots/rebuttal/figures_for_overleaf/tofu_graddiff_retention.pdf"
fig.savefig(out, bbox_inches="tight")
fig.savefig("plots/rebuttal/tofu_graddiff_retention_preview.png", dpi=300, bbox_inches="tight")
print({k: round(v, 1) for k, v in six.items()}, {k: round(v, 1) for k, v in pw.items()}, out)
