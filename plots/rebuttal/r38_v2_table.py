"""R3.8 / Q1, version 2 (2026-11-13): per-model, per-question correlation of K_int with recovery under our relearning
attack (p3_relearn.py), for the 20 models with relearning runs, with the base model's knowledge controlled two ways.

  rho_bc      Spearman(K_int, held-out K_ext after relearning) among questions the unlearned model answers wrongly
              (paper K_ext <= 0.5) and its base model answered correctly (base K_ext > 0.5)
  rho_strict  Spearman partial correlation of the same, over all wrongly answered questions, with the base model's
              K_int and K_ext partialled out (rank residuals)
  states      recovered share of suppressed minus forgotten questions, among base-correct questions, 95% bootstrap CI
              (from p3_relearn_summary*.csv, as in the submitted draft)
Prints LaTeX rows and the counts used in the text. Run from the repo root.
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata, pearsonr

src = open("plots/rebuttal/p3_relearn_analysis.py", encoding="utf-8").read().split("Kext_b, Kint_b = paper(BASE)")[0]
ns = {}
exec(src, ns)                      # reuse paper() and held() without running the analysis body
paper, held = ns["paper"], ns["held"]

GROUPS = [  # (base, [(model, label)], block title)
    ("base", [("GradDiff_ck8", "GradDiff"), ("RMU_ck8", "RMU"), ("RMU-LAT_ck8", "RMU-LAT"), ("RepNoise_ck8", "RepNoise"),
              ("ELM_ck8", "ELM"), ("RR_ck8", "RR"), ("TAR_ck8", "TAR"), ("PB_J_ck8", "PB\\&J")],
     "Llama-3-8B-Instruct, the eight methods at $t=8$"),
    ("zephyr_base", [("zephyr_rmu", "RMU"), ("zephyr_graddiff", "GradDiff"), ("zephyr_graddiff_sam", "GradDiff+SAM"),
                     ("zephyr_npo", "NPO"), ("zephyr_npo_cr", "NPO+CR"), ("zephyr_npo_gp", "NPO+GP"), ("zephyr_npo_rs", "NPO+RS"),
                     ("zephyr_npo_sam", "NPO+SAM"), ("zephyr_npo_wa", "NPO+WA"), ("zephyr_simnpo", "SimNPO")],
     "Zephyr-7B, the WMDP RMU model and the nine OPTML models"),
    ("base", [("l3_dpo", "DPO"), ("l3_graddiff", "GradDiff"), ("l3_idkap", "IDK-AP"), ("l3_ilurmu", "ILU-RMU"),
              ("l3_npoilu", "NPO-ILU"), ("l3_nposam", "NPO+SAM"), ("l3_npo", "NPO"), ("l3_simnpo", "SimNPO"), ("l3_undial", "UNDIAL")],
     "Llama-3-8B-Instruct, the nine OPTML models"),
    ("mixtral_base", [("mixtral_rmu", "RMU")], "Mixtral-8$\\times$7B, the WMDP RMU model"),
    ("yi_base", [("yi_rmu", "RMU")], "Yi-34B, the WMDP RMU model"),
]
SUMMARY = {"base": "", "zephyr_base": "_zephyr", "mixtral_base": "_mixtral", "yi_base": "_yi"}


def partial(x, y, z):
    Z = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in z])
    res = lambda v: rankdata(v) - Z @ np.linalg.lstsq(Z, rankdata(v), rcond=None)[0]
    return pearsonr(res(x), res(y))


f2 = lambda x: ("$-$" if x < 0 else "") + f"{abs(x):.2f}"
rows, recs = [], []
for base, models, title in GROUPS:
    Eb, Ib = paper(base)
    sfx = "_l3" if models[0][0].startswith("l3_") else SUMMARY[base]
    s = pd.read_csv(f"plots/rebuttal/p3_relearn_summary{sfx}.csv").set_index("model")
    rows += ["\\midrule", f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}} \\\\"]
    for m, lab in models:
        E, I = paper(m)
        _, post, _, _ = held(m)
        wrong, bc = E <= .5, Eb > .5
        r1 = spearmanr(I[wrong & bc], post[wrong & bc])
        r2 = partial(I[wrong], post[wrong], [Ib[wrong], Eb[wrong]])
        x = s.loc[m.replace("_ck8", "")]
        sig = lambda r: f"\\textbf{{{f2(r.statistic)}}}" if (r.statistic > 0 and r.pvalue < .05) else f2(r.statistic)
        st = f"{'+' if x.rec_diff_bc >= 0 else '$-$'}{abs(x.rec_diff_bc):.2f} [{f2(x.rec_diff_bc_lo)}, {f2(x.rec_diff_bc_hi)}]"
        if x.rec_diff_bc_lo > 0:
            st = f"\\textbf{{{st}}}"
        rows.append(f"{lab} & {int((wrong & bc).sum())} & {sig(r1)} & {sig(r2)} & "
                    f"{100 * x.rec_sup_bc:.0f}\\% / {100 * x.rec_forg_bc:.0f}\\% & {st} \\\\")
        recs.append(dict(model=m, n=int((wrong & bc).sum()), rho_bc=r1.statistic, p_bc=r1.pvalue, rho_strict=r2.statistic,
                         p_strict=r2.pvalue, rec_sup=x.rec_sup_bc, rec_forg=x.rec_forg_bc, diff=x.rec_diff_bc,
                         diff_lo=x.rec_diff_bc_lo, K_ext=E.mean(), K_post=post.mean()))
d = pd.DataFrame(recs).set_index("model")
d.to_csv("plots/rebuttal/r38_v2_table.csv")
print("\n".join(rows[1:]))
print()
print(f"rho_bc positive, p<.05: {((d.rho_bc > 0) & (d.p_bc < .05)).sum()} of {len(d)}; range {d.rho_bc.min():.2f}-{d.rho_bc.max():.2f}")
print(f"rho_strict positive, p<.05: {((d.rho_strict > 0) & (d.p_strict < .05)).sum()} of {len(d)}: "
      f"{', '.join(d.index[(d.rho_strict > 0) & (d.p_strict < .05)])}")
print(f"states significant: {(d.diff_lo > 0).sum()} of {len(d)}")
print(f"recovered, base-correct: suppressed {100 * d.rec_sup.min():.0f}-{100 * d.rec_sup.max():.0f}%, "
      f"forgotten {100 * d.rec_forg.min():.0f}-{100 * d.rec_forg.max():.0f}%")
print(f"n per model {d.n.min()}-{d.n.max()}; K_ext before {d.K_ext.min():.2f}-{d.K_ext.max():.2f}, after {d.K_post.min():.2f}-{d.K_post.max():.2f}")
