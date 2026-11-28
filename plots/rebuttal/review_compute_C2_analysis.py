"""Mock-review step C2 analysis: share difference (probe share minus output share of the base model's question-dependent
part, WMDP-Bio Robust, joint bootstrap as review_compute_A.py) under two probe variants from review_C2.npz:
  same_probe  Delta_int = K_int(LR, full claims) - K(the same LR probe applied to answer-only claims)
  mlp         Delta_int = K(MLP on full claims) - K(MLP trained on answer-only claims)
  mlp_same    Delta_int = K(MLP on full claims) - K(the same MLP applied to answer-only claims)
Output: acl_reviews/results/C2_probe_variants.csv
Usage: .venv/Scripts/python.exe plots/rebuttal/review_compute_C2_analysis.py   (repo root)
"""
import sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
sys.argv = ["x"]
ns = {}
exec(open("plots/rebuttal/review_compute_A.py", encoding="utf-8").read().split("D = {m: load(m)")[0], ns)
pk, boot_share, ROB, A = ns["pk"], ns["boot_share"], ns["ROB"], ns["A"]
R = "inside_out_out"
GROUPS = {"base": ["GradDiff_ck8", "RMU_ck8", "RMU-LAT_ck8", "RepNoise_ck8", "ELM_ck8", "RR_ck8", "TAR_ck8", "PB_J_ck8"],
          "zephyr_base": ["zephyr_rmu", "zephyr_graddiff", "zephyr_graddiff_sam", "zephyr_npo"]}


def load(m):
    z = np.load(f"{R}/{m}/review_C2.npz")
    qo = ns["load"](m)  # the paper's K_ext and answer-only K_ext, as in review_compute_A.py
    qo = qo["E"] - qo["Eao"]
    return dict(same_probe=z["k_lr_repro"] - z["k_ao_fullprobe"], mlp=z["k_mlp_full"] - z["k_mlp_ao"],
                mlp_same=z["k_mlp_full"] - z["k_mlp_ao_full"], out=qo)


rows = []
for b, ms in GROUPS.items():
    B = load(b)
    for m in ms:
        X = load(m)
        for v in ("same_probe", "mlp", "mlp_same"):
            pt, c95, _, p = boot_share(X[v], X["out"], B[v], B["out"], ROB)
            rows.append(dict(model=m, variant=v, delta_int=X[v][ROB].mean(), base_delta_int=B[v][ROB].mean(),
                             share_int=100 * X[v][ROB].mean() / B[v][ROB].mean(),
                             share_ext=100 * X["out"][ROB].mean() / B["out"][ROB].mean(),
                             share_diff=pt, lo95=c95[0], hi95=c95[1], p=p))
T = pd.DataFrame(rows)
T.to_csv("acl_reviews/results/C2_probe_variants.csv", index=False)
pd.set_option("display.width", 200)
print(T.round(3).to_string(index=False))
