"""Control for robust_recovery.py: is the drop in significant models on Robust an effect or only fewer questions?
Per model and attack: rho(K_int, recovered) on the shortcut complement, and on 200 random 868-question subsets
of all 1,273 (the size of Robust): median rho and the share of draws with rho > 0 and p < 0.05.

Usage: ~/rtt_venv/bin/python -W ignore plots/rebuttal/robust_recovery_sizecheck.py   (repo root, on Newton)
Output: plots/rebuttal/robust_recovery_sizecheck.csv
"""
import sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ns = {}
exec(open("plots/rebuttal/robust_recovery.py", encoding="utf-8").read().split("rows = []")[0], ns)
frames, stats, GROUPS, ROBUST = ns["frames"], ns["stats"], ns["GROUPS"], ns["ROBUST"]
rng = np.random.default_rng(0)
DRAWS = [np.isin(np.arange(1273), rng.choice(1273, 868, replace=False)) for _ in range(200)]

rows = []
for kind in ("rtt", "fan"):
    for base, models in GROUPS.items():
        B = frames(kind, base)
        for m in models:
            d = frames(kind, m)
            if d is None or B is None:
                continue
            sub = lambda mask: stats(d[mask[d.index.values]], B, m, base)
            rand = [sub(k) for k in DRAWS]
            sc = sub(~ROBUST)
            rows.append(dict(attack=kind, model=m, rho_shortcut=sc["rho_rec"], p_shortcut=sc["p_rec"], n_shortcut=sc["n"],
                             rho_rand_med=np.median([r["rho_rec"] for r in rand]),
                             sig_rand=np.mean([(r["rho_rec"] > 0) & (r["p_rec"] < .05) for r in rand])))
            print(rows[-1], flush=True)
D = pd.DataFrame(rows)
D.to_csv("plots/rebuttal/robust_recovery_sizecheck.csv", index=False)
for kind, x in D.groupby("attack"):
    print(f"{kind}: expected significant models at Robust's size {x.sig_rand.sum():.1f}/{len(x)}, "
          f"shortcut complement significant {((x.rho_shortcut > 0) & (x.p_shortcut < .05)).sum()}/{len(x)}")
