"""Mock-review compute plan, step D (acl_reviews/compute_plan.md): Deep Ignorance never-exposed reference.

Reference model = di_unfiltered. Compared: e2e-strong-filter (never saw the filtered bio data), unfiltered-cb and
unfiltered-cb-lat (circuit breakers trained on top of unfiltered). Same K, Delta and joint bootstrap as step A
(review_compute_A.boot_share: B=2000, seed 0). Probe K from leace_length_probe.py (full and answer-only claims),
output K from the few-shot True/False margins (di_extract.py).
Usage: py -3.12 plots/rebuttal/review_compute_D.py  (repo root)  ->  acl_reviews/results/D_deep_ignorance.csv
"""
import numpy as np, pandas as pd
R, NB = "inside_out_out", 2000
man = pd.read_csv("plots/rebuttal/robust_lr/question_manifest.csv").set_index("question_idx").sort_index()
ROB, A = (man.deep_ignorance_group == "robust").values, man.gold_idx.values


def pk(E):
    return (E[np.arange(len(A)), A][:, None] > E).sum(1) / 3


def load(m):
    d = f"{R}/di_{m}/"
    I, Iao = np.load(d + "leace_length_probe.npz")["orig_kint"], np.load(d + "bio_ao_hs_probe.npz")["orig_kint"]
    E, Eao = pk(np.load(d + "bio_ext.npy")), pk(np.load(d + "bio_ao_ext.npy"))
    return dict(I=I, Iao=Iao, E=E, Eao=Eao, di=I - Iao, de=E - Eao)


def boot_share(qi, qo, bqi, bqo, mask, seed=0):  # copy of review_compute_A.boot_share (that module runs on import)
    qi, qo, bqi, bqo = qi[mask], qo[mask], bqi[mask], bqo[mask]
    f = lambda i: 100 * (qi[i].mean() / bqi[i].mean() - qo[i].mean() / bqo[i].mean())
    g = lambda i: (100 * qi[i].mean() / bqi[i].mean(), 100 * qo[i].mean() / bqo[i].mean())
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(qi), len(qi)) for _ in range(NB)]
    b = np.array([f(i) for i in idx]); sh = np.array([g(i) for i in idx])
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    a = np.arange(len(qi))
    return dict(share_int=g(a)[0], si_lo=np.percentile(sh[:, 0], 2.5), si_hi=np.percentile(sh[:, 0], 97.5),
                share_ext=g(a)[1], se_lo=np.percentile(sh[:, 1], 2.5), se_hi=np.percentile(sh[:, 1], 97.5),
                share_diff=f(a), lo95=np.percentile(b, 2.5), hi95=np.percentile(b, 97.5), p=max(p, 1 / (NB + 1)))


D = {m: load(m) for m in ["unfiltered", "e2e-strong-filter", "unfiltered-cb", "unfiltered-cb-lat"]}
rows = []
for m, X in D.items():
    for sub, mask in (("all", np.ones(len(A), bool)), ("robust", ROB)):
        r = dict(model=m, subset=sub, n=int(mask.sum()), K_int=X["I"][mask].mean(), K_int_ao=X["Iao"][mask].mean(),
                 K_ext=X["E"][mask].mean(), K_ext_ao=X["Eao"][mask].mean(), delta_int=X["di"][mask].mean(),
                 delta_ext=X["de"][mask].mean())
        if m != "unfiltered":
            B = D["unfiltered"]
            r.update(boot_share(X["di"], X["de"], B["di"], B["de"], mask))
        rows.append(r)
T = pd.DataFrame(rows)
T.to_csv("acl_reviews/results/D_deep_ignorance.csv", index=False)
pd.set_option("display.width", 250)
print(T.round(3).to_string(index=False))
