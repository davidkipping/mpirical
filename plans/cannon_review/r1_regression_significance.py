"""Review check 1: is XP's single-star M_K scatter significantly better than G + BP-RP?
Nested CV (lambda chosen inside the training folds), repeated fold splits, paired bootstrap
of the robust-scatter difference, and the 2MASS-error floor.
Run from project root: .venv/bin/python plans/cannon_review/r1_regression_significance.py"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "plans"); from xp_io import load_mean
from itertools import combinations_with_replacement as cwr
gold = pd.read_csv("plans/xp_data/gold_subset.csv").set_index("source_id")
xp = load_mean("plans/xp_data/goldp_*.csv")
ids = [i for i in xp if i in gold.index and len(xp[i]["bp"]) == 51 and len(xp[i]["rp"]) == 55]
g = gold.loc[ids]; C = np.array([np.r_[xp[i]["bp"], xp[i]["rp"]] for i in ids])
Xs = C/(C.sum(1))[:, None]; MG = g.MG.values; BPRP = g.bp_rp.values; GK = g.GK.values
rc = np.array([max(xp[i]["bp_rchi2"], xp[i]["rp_rchi2"]) for i in ids])
print("N =", len(ids), " gold cuts: plx>40, RUWE<1.2, ipd_frac_multi_peak=0, Ks qual A (no NSS / neighbour cuts)")
def poly(*cols, deg=3):
    cols = [(c-c.mean())/c.std() for c in cols]; F = []
    for d in range(1, deg+1):
        for comb in cwr(range(len(cols)), d): F.append(np.prod([cols[j] for j in comb], 0))
    return np.array(F).T
def fit(Xtr, ytr, Xv, lam):
    mu, sd = Xtr.mean(0), Xtr.std(0)+1e-12; A = np.c_[np.ones(len(ytr)), (Xtr-mu)/sd]
    R = lam*np.eye(A.shape[1]); R[0, 0] = 0; w = np.linalg.solve(A.T@A+R, A.T@ytr)
    return np.c_[np.ones(len(Xv)), (Xv-mu)/sd]@w
mad = lambda r: 1.4826*np.median(np.abs(r-np.median(r)))
def nested(X, y, lams, rng, k=5):
    idx = rng.permutation(len(y)); folds = np.array_split(idx, k); pred = np.empty_like(y)
    for f in folds:
        tr = np.setdiff1d(idx, f); best = None
        for lam in lams:                                   # inner CV on training part only
            ii = rng.permutation(tr); inner = np.array_split(ii, 4); p = np.empty(len(y))
            for h in inner: p[h] = fit(X[np.setdiff1d(ii, h)], y[np.setdiff1d(ii, h)], X[h], lam)
            s = mad(y[tr]-p[tr]);  best = (s, lam) if best is None or s < best[0] else best
        pred[f] = fit(X[tr], y[tr], X[f], best[1])
    return pred
XP = Xs; CMD = poly(MG, BPRP, deg=4); XPMG = np.c_[Xs, poly(MG, deg=3)]
res = {k: [] for k in ("XP", "XP+MG", "CMD")}; d = []
for rep in range(10):
    rng = np.random.default_rng(rep)
    rx = GK-nested(XP, GK, [1e-2, 1e-1, 1, 10], rng); rxm = GK-nested(XPMG, GK, [1e-2, 1e-1, 1, 10], rng)
    rcm = GK-nested(CMD, GK, [1e-6], rng)
    res["XP"].append(mad(rx)); res["XP+MG"].append(mad(rxm)); res["CMD"].append(mad(rcm))
    if rep == 0: R0 = (rx, rxm, rcm)
for k, v in res.items(): print(f"nested-CV robust sd {k:6s}: {np.mean(v):.4f} +- {np.std(v):.4f} (10 fold splits)")
rx, rxm, rcm = R0; rng = np.random.default_rng(1); bs = []
for _ in range(4000):
    j = rng.integers(0, len(rx), len(rx)); bs.append(mad(rcm[j]) - mad(rx[j]))
bs = np.array(bs); print(f"paired bootstrap: MAD(CMD) - MAD(XP) = {mad(rcm)-mad(rx):.4f}, 68% [{np.percentile(bs,16):.4f},{np.percentile(bs,84):.4f}],"
      f" 95% [{np.percentile(bs,2.5):.4f},{np.percentile(bs,97.5):.4f}], P(<=0) = {(bs<=0).mean():.3f}")
for name, r in (("XP", rx), ("CMD", rcm)):
    print(f"{name}: rms {np.sqrt(np.mean(r**2)):.3f}, frac |r|>0.15: {(np.abs(r-np.median(r))>0.15).mean():.3f}")
eK = np.median(g.ks_msigcom); print(f"median Ks err {eK:.3f}: intrinsic XP ~ {np.sqrt(max(mad(rx)**2-eK**2,0)):.3f}, CMD ~ {np.sqrt(mad(rcm)**2-eK**2):.3f}")
# where do XP outliers live?  rchi2 vs |resid|
big = np.abs(rx-np.median(rx)) > 0.2
print(f"XP outliers |r|>0.2: N={big.sum()}, median rchi2 {np.median(rc[big]):.1f} vs others {np.median(rc[~big]):.1f}; median G {np.median(g.phot_g_mean_mag.values[big]):.1f}")
# also: ridge on raw shape with ALL 420 -> leakage check: ridge_cv in the plan standardises inside folds (OK) but picks min over lambdas on test folds
