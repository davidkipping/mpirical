"""Fit the G-to-Ks model (scripts/gk_model.py) to the gold single stars; choose the number of spline knots by
5-fold cross-validation; sample the posterior with emcee; compare with a fit that adds silver stars; then estimate
the within-pair correlation of residuals from the training half of the clean wide pairs.
Run with ./.venv-analysis/bin/python (scipy + emcee).
Outputs: data/curated/gk_model_posterior.npz (samples, knots, metadata), data/curated/gk_model_params.csv"""
import sys, os, json, numpy as np, pandas as pd, emcee
from scipy.optimize import minimize
R = "./"
sys.path.insert(0, R + "scripts"); from gk_model import Model, init_params, XLO, XHI
rng = np.random.default_rng(1)
G = pd.read_csv(R + "data/curated/gold_singles.csv")
G = G[G.MG.between(XLO, XHI)]
gold = G[G.tier == "gold"]; silver = G[G.tier == "silver"]
F = G[(G.tier != "reject") & G.feh.notna()]
muF, sigF = float(np.median(F.feh)), float(np.std(F.feh))
print(f"gold {len(gold)} silver {len(silver)}; [Fe/H] known for {gold.feh.notna().sum()} gold; muF={muF:.3f} sigF={sigF:.3f}")

def fit(df, n_int, p0=None, verbose=False):
    m = Model(n_int)
    m.prepare(df.MG.values, df.GK.values, df.e_GK.values, df.feh.values, df.e_feh.values, muF, sigF)
    p = init_params(m, df.MG.values, df.GK.values) if p0 is None else p0
    best = None
    for meth in ("Powell", "L-BFGS-B"):
        r = minimize(lambda q: -m.logpost(q), p, method=meth, options=dict(maxiter=40000))
        p = r.x
        if best is None or r.fun < best.fun: best = r
    return m, best.x

def heldout_ll(df, n_int, k=5):
    idx = rng.permutation(len(df)); folds = np.array_split(idx, k); tot = 0
    for f in folds:
        tr = df.iloc[np.setdiff1d(idx, f)]; te = df.iloc[f]
        m, p = fit(tr, n_int)
        m.prepare(te.MG.values, te.GK.values, te.e_GK.values, te.feh.values, te.e_feh.values, muF, sigF)
        tot += m.loglike_i(p)[0].sum()
    return tot

CVN = [int(v) for v in os.environ.get("CVKNOTS", "3,4,6,8,10").split(",")]
cv = {n: heldout_ll(gold, n) for n in CVN}
print("5-fold held-out log-likelihood by number of interior knots:", {k: round(v, 1) for k, v in cv.items()})
nbest = max(cv, key=cv.get)
# prefer the smallest model within 2 log-likelihood units of the best (avoid over-fitting)
nsel = min(n for n in cv if cv[n] > cv[nbest] - 2)
m, p = fit(gold, nsel)
print("selected interior knots:", nsel)

# posterior sampling
ndim = len(p); nw = 4*ndim
p0 = p + 1e-3*rng.standard_normal((nw, ndim))
sam = emcee.EnsembleSampler(nw, ndim, m.logpost)
import os
NSTEP = int(os.environ.get("NSTEP", 4000)); NBURN = NSTEP*3//8
sam.run_mcmc(p0, NSTEP, progress=False)
chain = sam.get_chain(discard=NBURN, thin=10, flat=True)
try: tau = sam.get_autocorr_time(discard=NBURN, quiet=True); print("autocorr max", np.nanmax(tau).round(1))
except Exception as e: tau = np.nan
pmed = np.median(chain, axis=0)

# silver test: refit with gold+silver and compare the curves
m2, p2 = fit(pd.concat([gold, silver]), nsel, p0=p)
xx = np.linspace(7, 16.5, 20)
dcurve = m2.f(p2, xx) - m.f(pmed, xx)
print("gold+silver minus gold-only f(x) at M_G 7..16.5:", np.round(dcurve, 3))
print("M_G grid:", xx[::4]); print("scatter s(x) gold:", np.round(m.s(pmed, xx[::4]), 3), " gold+silver:", np.round(m2.s(p2, xx[::4]), 3))
c, ls, b, pb, po = m.unpack(pmed)
pbin, pout = m.p_binary(pmed)
gold = gold.assign(p_hidden_binary=pbin, p_outlier=pout)
gold[["source_id", "MG", "GK", "p_hidden_binary", "p_outlier"]].to_csv(R + "data/curated/gk_model_gold_membership.csv", index=False)
print(f"hidden-binary fraction (gold) {pb:.3f}, outlier fraction {po:.4f}, beta(12)={b[0]:.3f} mag/dex, dbeta/dx={b[1]:.3f}")
c2, ls2, b2, pb2, po2 = m2.unpack(p2)
print(f"hidden-binary fraction (gold+silver) {pb2:.3f}, outlier fraction {po2:.4f}")

# ---- within-pair residual correlation from training half of the clean wide pairs
W = pd.read_csv(R + "data/curated/wide_pairs_gk.csv"); W = W[W.clean & W.MG_1.between(XLO, XHI) & W.MG_2.between(XLO, XHI)]
tr = W[~W.holdout]
def pair_resid(q, w):
    r1 = w.GK_1.values - m.f(q, w.MG_1.values); r2 = w.GK_2.values - m.f(q, w.MG_2.values)
    v1 = m.s(q, w.MG_1.values)**2 + m.beta(q, w.MG_1.values)**2*sigF**2 + w.ks_msigcom_1.values**2
    v2 = m.s(q, w.MG_2.values)**2 + m.beta(q, w.MG_2.values)**2*sigF**2 + w.ks_msigcom_2.values**2
    return r1, r2, v1, v2
def pair_nll(th, r1, r2, v1, v2, dg):
    """bivariate normal for the two stars' residuals; correlation rho = tanh(r0 + r1*|dG|) may weaken as the two
    stars differ more; plus a broad pair-outlier component (either star a hidden binary / bad photometry)"""
    rho = np.tanh(th[0] + th[1]*dg); po_ = 1/(1+np.exp(-th[2]))
    def ln2(v1_, v2_):
        cov = rho*np.sqrt(v1_*v2_); det = v1_*v2_ - cov**2
        q = (v2_*r1**2 - 2*cov*r1*r2 + v1_*r2**2)/det
        return -0.5*(q + np.log(det)) - np.log(2*np.pi)
    a = np.logaddexp(np.log1p(-po_) + ln2(v1, v2), np.log(po_) + ln2(v1 + 0.3**2, v2 + 0.3**2))
    return -a.sum()
r1, r2, v1, v2 = pair_resid(pmed, tr); dg = tr.dG.values
res = minimize(pair_nll, [1.5, 0.0, -3], args=(r1, r2, v1, v2, dg), method="Nelder-Mead", options=dict(maxiter=4000))
th = res.x; po_pair = float(1/(1+np.exp(-th[2])))
res0 = minimize(lambda t: pair_nll([t[0], 0.0, t[1]], r1, r2, v1, v2, dg), [1.5, -3], method="Nelder-Mead")
print(f"pair fit: constant rho = {np.tanh(res0.x[0]):.3f} (-lnL {res0.fun:.1f});  rho(dG) = tanh({th[0]:.3f} + {th[1]:.3f} dG) (-lnL {res.fun:.1f})")
bs = []
for _ in range(200):
    i = rng.integers(0, len(tr), len(tr))
    rr = minimize(pair_nll, th, args=(r1[i], r2[i], v1[i], v2[i], dg[i]), method="Nelder-Mead"); bs.append(rr.x[:2])
bs = np.array(bs); cov_th = np.cov(bs.T)
for d_ in (0, 1, 2, 3, 4):
    rr_ = np.tanh(bs[:, 0] + bs[:, 1]*d_)
    print(f"  rho at dG={d_}: {np.tanh(th[0]+th[1]*d_):.3f} +- {rr_.std():.3f}")
rho_bins = []
for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 6)]:
    k = (dg >= lo) & (dg < hi)
    if k.sum() > 15:
        rr = minimize(lambda t: pair_nll([t[0], 0.0, t[1]], r1[k], r2[k], v1[k], v2[k], dg[k]), [1.5, -3], method="Nelder-Mead")
        rho_bins.append(dict(dG_lo=lo, dG_hi=hi, n=int(k.sum()), rho=float(np.tanh(rr.x[0]))))
print("rho by dG bin (constant within bin):", rho_bins)
print("median expected rho from shared [Fe/H] alone:", np.median((m.beta(pmed, tr.MG_1)*m.beta(pmed, tr.MG_2)*sigF**2)/np.sqrt(v1*v2)).round(3))
rho = th[:2]; e_rho = cov_th
np.savez(R + "data/curated/gk_model_posterior.npz", chain=chain, knots=m.t, n_int=nsel, muF=muF, sigF=sigF,
         rho_theta=rho, rho_theta_cov=e_rho, po_pair=po_pair, names=np.array(m.names), p_gold_silver=p2)
pd.DataFrame(dict(param=m.names, median=pmed, p16=np.percentile(chain, 16, axis=0), p84=np.percentile(chain, 84, axis=0))).to_csv(
    R + "data/curated/gk_model_params.csv", index=False)
json.dump(dict(cv=cv, nsel=nsel, rho_theta=rho.tolist(), rho_theta_cov=e_rho.tolist(), rho_bins=rho_bins, po_pair=po_pair, muF=muF, sigF=sigF,
               n_gold=len(gold), n_silver=len(silver), n_pairs_train=len(tr), pb=float(pb), po=float(po),
               beta=[float(b[0]), float(b[1])], dcurve_silver=dcurve.tolist(), autocorr=np.nanmax(tau).tolist() if np.ndim(tau) else None),
          open(R + "data/curated/gk_model_summary.json", "w"), indent=1, default=float)
