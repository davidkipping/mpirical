"""Information-content test: how well do DR4 mean XP coefficients (+ parallax) predict M_K of
isolated M dwarfs, compared with (a) the G-only locus G-K(M_G) used by the baseline, and
(b) a G + BP-RP colour-magnitude model?  Also builds a simple one-label (M_K) generative
model c(M_K) at 10 pc, estimates its intrinsic scatter covariance, and computes the Fisher
information for (M_K,A, M_K,B) of a blended binary.

Usage: python plans/xp_mk_regression_test.py 'plans/xp_data/goldp_*.csv'
"""
import sys, glob, json, numpy as np, pandas as pd
sys.path.insert(0, "plans"); from xp_io import load_mean
pat = sys.argv[1] if len(sys.argv) > 1 else "plans/xp_data/goldp_*.csv"
rng = np.random.default_rng(42)
gold = pd.read_csv("plans/xp_data/gold_subset.csv").set_index("source_id")
xp = load_mean(pat)
ids = [i for i in xp if i in gold.index and len(xp[i]["bp"]) == 51 and len(xp[i]["rp"]) == 55]
g = gold.loc[ids].copy()
g["MK"] = g.ks_m + 5*np.log10(g.parallax/100.0)
print(f"N stars with XP + labels: {len(g)}")

# ---- features --------------------------------------------------------------------------
C = np.array([np.r_[xp[i]["bp"], xp[i]["rp"]] for i in ids])            # 106 coefficients
scale = (g.parallax.values/100.0)**-2                                     # flux at 10 pc
Cabs = C*scale[:, None]
tot = C[:, :51].sum(1) + C[:, 51:].sum(1)
X_shape = C/tot[:, None]                                                  # flux-normalised shape
MG = g.MG.values; BPRP = g.bp_rp.values; GK = g.GK.values; MK = g.MK.values
eK = g.ks_msigcom.values

def ridge_cv(X, y, lam, k=5):
    idx = rng.permutation(len(y)); folds = np.array_split(idx, k); pred = np.empty_like(y)
    for f in folds:
        tr = np.setdiff1d(idx, f)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        Xt = (X[tr]-mu)/sd; Xv = (X[f]-mu)/sd
        A = np.c_[np.ones(len(tr)), Xt]; R = lam*np.eye(A.shape[1]); R[0, 0] = 0
        w = np.linalg.solve(A.T@A + R, A.T@y[tr]); pred[f] = np.c_[np.ones(len(f)), Xv]@w
    return pred

def stats(res):
    r = res - np.median(res)
    return dict(rms=float(np.sqrt(np.mean(res**2))), mad=float(1.4826*np.median(np.abs(r))),
                p95=float(np.percentile(np.abs(r), 95)))

def poly(*cols, deg=3):
    from itertools import combinations_with_replacement as cwr
    cols = [(c-c.mean())/c.std() for c in cols]; F = []
    for d in range(1, deg+1):
        for comb in cwr(range(len(cols)), d): F.append(np.prod([cols[j] for j in comb], 0))
    return np.array(F).T

results = {}
# (a) baseline: G-K from M_G only (cubic+ polynomial)
p = ridge_cv(poly(MG, deg=5), GK, 1e-6); results["G-locus: G-K(M_G)"] = stats(GK-p)
# (b) G-K from M_G and BP-RP
p = ridge_cv(poly(MG, BPRP, deg=4), GK, 1e-6); results["CMD: G-K(M_G, BP-RP)"] = stats(GK-p)
# (c) XP shape only (no absolute information) -> G-K
for lam in (1e-3, 1e-2, 1e-1, 1, 10):
    p = ridge_cv(X_shape, GK, lam); results[f"XP shape ridge lam={lam}"] = stats(GK-p)
# (d) XP shape + M_G (+ quadratic in top PCs)
U, S, Vt = np.linalg.svd((X_shape-X_shape.mean(0))/X_shape.std(0), full_matrices=False)
PC = U[:, :12]*S[:12]
Xq = np.c_[X_shape, poly(MG, deg=3), poly(*PC[:, :6].T, deg=2)]
for lam in (1e-2, 1e-1, 1, 10):
    p = ridge_cv(Xq, GK, lam); results[f"XP shape + M_G + quad PCs lam={lam}"] = stats(GK-p)
best = min((v["mad"], k) for k, v in results.items() if k.startswith("XP shape + M_G"))
# metallicity / CMD-offset proxy: residual of M_G about the BP-RP main-sequence locus
pms = ridge_cv(poly(BPRP, deg=5), MG, 1e-6); dMG = MG - pms
pd_ = ridge_cv(X_shape, dMG, 1.0)
results["CMD offset dM_G(BP-RP) predicted from XP shape"] = dict(
    corr=float(np.corrcoef(pd_, dMG)[0, 1]), sd_dMG=float(dMG.std()), resid_mad=stats(dMG-pd_)["mad"])
results["median Ks error"] = float(np.median(eK))
for k, v in results.items(): print(f"{k:55s} {v}")

# ---- one-label generative model c(M_K) at 10 pc (Cannon-like, quadratic -> quartic) -------
order = 4
t = (MK - 7.0)/2.0
D = np.vander(t, order+1, increasing=True)
Y = Cabs*10**(0.4*MK)[:, None]          # K-normalised spectrum; smooth in M_K
W, *_ = np.linalg.lstsq(D, Y, rcond=None)
Yres = Y - D@W
# intrinsic scatter covariance in K-normalised units (robust-ish: clip 5% worst)
nr = np.linalg.norm(Yres/Y.std(0), axis=1); keep = nr < np.percentile(nr, 95)
S_int = np.cov(Yres[keep].T)
def model(mk):
    tt = (mk-7.0)/2.0; return (np.vander(np.atleast_1d(tt), order+1, increasing=True)@W)[0]*10**(-0.4*mk)
def dmodel(mk, h=1e-3): return (model(mk+h)-model(mk-h))/(2*h)
def cov_model(mk): return S_int*10**(-0.8*mk)

# typical observational covariance (absolute units) for a star of given M_K: take nearest gold star
def cov_obs(mk):
    j = np.argmin(np.abs(MK-mk)); i = ids[j]
    from scipy.linalg import block_diag
    return block_diag(xp[i]["bp_cov"], xp[i]["rp_cov"])*scale[j]**2

def fisher(mkA, mkB, extra=()):
    J = np.c_[dmodel(mkA), dmodel(mkB)]
    Sig = cov_obs(-2.5*np.log10(10**(-0.4*mkA)+10**(-0.4*mkB))) + cov_model(mkA) + cov_model(mkB)
    F = J.T@np.linalg.solve(Sig, J)
    for (jac, var) in extra: F = F + np.outer(jac, jac)/var
    return F

def summarise(F):
    Ci = np.linalg.inv(F); sA, sB = np.sqrt(np.diag(Ci)); rho = Ci[0, 1]/(sA*sB)
    sdK = np.sqrt(Ci[0, 0]+Ci[1, 1]-2*Ci[0, 1]); return sA, sB, rho, sdK

print("\nFisher forecasts (one-label model, M_K,A = 6.5; intrinsic model scatter included)")
rows = []
for dK in (0.0, 0.5, 1.0, 2.0):
    mA = 6.5; mB = mA+dK
    fA = 10**(-0.4*mA); fB = 10**(-0.4*mB)
    jK = np.array([fA, fB])/(fA+fB)                            # d K_sys / d M_K,{A,B}
    sKsys2 = 0.02**2
    # per-component G: G_i = M_G(M_K,i) + DM with locus slope dM_G/dM_K and scatter
    sl = np.polyfit(MK, MG, 3); dGdK = lambda m: np.polyval(np.polyder(sl), m)
    sGloc = stats(MG - np.polyval(sl, MK))["mad"]
    eA = (np.array([dGdK(mA), 0.0]), sGloc**2 + 0.01**2)
    eB = (np.array([0.0, dGdK(mB)]), sGloc**2 + 0.01**2)
    # XP alone cannot be inverted at exact dK=0 if columns are identical -> regularise
    for name, extra in [("XP blend only", ()), ("XP + system Ks", ((jK, sKsys2),)),
                        ("G_A,G_B + locus only (baseline-like)", None),
                        ("XP + Ks + G_A,G_B", ((jK, sKsys2), eA, eB))]:
        if extra is None:
            F = np.outer(*[eA[0]]*2)/eA[1] + np.outer(*[eB[0]]*2)/eB[1]
        else:
            F = fisher(mA, mB, extra) + 1e-8*np.eye(2)
        sA, sB, rho, sdK = summarise(F)
        rows.append(dict(dK=dK, case=name, sig_MKA=sA, sig_MKB=sB, corr=rho, sig_dK=sdK))
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False))
R.to_csv("plans/fisher_forecast.csv", index=False)
json.dump(results, open("plans/xp_mk_regression_results.json", "w"), indent=1)
