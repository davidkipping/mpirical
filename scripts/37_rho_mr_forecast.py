"""Forecast: how well can N stars with a dynamical mass, a measured radius and M_K constrain rho_MR, the correlation
between a star's mass deviation and its radius deviation from the M_K relations?

Simulation model, per star (all in natural-log units, so 0.03 = 3%):
    (eps_M, eps_R) ~ N(0, [[sM^2, rho sM sR], [rho sM sR, sR^2]])        intrinsic scatter (what we want)
    d_M = eps_M + n_M + aM*n_K ,  d_R = eps_R + n_R + aR*n_K              observed deviations from the relations
with measurement noise n_M ~ N(0, eM), n_R ~ N(0, eR), and an M_K error n_K ~ N(0, eK) that moves both predictions
(aM = dlnM/dM_K ~ -0.21, aR = dlnR/dM_K ~ -0.20 near M_K = 6-7). The relations themselves are taken as known (the big
samples fix them), and sM, sR as known (types A and B/C fix them); a run with sM, sR free is also reported.
For each scenario we simulate 400 data sets, compute the posterior of rho on a grid (flat prior on -1..1), and report
the median posterior standard deviation and the median 95% interval width.
Writes data/curated/rho_mr_forecast.csv."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
sM, sR, aM, aR = 0.028, 0.030, -0.21, -0.20
grid = np.linspace(-0.995, 0.995, 399)

def loglike_grid(dM, dR, eM, eR, eK, sM_=sM, sR_=sR):
    # covariance of (d_M, d_R) for each star and each grid rho
    vM = sM_**2 + eM**2 + (aM*eK)**2; vR = sR_**2 + eR**2 + (aR*eK)**2
    c0 = aM*aR*eK**2
    ll = np.zeros_like(grid)
    for k, r in enumerate(grid):
        c = r*sM_*sR_ + c0
        det = vM*vR - c**2
        ll[k] = np.sum(-0.5*np.log(det) - 0.5*(vR*dM**2 - 2*c*dM*dR + vM*dR**2)/det)
    return ll

def run(N, eM, eR, eK, rho, nsim=400, free_scatter=False):
    sd, w95 = [], []
    for _ in range(nsim):
        cov = np.array([[sM**2, rho*sM*sR], [rho*sM*sR, sR**2]])
        e = rng.multivariate_normal([0, 0], cov, size=N)
        nK = rng.normal(0, 1, N)*eK
        dM = e[:, 0] + rng.normal(0, 1, N)*eM + aM*nK
        dR = e[:, 1] + rng.normal(0, 1, N)*eR + aR*nK
        if free_scatter:   # profile over sM, sR on a coarse grid
            lls = np.array([loglike_grid(dM, dR, eM, eR, eK, a, b) for a in np.linspace(0.01, 0.06, 11) for b in np.linspace(0.01, 0.06, 11)])
            ll = np.log(np.exp(lls - lls.max()).sum(0)) + lls.max()
        else:
            ll = loglike_grid(dM, dR, eM, eR, eK)
        p = np.exp(ll - ll.max()); p /= p.sum()
        m = (p*grid).sum(); sd.append(np.sqrt((p*(grid - m)**2).sum()))
        cdf = np.cumsum(p); w95.append(np.interp(0.975, cdf, grid) - np.interp(0.025, cdf, grid))
    return np.median(sd), np.median(w95)

S = [  # name, N, eM, eR, eK
    ("GJ 65 A+B only: interferometric R (~3.7%), mass ~1%", 2, 0.010, 0.037, 0.02),
    ("8 stars, interferometric R 2.5%, mass 2%", 8, 0.02, 0.025, 0.02),
    ("56 components, per-component SED R 4%, mass 2%", 56, 0.02, 0.04, 0.03),
    ("56 components, per-component SED R 6%, mass 2%", 56, 0.02, 0.06, 0.03),
    ("56 components, R 2.5% (best case), mass 1.5%", 56, 0.015, 0.025, 0.02),
    ("200 stars, R 2.5%, mass 1.5% (aspirational)", 200, 0.015, 0.025, 0.02),
]
rows = []
for name, N, eM, eR, eK in S:
    for rho in (0.0, 0.5, 0.9):
        sd, w = run(N, eM, eR, eK, rho, nsim=200 if N > 100 else 400)
        rows.append(dict(scenario=name, N=N, e_M=eM, e_R=eR, e_MK=eK, rho_true=rho, sd_rho=round(sd, 3), width95_rho=round(w, 3), scatter="known"))
        print(rows[-1], flush=True)
for name, N, eM, eR, eK in [S[2], S[4]]:
    sd, w = run(N, eM, eR, eK, 0.5, nsim=60, free_scatter=True)
    rows.append(dict(scenario=name, N=N, e_M=eM, e_R=eR, e_MK=eK, rho_true=0.5, sd_rho=round(sd, 3), width95_rho=round(w, 3), scatter="free (sM, sR marginalised)"))
    print(rows[-1], flush=True)
# ---- the real candidate lists (data/curated/radius_mass_mk_candidates.csv), with each star's own errors
Cd = pd.read_csv("./data/curated/radius_mass_mk_candidates.csv")
Cd = Cd[Cd.R.notna() & Cd.M_dyn.notna() & Cd.MK.notna() & Cd.verdict.str.startswith("usable")]
emp = Cd[~Cd.R_class.str.startswith("model")]
for name, X in [("actual: empirical radii only (interferometry or Mann+15-type SED)", emp),
                ("actual: empirical + model-dependent HST-spectrum radii", Cd)]:
    eM = X.M_frac_err.values; eR = X.R_frac_err.values; eK = np.full(len(X), 0.02)
    for rho in (0.0, 0.5, 0.9):
        sd, w = run(len(X), eM, eR, eK, rho)
        rows.append(dict(scenario=name + " [" + ", ".join(X.system.str.split().str[:2].str.join(" ") + " " + X.component.str[0]) + "]",
                         N=len(X), e_M=round(float(np.median(eM)), 3), e_R=round(float(np.median(eR)), 3), e_MK=0.02, rho_true=rho,
                         sd_rho=round(sd, 3), width95_rho=round(w, 3), scatter="known"))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("./data/curated/rho_mr_forecast.csv", index=False)
# prior-only reference: flat prior on -1..1 has sd 0.577 and 95% width 1.9
