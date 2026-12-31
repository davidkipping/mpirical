"""Review check 3: (a) how much does a Delta K error move the Mann+19 mass prediction for a binary,
compared with the orbit's total-mass error and the relation's intrinsic scatter?
(b) can the go/no-go 'Delta K within 0.03 mag for >=15/19 pairs' be met even by a perfect 0.03-mag method,
given Mann's own AO Delta K errors, and does the current baseline already pass most of it?
Run from project root: .venv/bin/python plans/cannon_review/r3_payoff_and_gonogo.py"""
import numpy as np, pandas as pd
from astropy.io import fits
from math import erf
class norm:
    cdf = staticmethod(np.vectorize(lambda z: 0.5*(1+erf(z/np.sqrt(2)))))
post = fits.open("data/raw/mann_repo/resources/Mk-M_7_trim.fits")[0].data
a = np.median(post[:, :6], 0); sig_int = np.median(np.exp(post[:, 6]))
print("Mann+19 median coeffs", a.round(5), " intrinsic scatter", round(sig_int, 4))
logM = lambda mk: np.polyval(a[::-1], mk-7.5)
for mk in (4.5, 6, 7.5, 9, 10.5): print(f"  M_K={mk}: dlog10M/dM_K = {(logM(mk+1e-3)-logM(mk-1e-3))/2e-3:.3f} dex/mag")
r = pd.read_csv("data/curated/mann19_revised_dr4.csv")
rows = []
for _, x in r.iterrows():
    if not np.isfinite(x.MK_sys_new): continue
    def comp(dk):
        fA = 1/(1+10**(-0.4*dk)); mA = x.MK_sys_new - 2.5*np.log10(fA); mB = mA + dk
        return 10**logM(mA), 10**logM(mB)
    A0, B0 = comp(x.DeltaK)
    out = {"Name": x.Name, "dK": x.DeltaK, "MK_sys": x.MK_sys_new, "orbit_frac_err": x.frac_err_new}
    for e in (0.02, 0.03, 0.04, 0.06, 0.19):
        A1, B1 = comp(x.DeltaK+e)
        out[f"dMtot_{e}"] = abs((A1+B1)/(A0+B0)-1)          # fractional change in predicted total mass
        out[f"dMB_{e}"] = abs(B1/B0-1)                       # fractional change in the fainter star's mass
    rows.append(out)
T = pd.DataFrame(rows)
print(f"\nN pairs {len(T)}; median orbit total-mass frac error (DR4-revised) {T.orbit_frac_err.median():.4f}; relation intrinsic scatter {sig_int:.3f}")
for e in (0.02, 0.03, 0.04, 0.06, 0.19):
    print(f"  Delta K error {e:.2f}: predicted total mass moves by median {100*T[f'dMtot_{e}'].median():.2f}% (max {100*T[f'dMtot_{e}'].max():.2f}%);"
          f" fainter-component mass by median {100*T[f'dMB_{e}'].median():.2f}%")
# compare in quadrature: total error budget per pair for total-mass comparison
for e in (0.03, 0.04, 0.06):
    tot = np.sqrt(T.orbit_frac_err**2 + sig_int**2 + T[f"dMtot_{e}"]**2); base = np.sqrt(T.orbit_frac_err**2 + sig_int**2)
    print(f"  sigma_dK={e}: median inflation of per-pair error budget {100*np.median(tot/base-1):.2f}%")
T.round(4).to_csv("plans/cannon_review/payoff_per_pair.csv", index=False)

# (b) go/no-go
v = pd.read_csv("data/curated/mann19_dG_vs_dK_test.csv")
print(f"\nMann AO e_DeltaK for the 19 pairs: median {v.e_DeltaK.median():.3f}, range {v.e_DeltaK.min():.3f}-{v.e_DeltaK.max():.3f}")
print(f"Baseline (G-locus) already within 0.03 mag: {(v.resid.abs()<=0.03).sum()}/19; of which near twins (dK<0.5): {((v.resid.abs()<=0.03)&(v.DeltaK<0.5)).sum()}")
print(f"N with dK<0.5 (near twins): {(v.DeltaK<0.5).sum()}, N with dK>=0.5: {(v.DeltaK>=0.5).sum()}")
print("P(pass >=15/19 within 0.03) for a method with true error s (added to Mann's e_DeltaK):")
for s in (0.0, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04):
    p = 2*norm.cdf(0.03/np.sqrt(s**2+v.e_DeltaK.values**2))-1
    # Poisson-binomial by simulation
    sim = (np.random.default_rng(0).random((200000, 19)) < p).sum(1)
    print(f"  s={s:.3f}: per-pair pass prob mean {p.mean():.2f}, P(>=15/19) = {(sim>=15).mean():.3f}")
# how well can N=19 (or 8 non-twins) measure a robust scatter?
rng = np.random.default_rng(1); mad = lambda z: 1.4826*np.median(np.abs(z-np.median(z)), -1)
for N in (19, 8):
    for s in (0.03, 0.043):
        m = mad(rng.normal(0, np.hypot(s, 0.017), (100000, N)))
        print(f"  N={N}, true total sd {np.hypot(s,0.017):.3f}: robust sd measured 68% range [{np.percentile(m,16):.3f},{np.percentile(m,84):.3f}]")
