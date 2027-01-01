import sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "plans/density_posterior")
from mpirical import core
from scipy import stats
D = core._load_draws(); L = core.LN10
def h(mk, j=None):                     # ln rho (no scatter) for given draws
    a = D["a"] if j is None else D["a"][j]; r = D["r"] if j is None else D["r"][j]
    return L*(core._poly(mk, a) - 3*core._poly(mk, r))
def hbar(m): return np.mean(h(np.full(len(D["a"]), m)))
def samples(mk0, snr, eks, n=2_000_000, seed=1, parts=("meas","cal","int")):
    rng = np.random.default_rng(seed); plx = 100.0; e = plx/snr; ks = mk0 - 5*np.log10(plx/100)
    if "meas" in parts:
        p = plx + e*rng.standard_normal(n); mk = ks + eks*rng.standard_normal(n) + 5*np.log10(p/100)
    else: mk = np.full(n, mk0)
    j = rng.integers(0, len(D["a"]), n)
    if "cal" in parts: y = h(mk, j)
    else:
        am, rm = D["a"].mean(0), D["r"].mean(0); y = L*(core._poly(mk, np.tile(am,(n,1))) - 3*core._poly(mk, np.tile(rm,(n,1))))
    if "int" in parts:
        z1, z2 = rng.standard_normal(n), rng.standard_normal(n); rh = D["rho"][j]
        y = y + D["sM"][j]*z1 - 3*D["sR"][j]*(rh*z1 + np.sqrt(1-rh**2)*z2)
    return y
s2 = D["sM"]**2 + 9*D["sR"]**2 - 6*D["rho"]*D["sM"]*D["sR"]
