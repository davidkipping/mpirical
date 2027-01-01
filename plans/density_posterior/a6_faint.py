import sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "plans/density_posterior")
from mpirical import core
from scipy import stats
D = core._load_draws(); L = core.LN10; N = len(D["a"])
for m in [9.0, 9.5, 10.0, 10.4]:
    x = np.full(N, m); dm = 1e-3
    f, g = core._poly(x, D["a"]), core._poly(x, D["r"])
    gp = (core._poly(x+dm, D["r"]) - core._poly(x-dm, D["r"]))/(2*dm)      # d log10 R / dM_K (monotone: must be < 0)
    fp = (core._poly(x+dm, D["a"]) - core._poly(x-dm, D["a"]))/(2*dm)
    print(f"M_K {m}: skew ln M {stats.skew(f):+.2f}, skew ln R {stats.skew(g):+.2f}, skew ln rho {stats.skew(f-3*g):+.2f}; "
          f"dlogR/dMK median {np.median(gp):+.4f}, frac > -0.01: {np.mean(gp > -0.01):.3f}; dlogM/dMK median {np.median(fp):+.4f}, frac > -0.01: {np.mean(fp > -0.01):.3f}")
