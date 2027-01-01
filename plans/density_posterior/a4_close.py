import sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "plans/density_posterior")
from a2_grid import D, L, h, hbar, samples, s2, core
from scipy import stats
def cum(x):
    x = x - x.mean(); m2, m3, m4 = (x**2).mean(), (x**3).mean(), (x**4).mean(); return m2, m3, m4 - 3*m2*m2
if __name__ == "__main__":
    am, rm = D["a"].mean(0), D["r"].mean(0)
    K2i, K4i = s2.mean(), 3*s2.var()
    print(f"{'M_K':>5} {'S/N':>4} | {'skew':>6} {'pred':>6} | {'exkurt':>6} {'pred':>6} | 3cov(h,s2) | meas skew kurt (exact)")
    for snr, eks in [(100, 0.02), (10, 0.03)]:
        for m in [4.5, 5.5, 6.5, 7.5, 8.5, 9.0, 9.5, 10.0, 10.4]:
            y = samples(m, snr, eks)
            rng = np.random.default_rng(5); n = 2_000_000
            p = 100*(1 + rng.standard_normal(n)/snr); mk = m + eks*rng.standard_normal(n) + 5*np.log10(p/100)
            ym = L*(core._poly(mk, np.broadcast_to(am, (n, len(am)))) - 3*core._poly(mk, np.broadcast_to(rm, (n, len(rm)))))
            K2m, k3m, k4m = cum(ym)
            hc = h(np.full(len(D['a']), m)); K2c, k3c, k4c = cum(hc)
            cov = np.cov(hc, s2)[0, 1]
            K2 = K2m + K2c + K2i; k3 = k3m + k3c + 3*cov; k4 = k4m + k4c + K4i
            print(f"{m:5.1f} {snr:4d} | {stats.skew(y):6.3f} {k3/K2**1.5:6.3f} | {stats.kurtosis(y):6.3f} {k4/K2**2:6.3f} | "
                  f"{3*cov/K2**1.5:+.3f}     | {k3m/K2m**1.5:+.3f} {k4m/K2m**2:.3f}")
