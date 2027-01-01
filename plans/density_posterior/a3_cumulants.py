import sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "plans/density_posterior")
from a2_grid import D, L, h, hbar, samples, s2, core
from scipy import stats
def cum(x):
    x = x - x.mean(); m2, m3, m4 = (x**2).mean(), (x**3).mean(), (x**4).mean(); return m2, m3, m4 - 3*m2*m2
K2i, K4i = s2.mean(), 3*s2.var()
print(f"{'M_K':>5} {'S/N':>4} | {'skew':>6} {'pred':>6} | {'exkurt':>6} {'pred':>6} | skew parts: plx curv cal | kurt parts: int cal")
for snr, eks in [(100, 0.02), (10, 0.03)]:
    for m in [4.5, 5.5, 6.5, 7.5, 8.5, 9.0, 9.5, 10.0, 10.4]:
        y = samples(m, snr, eks)
        dm = 1e-3; a = (hbar(m+dm)-hbar(m-dm))/(2*dm); b = (hbar(m+dm)-2*hbar(m)+hbar(m-dm))/dm**2
        eps = 1/snr; c = 5/L
        sm2 = eks**2 + (c*eps)**2
        k3_plx = (a*c)**3 * (-3*eps**4)          # skew of ln(parallax) = -3/snr, through the slope
        k3_curv = 3*a*a*b*sm2**2                 # curvature of the relation
        K2c, k3_cal, k4_cal = cum(h(np.full(len(D['a']), m)))   # calibration posterior at this M_K
        K2 = a*a*sm2 + K2c + K2i
        k3 = k3_plx + k3_curv + k3_cal; k4 = K4i + k4_cal
        print(f"{m:5.1f} {snr:4d} | {stats.skew(y):6.3f} {k3/K2**1.5:6.3f} | {stats.kurtosis(y):6.3f} {k4/K2**2:6.3f} | "
              f"{k3_plx/K2**1.5:+.3f} {k3_curv/K2**1.5:+.3f} {k3_cal/K2**1.5:+.3f} | {K4i/K2**2:.3f} {k4_cal/K2**2:.3f}")
