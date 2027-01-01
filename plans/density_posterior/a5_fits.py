import sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "plans/density_posterior")
from a2_grid import D, L, h, samples, s2, core
from a4_close import cum
from scipy import stats
print("interaction check (no intrinsic scatter): excess kurtosis of meas+cal vs sum of separate parts")
am, rm = D["a"].mean(0), D["r"].mean(0)
for m in [4.5, 6.5, 10.0, 10.4]:
    yc = samples(m, 10, 0.03, parts=("meas", "cal")); K2, k3, k4 = cum(yc)
    print(f"  M_K {m}: skew {k3/K2**1.5:+.3f}  exkurt {k4/K2**2:.3f}")
print()
def q(x, p): return np.percentile(x, p)
cases = [(6.5, 100, 0.02), (9.0, 100, 0.02), (10.0, 100, 0.02), (10.4, 100, 0.02), (6.5, 10, 0.03), (10.4, 10, 0.03)]
P = [2.5, 16, 84, 97.5]
print("Candidate shapes for the density. Numbers: error of the 2.5/16/84/97.5% points of rho, in % of rho; then KS D.")
for m, snr, eks in cases:
    y = samples(m, snr, eks, n=1_000_000); r = np.exp(y); truth = q(r, P)
    mu, sd = y.mean(), y.std()
    cand = {}
    cand["lognormal (mean, sd of ln rho)"] = (np.exp(stats.norm.ppf(np.array(P)/100, mu, sd)), stats.norm(mu, sd).cdf, y)
    cand["normal in rho"] = (stats.norm.ppf(np.array(P)/100, r.mean(), r.std()), stats.norm(r.mean(), r.std()).cdf, r)
    ka = (r.mean()/r.std())**2; g = stats.gamma(ka, scale=r.mean()/ka)
    cand["gamma in rho"] = (g.ppf(np.array(P)/100), g.cdf, r)
    sub = y[::20]; tdf, tloc, tsc = stats.t.fit(sub); t = stats.t(tdf, tloc, tsc)
    cand[f"log-Student-t (nu={tdf:.0f})"] = (np.exp(t.ppf(np.array(P)/100)), t.cdf, y)
    sa, sl, ss = stats.skewnorm.fit(sub); sn = stats.skewnorm(sa, sl, ss)
    cand["log-skew-normal"] = (np.exp(sn.ppf(np.array(P)/100)), sn.cdf, y)
    print(f"M_K {m}, S/N {snr}: sd(ln rho) {sd:.3f}, skew {stats.skew(y):+.2f}, exkurt {stats.kurtosis(y):.2f}")
    for k, (qq, cdf, x) in cand.items():
        err = 100*(qq/truth - 1); D_ = stats.kstest(x[::10], cdf).statistic
        print(f"   {k:32s} " + " ".join(f"{e:+6.2f}" for e in err) + f"   D={D_:.4f}")
