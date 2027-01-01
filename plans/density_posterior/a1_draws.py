import sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "plans/density_posterior")
from mpirical import core
from scipy import stats
D = core._load_draws()
sM, sR, rh = D["sM"], D["sR"], D["rho"]
s2 = sM**2 + 9*sR**2 - 6*rh*sM*sR          # variance of the intrinsic ln-density offset, per draw
print("n draws", len(sM))
for k, v in [("sigma_M", sM), ("sigma_R", sR), ("rho_MR", rh), ("s_rho=sqrt(s2)", np.sqrt(s2))]:
    print(f"{k:16s} mean {v.mean():.4f} sd {v.std():.4f} 2.5/50/97.5% {np.percentile(v,[2.5,50,97.5]).round(4)}")
print("rho_MR: KS vs Uniform(-1,1) D=%.3f; skew %.3f, excess kurt %.3f (uniform: 0, -1.2)" %
      (stats.kstest(rh, stats.uniform(-1, 2).cdf).statistic, stats.skew(rh), stats.kurtosis(rh)))
# intrinsic part alone: X = s*Z with s^2 random -> excess kurtosis 3 Var(s2)/E(s2)^2
print("intrinsic-only ln rho: predicted excess kurtosis 3Var(s2)/E(s2)^2 = %.3f" % (3*s2.var()/s2.mean()**2))
print("E[s2]^0.5 = %.4f  (rms intrinsic ln-density scatter)" % np.sqrt(s2.mean()))
print("corr(sM,sR)=%.3f corr(sM,rho)=%.3f corr(sR,rho)=%.3f" % (np.corrcoef(sM,sR)[0,1], np.corrcoef(sM,rh)[0,1], np.corrcoef(sR,rh)[0,1]))
