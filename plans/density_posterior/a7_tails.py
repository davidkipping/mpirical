import sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "plans/density_posterior")
from a2_grid import samples
from scipy import stats
for m, snr, eks in [(6.5, 100, 0.02), (6.5, 10, 0.03)]:
    y = samples(m, snr, eks, n=4_000_000); mu, sd = y.mean(), y.std()
    z = (y - mu)/sd
    print(f"M_K {m} S/N {snr}: P(|z|>2) {np.mean(abs(z)>2):.4f} (normal 0.0455); P(|z|>3) {np.mean(abs(z)>3):.5f} (normal 0.00270); "
          f"P(|z|>4) {np.mean(abs(z)>4):.6f} (normal 0.000063)")
