"""Review check 7: use wide co-moving pairs (8-120", each with its own 2MASS K) to measure, at N >> 19,
how well per-component G predicts Delta K through the single-star G-K locus (the plan's baseline), and
how much adding per-component BP-RP helps (a stand-in for 'colour information per component').
Also: is the CMD offset z (M_G minus BP-RP main sequence) shared within a pair?
Run from project root: .venv/bin/python plans/cannon_review/r7_wide_pairs_test.py"""
import numpy as np, pandas as pd
w = pd.read_csv("plans/cannon_review/wide_pairs.csv")
L = pd.read_csv("data/curated/single_star_GK_locus_binned.csv"); GK = lambda mg: np.interp(mg, L.MG, L.GK)
s = pd.read_csv("data/curated/single_star_GK_locus.csv")
cf = np.polyfit(s.bp_rp, s.MG, 5)
ok = (w.ph_qual_a.str[2] == "A") & (w.ph_qual_b.str[2] == "A") & (w.ruwe_a < 1.2) & (w.ruwe_b < 1.2) \
     & (w.ipd_frac_multi_peak_a == 0) & (w.ipd_frac_multi_peak_b == 0) & (w.sep > 10) & w.bp_rp_a.notna() & w.bp_rp_b.notna()
w = w[ok].copy(); print("clean wide pairs:", len(w))
plx = np.where(w.parallax_error_a < w.parallax_error_b, w.parallax_a, w.parallax_b); mu = 5*np.log10(plx/100)
swap = w.phot_g_mean_mag_a > w.phot_g_mean_mag_b
def col(n): return np.where(swap, w[n+"_b"], w[n+"_a"]), np.where(swap, w[n+"_a"], w[n+"_b"])
gA, gB = col("phot_g_mean_mag"); kA, kB = col("ks_m"); cA, cB = col("bp_rp")
MGA, MGB = gA+mu, gB+mu
dK = kB-kA; dKpred = (MGB-GK(MGB)) - (MGA-GK(MGA)); r = dK-dKpred
inr = (MGA > 7) & (MGB < 15.5) & (cA > 1.8)          # M dwarfs, range similar to Mann sample
mad = lambda z: 1.4826*np.median(np.abs(z-np.median(z)))
dG = MGB-MGA
print(f"M-dwarf pairs in range: {inr.sum()}")
for lo, hi in ((0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 4)):
    m = inr & (dG >= lo) & (dG < hi)
    if m.sum() < 5: continue
    print(f"  dG {lo}-{hi}: N={m.sum():4d}  G-locus dK resid median {np.median(r[m]):+.3f} robust sd {mad(r[m]):.3f}  "
          f"frac |resid|>0.15: {(np.abs(r[m]-np.median(r[m]))>0.15).mean():.3f}")
# add per-component colour: fit dK = f(MG_A, MG_B, c_A, c_B) by 5-fold CV linear+quadratic
from itertools import combinations_with_replacement as cwr
def poly(*cs, deg=2):
    cs = [(c-c.mean())/c.std() for c in cs]; F = [np.ones(len(cs[0]))]
    for d in range(1, deg+1):
        for comb in cwr(range(len(cs)), d): F.append(np.prod([cs[j] for j in comb], 0))
    return np.array(F).T
m = inr
for name, X in (("G only, refit", poly(MGA[m], MGB[m], deg=3)), ("G + BP-RP per component", poly(MGA[m], MGB[m], cA[m], cB[m], deg=3))):
    y = dK[m]; rng = np.random.default_rng(0); idx = rng.permutation(len(y)); p = np.empty(len(y))
    for f in np.array_split(idx, 5):
        tr = np.setdiff1d(idx, f); wgt, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None); p[f] = X[f]@wgt
    rr = y-p; big = dG[m] > 0.5
    print(f"  {name:26s}: robust sd all {mad(rr):.3f}, dG>0.5 {mad(rr[big]):.3f} (N={big.sum()}), outlier frac(>0.15) {(np.abs(rr-np.median(rr))>0.15).mean():.3f}")
zA = MGA - np.polyval(cf, cA); zB = MGB - np.polyval(cf, cB)
print(f"  CMD-offset proxy z: sd {np.std(zA[m]):.3f}; corr(z_A, z_B) = {np.corrcoef(zA[m], zB[m])[0,1]:.2f};"
      f" robust sd of z_A - z_B = {mad((zA-zB)[m]):.3f} vs robust sd of z = {mad(zA[m]):.3f}")
pd.DataFrame(dict(MGA=MGA, MGB=MGB, cA=cA, cB=cB, dK=dK, dKpred=dKpred, resid=r)).to_csv("plans/cannon_review/wide_pairs_resid.csv", index=False)
