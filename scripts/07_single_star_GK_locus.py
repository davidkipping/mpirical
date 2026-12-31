"""Empirical single-star locus G-K vs M_G for nearby M dwarfs (DR4 astrometry, 2MASS via DR3 best neighbour).
Then predict DeltaK for Mann+19 pairs from per-component Gaia G, and compare with Mann's AO DeltaK."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); from tap import q
s = q("""SELECT g.source_id, g.phot_g_mean_mag, g.bp_rp, g.parallax, g.ruwe, t.ks_m, t.ks_msigcom
         FROM gaiadr4.gaia_source AS g
         JOIN gaiadr3.tmass_psc_xsc_best_neighbour AS b ON b.source_id = g.source_id
         JOIN gaiadr1.tmass_original_valid AS t ON t.designation = b.original_ext_source_id
         WHERE g.parallax > 40 AND g.ruwe < 1.2 AND g.ipd_frac_multi_peak = 0 AND t.ph_qual LIKE '__A'
               AND g.phot_g_mean_mag + 5*LOG10(g.parallax/100) BETWEEN 6 AND 17""")
s["MG"] = s.phot_g_mean_mag + 5*np.log10(s.parallax/100); s["GK"] = s.phot_g_mean_mag - s.ks_m
s.to_csv("data/curated/single_star_GK_locus.csv", index=False)
# robust binned locus + scatter
bins = np.arange(6, 17.01, 0.25); s["b"] = pd.cut(s.MG, bins)
L = s.groupby("b", observed=True).agg(MG=("MG","median"), GK=("GK","median"), N=("GK","size"),
        sig=("GK", lambda v: 1.4826*np.median(abs(v-np.median(v))))).dropna()
print(f"N single stars = {len(s)}"); print(L.round(3).to_string())
L.to_csv("data/curated/single_star_GK_locus_binned.csv", index=False)
GK = lambda mg: np.interp(mg, L.MG, L.GK)
x = pd.read_csv("data/curated/mann19_dG_vs_dK_test.csv")
# order components by G brightness (DR4 'primary' is not always the brighter star)
gb = np.minimum(x.phot_g_mag_primary, x.phot_g_mag_secondary); gf = np.maximum(x.phot_g_mag_primary, x.phot_g_mag_secondary)
mu = 5*np.log10(x.parallax/100)
x["absdG"] = gf - gb
x["dK_pred"] = (gf + mu - GK(gf + mu)) - (gb + mu - GK(gb + mu))
x["resid"] = x.DeltaK - x.dK_pred
# intrinsic locus scatter at each component, uncorrelated -> predicted error
sig = lambda mg: np.interp(mg, L.MG, L.sig)
x["dK_pred_err"] = np.hypot(sig(gb+mu), sig(gf+mu))
print(x[["system","absdG","DeltaK","dK_pred","resid","dK_pred_err","flag"]].round(3).sort_values("absdG").to_string())
r = x.resid
print(f"\nN={len(r)} median resid {r.median():+.3f}  rms {np.sqrt(np.mean(r**2)):.3f}  robust sd {1.4826*np.median(abs(r-r.median())):.3f} mag")
x.to_csv("data/curated/mann19_dG_vs_dK_test.csv", index=False)
