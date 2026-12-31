"""Review check 2: wide common-proper-motion M-dwarf pairs (8-120 arcsec, each component with its own
2MASS K) as a large validation set for 'Delta K predicted from per-component G'. Tests at N >> 19
the photometric mapping that dominates the plan's error budget.
Step 1 downloads nearby stars (parallax > 33 mas) with 2MASS; step 2 pairs them locally.
Run from project root: .venv/bin/python plans/cannon_review/r2_wide_pairs_query.py"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); from tap import q
fn = "plans/cannon_review/nearby_stars.csv"
if not os.path.exists(fn):
    s = q("""SELECT g.source_id, g.ra, g.dec, g.pmra, g.pmdec, g.parallax, g.parallax_error, g.phot_g_mean_mag, g.bp_rp,
             g.ruwe, g.ipd_frac_multi_peak, t.ks_m, t.ks_msigcom, t.ph_qual, b.original_ext_source_id AS tm
             FROM gaiadr4.gaia_source AS g
             JOIN gaiadr3.tmass_psc_xsc_best_neighbour AS b ON b.source_id = g.source_id
             JOIN gaiadr1.tmass_original_valid AS t ON t.designation = b.original_ext_source_id
             WHERE g.parallax > 33 AND g.phot_g_mean_mag + 5*LOG10(g.parallax/100) BETWEEN 6 AND 16""", timeout=1200)
    s.to_csv(fn, index=False)
s = pd.read_csv(fn); print("stars", len(s))
ra, de = np.radians(s.ra.values), np.radians(s.dec.values)
xyz = np.c_[np.cos(de)*np.cos(ra), np.cos(de)*np.sin(ra), np.sin(de)]
pairs = []
for i in range(len(s)):
    d = np.degrees(np.arccos(np.clip(xyz[i+1:]@xyz[i], -1, 1)))*3600; j = np.where((d > 8) & (d < 120))[0] + i + 1
    for k in j:
        a, b = s.iloc[i], s.iloc[k]
        if abs(a.parallax-b.parallax) > 3*np.hypot(a.parallax_error, b.parallax_error)+0.02*a.parallax: continue
        dpm = np.hypot(a.pmra-b.pmra, a.pmdec-b.pmdec); pm = np.hypot(a.pmra, a.pmdec)
        if dpm > 0.1*pm + 3: continue
        if a.tm == b.tm: continue
        pairs.append(dict(ia=i, ib=k, sep=d[k-i-1]))
P = pd.DataFrame(pairs); print("pairs", len(P))
A = s.iloc[P.ia].reset_index(drop=True).add_suffix("_a"); B = s.iloc[P.ib].reset_index(drop=True).add_suffix("_b")
out = pd.concat([A, B, P.sep.reset_index(drop=True)], axis=1); out.to_csv("plans/cannon_review/wide_pairs.csv", index=False)
