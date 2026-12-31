"""Pull DR4 dynamical-mass candidates beyond Mann+19.
(a) every gaiadr4.resolved_pair_orbit row (small table: ~500 rows)
(b) gaiadr4.nss_masses rows from model-independent combinations (SB2-based) with M1 < 0.75 Msun
Join gaia_source photometry for both components; 2MASS K via the DR4 cross-match is added later.
"""
import sys, pandas as pd
sys.path.insert(0, "scripts"); from tap import q
rpo = q("""SELECT r.*, g1.phot_g_mean_mag AS g1, g1.bp_rp AS bprp1, g2.phot_g_mean_mag AS g2, g2.bp_rp AS bprp2,
           g1.ra AS ra1, g1.dec AS dec1
           FROM gaiadr4.resolved_pair_orbit AS r
           LEFT JOIN gaiadr4.gaia_source AS g1 ON g1.source_id = r.source_id
           LEFT JOIN gaiadr4.gaia_source AS g2 ON g2.source_id = r.source_id_secondary""")
rpo.to_csv("data/curated/dr4_resolved_pair_orbit_all.csv", index=False)
print("resolved_pair_orbit rows:", len(rpo)); print(rpo.flag.value_counts(dropna=False))
nm = q("""SELECT n.*, g.phot_g_mean_mag, g.bp_rp, g.parallax, g.parallax_error, g.ra, g.dec
          FROM gaiadr4.nss_masses AS n JOIN gaiadr4.gaia_source AS g ON g.source_id = n.source_id
          WHERE n.m1 < 0.75 AND n.combination_method NOT LIKE '%M1%'""")
nm.to_csv("data/curated/dr4_nss_masses_lowmass_modelindep.csv", index=False)
print("nss_masses model-independent, m1<0.75:", len(nm)); print(nm.combination_method.value_counts())
