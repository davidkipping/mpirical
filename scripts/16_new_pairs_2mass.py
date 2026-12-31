"""System (combined-light) 2MASS Ks for the 9 tier 1-2 new DR4 resolved pairs. 2MASS does not resolve these
~0.1-0.3 arcsec pairs, so its Ks is the sum of both stars. The DR4 position (epoch 2017.5) is moved back to each
2MASS source's observation date with the DR4 proper motion, and the nearest 2MASS source within 2 arcsec is taken."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); from tap import q
t = pd.read_csv("data/curated/dr4_new_pairs_coverage_tiers.csv"); t = t[t.tier <= 2]
a = pd.read_csv("data/curated/dr4_resolved_pair_orbit_all.csv")
a = a[a.source_id.isin(t.source_id)][["source_id", "ra", "dec", "pmra", "pmdec", "parallax", "parallax_error",
        "phot_g_mag_primary", "phot_g_mag_primary_error", "phot_g_mag_primary_origin",
        "phot_g_mag_secondary", "phot_g_mag_secondary_error", "phot_g_mag_secondary_origin",
        "semi_major_axis", "mass_ratio", "mass_primary", "mass_secondary"]]
rows = []
for _, r in a.iterrows():
    dt = 1999.0 - 2017.5
    ra0 = r.ra + r.pmra/3.6e6/np.cos(np.radians(r.dec))*dt; de0 = r.dec + r.pmdec/3.6e6*dt
    c = q(f"""SELECT designation, ra, dec, j_m, h_m, ks_m, ks_msigcom, ph_qual, j_date FROM gaiadr1.tmass_original_valid
              WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({ra0},{de0},{10/3600.}))""")
    if len(c):
        # refine with each source's own epoch (j_date is a Julian date)
        ep = 2000.0 + (c.j_date - 2451545.0)/365.25
        rr = r.ra + r.pmra/3.6e6/np.cos(np.radians(r.dec))*(ep-2017.5); dd = r.dec + r.pmdec/3.6e6*(ep-2017.5)
        c["sep"] = np.hypot((c.ra-rr)*np.cos(np.radians(r.dec)), c.dec-dd)*3600
        c = c.sort_values("sep"); b = c.iloc[0]
        rows.append(dict(source_id=r.source_id, tmass_id=b.designation, tm_sep=b.sep, Ks_sys=b.ks_m, e_Ks_sys=b.ks_msigcom,
                         ph_qual=b.ph_qual, n_within10=len(c), ok=b.sep < 2.0))
    else:
        rows.append(dict(source_id=r.source_id, ok=False, n_within10=0))
m = a.merge(pd.DataFrame(rows), on="source_id", how="left")
m.to_csv("data/raw/new_pairs_2mass/new_pairs_tier12_2mass.csv", index=False)
print(m[["source_id","phot_g_mag_primary","phot_g_mag_secondary","tmass_id","tm_sep","Ks_sys","e_Ks_sys","ph_qual","n_within10"]].to_string())
