"""Cross-match Mann+19 binaries to Gaia DR4 gaia_source + NSS / resolved-pair tables.

For each system: cone of 120" about the J2000 position (covers high proper motions to the
J2017.5 DR4 epoch), keep sources whose DR4 parallax is within 30% of the Mann+19 value,
or that lack a parallax (binaries whose solution lives in nss_* tables).
"""
import sys, time, pandas as pd
sys.path.insert(0, "scripts"); from tap import q
m = pd.read_csv("data/curated/mann19_binaries.csv")
cols = ("source_id,ra,dec,phot_g_mean_mag,bp_rp,parallax,parallax_error,tentative_parallax_bias,"
        "ruwe,astrometric_params,ipd_frac_multi_peak,ipd_gof_harmonic_amplitude,unreliable_astrometry,"
        "astrometry_origin,radial_velocity,radial_velocity_error,rv_nb_transits,pmra,pmdec")
rows = []
for _, s in m.iterrows():
    adql = (f"SELECT {cols}, DISTANCE(POINT({s.ra_j2000},{s.dec_j2000}),POINT(ra,dec))*3600 AS sep "
            f"FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({s.ra_j2000},{s.dec_j2000},0.0333)) "
            f"AND (parallax IS NULL OR (parallax BETWEEN {0.7*s.plx} AND {1.3*s.plx}))")
    for k in range(3):
        try: r = q(adql); break
        except Exception as e: print("retry", s.Name, str(e)[:200]); time.sleep(5)
    r = r[(r.parallax.notna()) | (r.sep < 30)]
    r.insert(0, "system", s.Name)
    rows.append(r)
    print(f"{s.Name:12s} n={len(r)}  " + "; ".join(f"G={g:.2f} plx={p:.3f}±{e:.3f} ruwe={u:.2f}"
          for g,p,e,u in zip(r.phot_g_mean_mag, r.parallax, r.parallax_error, r.ruwe)), flush=True)
out = pd.concat(rows, ignore_index=True)
out.to_csv("data/curated/mann19_dr4_gaia_source_matches.csv", index=False)
ids = ",".join(str(int(i)) for i in out.source_id.unique())
for tab in ["nss_two_body_orbit", "nss_masses", "nss_acceleration_astro"]:
    try:
        t = q(f"SELECT * FROM gaiadr4.{tab} WHERE source_id IN ({ids})")
        t.to_csv(f"data/curated/mann19_dr4_{tab}.csv", index=False); print(tab, len(t))
    except Exception as e: print(tab, "ERR", str(e)[:300])
for tab in ["resolved_pair_orbit", "nss_resolved_pair"]:
    try:
        t = q(f"SELECT * FROM gaiadr4.{tab} WHERE source_id IN ({ids}) OR source_id_secondary IN ({ids})")
        t.to_csv(f"data/curated/mann19_dr4_{tab}.csv", index=False); print(tab, len(t))
    except Exception as e: print(tab, "ERR", str(e)[:300])
