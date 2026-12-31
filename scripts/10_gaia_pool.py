"""Download the Gaia DR4 pool of nearby stars used for the gold/silver single-star sample, then attach 2MASS.
Pool: DR4 parallax > 25 mas (within 40 pc), parallax/error > 20, a full astrometric solution (ruwe not null; this
drops the crowded-field 'gaia_source_environment' entries, which are almost all spurious at these parallaxes),
G < 19, M_G 5.5-18.5. Step 1 gets identifiers in parallax shells (sync jobs must finish in ~60 s); step 2 pulls all
columns by identifier; step 3 maps DR4 -> DR3 identifiers and attaches 2MASS through the DR3 best-neighbour table."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); from tap import q; import gaia_fetch as gf
OUT = "data/raw/gaia_pool/"
f1 = OUT + "pool_ids.csv"
if not os.path.exists(f1):
    ids = []
    def shell(lo, hi, depth=0):
        try:
            d = q(f"""SELECT source_id, phot_g_mean_mag, parallax, parallax_over_error FROM gaiadr4.gaia_source
                      WHERE parallax >= {lo} AND parallax < {hi} AND ruwe IS NOT NULL AND phot_g_mean_mag < 19""")
        except RuntimeError as e:
            if depth > 4: raise
            mid = (lo + hi) / 2 if hi < 200 else lo * 2
            print("  timeout, splitting", lo, hi, flush=True)
            return pd.concat([shell(lo, mid, depth+1), shell(mid, hi, depth+1)])
        d = d[(d.parallax_over_error > 20)]
        return d[(d.phot_g_mean_mag + 5*np.log10(d.parallax/100)).between(5.5, 18.5)]
    edges = [25, 26, 27, 28, 29, 30, 31.5, 33, 35, 37, 40, 44, 50, 60, 80, 120, 10000]
    for lo, hi in zip(edges[:-1], edges[1:]):
        d = shell(lo, hi); print(lo, hi, len(d), flush=True); ids.append(d)
    pd.concat(ids).to_csv(f1, index=False)
ids = pd.read_csv(f1)
f2 = OUT + "pool_gaia.csv"
if not os.path.exists(f2):
    g = gf.gaia_by_dr4(ids.source_id); g.to_csv(f2, index=False)
g = pd.read_csv(f2); print("gaia rows", len(g), flush=True)
f3 = OUT + "pool_dr3map.csv"
if not os.path.exists(f3):
    m = gf._run("""SELECT source_id, dr3_source_id, angular_distance, magnitude_difference, probable_match
                   FROM gaiadr4.dr3_neighbourhood WHERE source_id IN ({ids})""", g.source_id, n=1000)
    m.to_csv(f3, index=False)
m = pd.read_csv(f3)
m["pm_ok"] = m.probable_match.astype(str).str.lower().isin(["true", "1", "t"])
m = m.sort_values(["source_id", "pm_ok", "angular_distance"], ascending=[True, False, True]).drop_duplicates("source_id")
f4 = OUT + "pool_tmass.csv"
if not os.path.exists(f4):
    t = gf.tmass_by_dr3(m.dr3_source_id); t.to_csv(f4, index=False)
t = pd.read_csv(f4)
m["dr3_source_id"] = m.dr3_source_id.astype("Int64"); t["dr3_source_id"] = t.dr3_source_id.astype("Int64")
t = t.drop_duplicates("dr3_source_id")
g = g.merge(m[["source_id", "dr3_source_id", "pm_ok"]], on="source_id", how="left").merge(t, on="dr3_source_id", how="left")
g["MKs"] = g.ks_m + 5*np.log10(g.parallax/100)
g.to_csv(OUT + "dr4_tmass_pool_plx25.csv", index=False)
print("pool", len(g), "with 2MASS", g.ks_m.notna().sum(), "M_Ks 3.5-11.5:", g.MKs.between(3.5, 11.5).sum())
