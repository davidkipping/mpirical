"""Part B, task 1(b): Gaia DR4 orbits of UNRESOLVED nearby faint systems (nss_two_body_orbit, nss_masses) where the
combined light is faint enough (M_G > 13.5, combined M_K > ~9.2) that a component could sit at M_K > 10.
These give a photocentre orbit (sometimes plus a spectroscopic orbit). They become calibrators only if a resolved
relative orbit / Delta K exists elsewhere, or if the companion is plausibly dark.
Outputs: data/raw/faint_search/nss_two_body_faint.csv, data/raw/faint_search/nss_masses_faint.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "./scripts"); from tap import q
R = "./"
ids = pd.read_csv(R + "data/raw/faint_search/nss_two_body_plx20_ids.csv")   # all solutions with parallax > 20 mas
gs = []
for ch in np.array_split(ids.source_id.unique(), 8):
    gs.append(q(f"""SELECT source_id, ra, dec, parallax AS g_parallax, phot_g_mean_mag, bp_rp, ruwe, radial_velocity,
                  radial_velocity_error FROM gaiadr4.gaia_source WHERE source_id IN ({','.join(map(str, ch))})"""))
gs = pd.concat(gs); gs["MG_sys"] = gs.phot_g_mean_mag + 5*np.log10(gs.g_parallax/100)
faint = gs[gs.MG_sys > 13.5]
print("nss_two_body_orbit, plx>20:", ids.source_id.nunique(), "sources; combined M_G>13.5:", len(faint))
s = ",".join(map(str, faint.source_id))
t = q(f"SELECT * FROM gaiadr4.nss_two_body_orbit WHERE source_id IN ({s})").merge(faint, on="source_id")
t.to_csv(R + "data/raw/faint_search/nss_two_body_faint.csv", index=False)
print(t.solution_type.value_counts())
m = q(f"SELECT * FROM gaiadr4.nss_masses WHERE source_id IN ({s})")
m.to_csv(R + "data/raw/faint_search/nss_masses_faint.csv", index=False); print("nss_masses rows for them:", len(m))
if len(m): print(m.combination_method.value_counts())
