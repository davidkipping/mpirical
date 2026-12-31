"""Assemble DR4 dynamical-mass calibrators beyond Mann+19, and validate DR4 RPO total masses on Mann+19 overlaps."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); from tap import q
r = pd.read_csv("data/curated/dr4_resolved_pair_orbit_all.csv", dtype={"source_id":"int64","source_id_secondary":"Int64"})
g = pd.read_csv("data/curated/mann19_dr4_gaia_source_matches.csv", dtype={"source_id":"int64"})
m19 = pd.read_csv("data/curated/mann19_revised_dr4.csv")
r["flag"] = r.flag.fillna("").str.strip()
sysof = dict(zip(g.source_id, g.system))
r["mann19_system"] = [sysof.get(a, sysof.get(b)) for a, b in zip(r.source_id, r.source_id_secondary.fillna(-1).astype("int64"))]
r["MG1"] = r.g1 + 5*np.log10(r.parallax/100); r["MG2"] = r.g2 + 5*np.log10(r.parallax/100)
r["P_yr"] = r.period/365.25; r["Mtot_dr4"] = r.mass_primary + r.mass_secondary
r["e_Mtot_dr4"] = 0.5*((r.mass_primary_upper - r.mass_primary_lower) + (r.mass_secondary_upper - r.mass_secondary_lower))/2

# --- validation: DR4 RPO total mass vs Mann+19 orbit (same DR4 parallax), unflagged only
v = r[(r.flag == "") & r.mann19_system.notna()].merge(m19[["Name","Mtot_new","e_Mtot_new"]], left_on="mann19_system", right_on="Name")
v["ratio"] = v.Mtot_dr4/v.Mtot_new; v["pull"] = (v.Mtot_dr4 - v.Mtot_new)/np.hypot(v.e_Mtot_dr4, v.e_Mtot_new)
print(v[["mann19_system","P_yr","Mtot_dr4","e_Mtot_dr4","Mtot_new","e_Mtot_new","ratio","pull"]].round(4).to_string())
print(f"N={len(v)}  median ratio={v.ratio.median():.3f}  robust scatter (1.4826*MAD)={1.4826*np.median(abs(v.ratio-v.ratio.median())):.3f}  "
      f"median |quoted frac err|={np.median(v.e_Mtot_dr4/v.Mtot_dr4):.4f}  rms pull={np.sqrt(np.mean(v.pull**2)):.1f}")
v.to_csv("data/curated/dr4_rpo_vs_mann19_validation.csv", index=False)

# --- new low-mass calibrators
new = r[r.mann19_system.isna() & (r.mass_primary < 0.75) & (r.mass_secondary > 0.075) & (r.mass_secondary < 0.75)].copy()
new["q_gt1_suspect"] = new.mass_ratio > 1.05
# 2MASS via DR3 best neighbour (DR4 source_ids are mostly inherited from DR3; verify match rate)
ids = ",".join(str(i) for i in new.source_id)
tm = q(f"""SELECT b.source_id, t.designation AS tmass_id, t.ks_m, t.ks_msigcom, t.ph_qual
           FROM gaiadr3.tmass_psc_xsc_best_neighbour AS b JOIN gaiadr1.tmass_original_valid AS t
           ON t.designation = b.original_ext_source_id WHERE b.source_id IN ({ids})""")
new = new.merge(tm, on="source_id", how="left")
new["MK_sys"] = new.ks_m + 5*np.log10(new.parallax/100)
new.to_csv("data/curated/dr4_rpo_new_lowmass_calibrators.csv", index=False)
print("\nnew low-mass RPO systems:", len(new), " unflagged:", (new.flag=="").sum(), " MROnly:", (new.flag=="MROnly").sum(),
      " with 2MASS Ks:", new.ks_m.notna().sum(), " q>1.05 suspects (unflagged):", (new.q_gt1_suspect & (new.flag=="")).sum())
print("separation (semi-major axis) median mas:", new.semi_major_axis.median(), " -> unresolved by 2MASS; need DeltaK (AO) or model DeltaG->DeltaK")
