"""Can Gaia per-component G (and pseudocolour) predict Mann+19's AO DeltaK?
Uses the 19 Mann+19 systems that have DR4 resolved_pair_orbit rows."""
import numpy as np, pandas as pd
r = pd.read_csv("data/curated/dr4_resolved_pair_orbit_all.csv", dtype={"source_id":"int64"})
g = pd.read_csv("data/curated/mann19_dr4_gaia_source_matches.csv", dtype={"source_id":"int64"})
m = pd.read_csv("data/curated/mann19_binaries.csv")
sysof = dict(zip(g.source_id, g.system))
r["system"] = [sysof.get(a, sysof.get(int(b) if pd.notna(b) else -1)) for a, b in zip(r.source_id, r.source_id_secondary)]
x = r[r.system.notna()].merge(m[["Name","Kmag","DeltaK","e_DeltaK","plx"]], left_on="system", right_on="Name")
x["dG"] = x.phot_g_mag_secondary - x.phot_g_mag_primary
x["dpc"] = x.pseudocolour_secondary - x.pseudocolour_primary
x["MG_A"] = x.phot_g_mag_primary + 5*np.log10(x.parallax/100)
fA = 1/(1+10**(-0.4*x.DeltaK)); x["MK_A"] = x.Kmag + 5*np.log10(x.parallax/100) + 2.5*np.log10(1/fA)
x["GK_A"] = x.MG_A - x.MK_A; x["GK_B"] = x.GK_A + x.dG - x.DeltaK
cols = ["system","dG","phot_g_mag_primary_error","phot_g_mag_secondary_error","DeltaK","e_DeltaK","dpc","MG_A","GK_A","GK_B","mass_ratio","flag"]
pd.set_option("display.width", 250); print(x[cols].round(3).sort_values("dG").to_string())
ok = x.dG.notna() & x.DeltaK.notna()
c = np.polyfit(x.dG[ok], x.DeltaK[ok], 1); res = x.DeltaK[ok] - np.polyval(c, x.dG[ok])
print(f"\nlinear DeltaK = {c[0]:.3f}*dG + {c[1]:.3f}; rms resid {res.std():.3f} mag; N={ok.sum()}")
print("median DeltaK/dG:", np.median((x.DeltaK/x.dG)[ok & (x.dG > 0.3)]))
x.to_csv("data/curated/mann19_dG_vs_dK_test.csv", index=False)
