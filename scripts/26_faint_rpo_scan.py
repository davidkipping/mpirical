"""Part B (faint calibrators), step 1: scan all 480 Gaia DR4 resolved_pair_orbit (RPO) pairs for a component with
M_K > 10 (estimated from its own G via the G-to-K single-star locus), compute the scripts/08 orbit-coverage tier,
and record which earlier cut removed each pair from the 9-new-pair selection (scripts/05 + 08).
Run with .venv-analysis (needs the G-to-K model). Output: data/curated/faint_rpo_scan.csv"""
import sys, numpy as np, pandas as pd
R = "./"
sys.path.insert(0, R + "scripts"); from gk_model import Model, XLO, XHI
Z = np.load(R + "data/curated/gk_model_posterior.npz"); m = Model(int(Z["n_int"])); pmed = np.median(Z["chain"], axis=0)
T0, W0, W1 = 2017.5, 2014.56, 2020.05
def kepler(M, e):
    E = M.copy()
    for _ in range(50): E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    return 2*np.arctan2(np.sqrt(1+e)*np.sin(E/2), np.sqrt(1-e)*np.cos(E/2))
def sweep(P, e, tp):
    t = np.linspace(W0, W1, 2000); nu = np.unwrap(kepler(2*np.pi*(t-tp)/P, np.full_like(t, e)))
    return np.degrees(nu.max()-nu.min())
r = pd.read_csv(R + "data/curated/dr4_resolved_pair_orbit_all.csv")
g = pd.read_csv(R + "data/curated/mann19_dr4_gaia_source_matches.csv")
sysof = dict(zip(g.source_id, g.system))
r["mann19_system"] = [sysof.get(a, sysof.get(b)) for a, b in zip(r.source_id, r.source_id_secondary.fillna(-1).astype("int64"))]
r["flag"] = r.flag.fillna("").str.strip()
mu = 5*np.log10(r.parallax/100)
for k, c in (("1", "phot_g_mag_primary"), ("2", "phot_g_mag_secondary")):
    r["MG"+k] = r[c] + mu
    x = r["MG"+k].values
    r["MK"+k+"_est"] = x - m.f(pmed, x)           # f is clipped at the validated edges
    r["MG"+k+"_outside_gk"] = (x < XLO) | (x > XHI)
r["MK_faint_est"] = r[["MK1_est", "MK2_est"]].max(axis=1)
r["MG_faint"] = r[["MG1", "MG2"]].max(axis=1)
r["P_yr"] = r.period/365.25; r["Mtot_dr4"] = r.mass_primary + r.mass_secondary
r["e_Mtot_dr4"] = 0.5*((r.mass_primary_upper-r.mass_primary_lower)+(r.mass_secondary_upper-r.mass_secondary_lower))/2
r["fP"] = (r.period_upper - r.period_lower)/2/r.period
r["sweep_deg"] = [sweep(P, e, T0 + tp/365.25) for P, e, tp in zip(r.P_yr, r.eccentricity, r.t_periastron)]
r["tier"] = np.where((r.sweep_deg >= 180) & (r.fP < .05), 1, np.where((r.sweep_deg >= 120) & (r.fP < .10), 2, 3))
f = r[r.MG_faint > 14.5].copy()                   # M_G 14.5 <-> M_K ~ 9.6: generous margin below M_K = 10
def why(s):
    w = []
    if isinstance(s.mann19_system, str): w.append(f"already a Mann+19 calibrator ({s.mann19_system})")
    if s.flag: w.append(f"DR4 flag {s.flag}")
    if not (s.mass_primary < .75): w.append("mass_primary >= 0.75")
    if not (s.mass_secondary > .075): w.append("mass_secondary <= 0.075 (Gaia mass)")
    if s.tier == 3: w.append("tier 3 (orbit coverage)")
    return "; ".join(w) or "none (would have passed)"
f["excluded_by"] = f.apply(why, axis=1)
cols = ["source_id","source_id_secondary","ra","dec","parallax","parallax_error","P_yr","fP","eccentricity","sweep_deg","tier",
        "Mtot_dr4","e_Mtot_dr4","mass_primary","mass_secondary","mass_ratio","mass_ratio_error","semi_major_axis",
        "phot_g_mag_primary","phot_g_mag_secondary","MG1","MG2","MK1_est","MK2_est","MG1_outside_gk","MG2_outside_gk",
        "flag","mann19_system","excluded_by"]
f = f.sort_values("MK_faint_est", ascending=False)[cols]
f.to_csv(R + "data/curated/faint_rpo_scan.csv", index=False)
pd.set_option("display.width", 250)
print(len(f), "RPO pairs with a component at M_G > 14.5;", (f[["MK1_est","MK2_est"]].max(axis=1) > 10).sum(), "with estimated M_K > 10")
print(f[["source_id","parallax","P_yr","tier","sweep_deg","fP","Mtot_dr4","e_Mtot_dr4","mass_primary","mass_secondary","MG1","MG2","MK1_est","MK2_est","flag","excluded_by"]].round(3).to_string())
