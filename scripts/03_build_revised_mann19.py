"""Build the revised Mann+19 calibrator table with Gaia DR4 parallaxes and DR4 component masses.

Parallax priority (column plx_source):
  dr4_rpo      : gaiadr4.resolved_pair_orbit (orbit modelled jointly with parallax)
  dr4_nss      : gaiadr4.nss_two_body_orbit solution_type 'Orbital'/'OrbitalPoorlyConstrained',
                 or a gaia_source row whose astrometry_origin is an nss_* table
  dr4_single   : a matched gaia_source 5/6-parameter solution with RUWE < 1.4 and plx within 3% of Mann+19
                 (usually a wide common-proper-motion companion -> REVIEW)
  mann19       : retained literature parallax
Total mass is recomputed as Mtot = (alpha^3/P^2) / plx^3 from Mann+19 Table 5 where available,
otherwise by rescaling Mann+19 Mtot by (plx_old/plx_new)^3. Orbit-term error is kept from Table 5.
"""
import numpy as np, pandas as pd
from astropy.io import ascii
m = pd.read_csv("data/curated/mann19_binaries.csv")
t5 = ascii.read("data/raw/mann19_table5_fixed.mrt", format="cds").to_pandas()
t5 = t5.rename(columns={"alpha3/P2":"a3p2","e_alpha3/P2":"e_a3p2"})[["Name","P","alpha","e","a3p2","e_a3p2"]]
g = pd.read_csv("data/curated/mann19_dr4_gaia_source_matches.csv")
rpo = pd.read_csv("data/curated/mann19_dr4_resolved_pair_orbit.csv")
nss = pd.read_csv("data/curated/mann19_dr4_nss_two_body_orbit.csv")
sysof = dict(zip(g.source_id, g.system))
rpo["system"] = [sysof.get(a, sysof.get(b)) for a, b in zip(rpo.source_id, rpo.source_id_secondary)]
nss["system"] = nss.source_id.map(sysof)
m = m.merge(t5, on="Name", how="left", suffixes=("", "_orb"))
out = []
for _, s in m.iterrows():
    rec = dict(plx_new=s.plx, e_plx_new=s.e_plx, plx_source="mann19", dr4_source_id=np.nan, note="")
    r = rpo[rpo.system == s.Name]
    n = nss[(nss.system == s.Name) & nss.solution_type.isin(["Orbital", "OrbitalPoorlyConstrained"]) & nss.parallax.notna()]
    gn = g[(g.system == s.Name) & g.astrometry_origin.astype(str).str.startswith("nss") & g.parallax.notna()]
    gs = g[(g.system == s.Name) & (g.ruwe < 1.4) & (g.astrometric_params.isin([31, 95])) &
           (abs(g.parallax/s.plx - 1) < 0.03)]
    if len(r):
        r = r.iloc[0]; rec.update(plx_new=r.parallax, e_plx_new=r.parallax_error, plx_source="dr4_rpo",
                                  dr4_source_id=r.source_id, note=f"rpo_flag={r.flag}" if isinstance(r.flag, str) else "")
    elif len(n):
        n = n.sort_values("parallax_error").iloc[0]
        rec.update(plx_new=n.parallax, e_plx_new=n.parallax_error, plx_source="dr4_nss",
                   dr4_source_id=n.source_id, note=n.solution_type)
    elif len(gn):
        gn = gn.sort_values("parallax_error").iloc[0]
        rec.update(plx_new=gn.parallax, e_plx_new=gn.parallax_error, plx_source="dr4_nss",
                   dr4_source_id=gn.source_id, note=gn.astrometry_origin)
    elif len(gs):
        gs = gs.sort_values("parallax_error").iloc[0]
        rec.update(plx_new=gs.parallax, e_plx_new=gs.parallax_error, plx_source="dr4_single",
                   dr4_source_id=gs.source_id, note=f"REVIEW: RUWE={gs.ruwe:.2f} sep={gs.sep:.1f}as (likely wide companion)")
    # recompute total mass
    if np.isfinite(s.a3p2):
        a, ea = s.a3p2, s.e_a3p2
    else:  # Dupuy & Liu systems: back out alpha^3/P^2 from Mtot*plx^3
        a = s.Mtot*(s.plx/1e3)**3
        ea = a*np.sqrt(max((s.e_Mtot/s.Mtot)**2 - (3*s.e_plx/s.plx)**2, 0))
    p = rec["plx_new"]/1e3; ep = rec["e_plx_new"]/1e3
    M = a/p**3; eM = M*np.sqrt((ea/a)**2 + (3*ep/p)**2)
    rec.update(Mtot_new=M, e_Mtot_new=eM, frac_err_old=s.e_Mtot/s.Mtot, frac_err_new=eM/M,
               plx_shift_sigma=(rec["plx_new"]-s.plx)/np.hypot(s.e_plx, rec["e_plx_new"]) if rec["plx_source"]!="mann19" else 0.0)
    # DR4 component masses from resolved_pair_orbit (only when not MROnly)
    if len(rpo[rpo.system == s.Name]):
        rr = rpo[rpo.system == s.Name].iloc[0]
        rec.update(dr4_m1=rr.mass_primary, dr4_m1_lo=rr.mass_primary_lower, dr4_m1_hi=rr.mass_primary_upper,
                   dr4_m2=rr.mass_secondary, dr4_m2_lo=rr.mass_secondary_lower, dr4_m2_hi=rr.mass_secondary_upper,
                   dr4_q=rr.mass_ratio, dr4_e_q=rr.mass_ratio_error, dr4_P_yr=rr.period/365.25, dr4_rpo_flag=rr.flag)
    out.append({**s.to_dict(), **rec})
o = pd.DataFrame(out)
o["MK_sys_new"] = o.Kmag + 5*np.log10(o.plx_new/100.)
# component K magnitudes from system K and DeltaK
fA = 1/(1+10**(-0.4*o.DeltaK)); o["MK_A"] = o.MK_sys_new - 2.5*np.log10(fA); o["MK_B"] = o.MK_A + o.DeltaK
o["dr4_Mtot"] = o.dr4_m1 + o.dr4_m2
o["dr4_vs_new_sigma"] = (o.dr4_Mtot - o.Mtot_new)/np.hypot(o.e_Mtot_new, 0.5*((o.dr4_m1_hi-o.dr4_m1_lo)+(o.dr4_m2_hi-o.dr4_m2_lo))/2)
o.to_csv("data/curated/mann19_revised_dr4.csv", index=False)
pd.set_option("display.width", 250)
print(o.plx_source.value_counts().to_string())
print(o[["Name","plx","e_plx","plx_new","e_plx_new","plx_source","plx_shift_sigma","Mtot","e_Mtot","Mtot_new","e_Mtot_new","frac_err_old","frac_err_new","dr4_Mtot","dr4_rpo_flag","note"]].round(4).to_string())
print("median frac mass err old -> new: %.3f -> %.3f" % (o.frac_err_old.median(), o.frac_err_new.median()))

# ---- second pass: review flags and individual masses from (Mann orbit Mtot + DR4 plx) x DR4 mass ratio ----
o = pd.read_csv("data/curated/mann19_revised_dr4.csv")
rev = []
for _, s in o.iterrows():
    f = []
    if abs(s.plx_shift_sigma) > 3: f.append(f"plx shift {s.plx_shift_sigma:+.1f} sigma vs Mann+19")
    if str(s.dr4_rpo_flag).strip() == "MROnly": f.append("RPO MROnly: total mass unreliable, q and plx usable?")
    if np.isfinite(s.dr4_q) and s.dr4_q > 1.05 and s.DeltaK > 0.3: f.append("DR4 q>1 but DeltaK>0: component labels swapped?")
    if s.plx_source == "dr4_single": f.append("single-star solution of companion")
    if np.isfinite(s.dr4_Mtot) and str(s.dr4_rpo_flag).strip() != "MROnly" and abs(s.dr4_Mtot/s.Mtot_new-1) > 0.05:
        f.append(f"DR4 orbit Mtot differs from Mann orbit by {100*(s.dr4_Mtot/s.Mtot_new-1):+.0f}%")
    rev.append("; ".join(f))
o["review"] = rev
q = o.dr4_q.where(o.dr4_q <= 1, 1/o.dr4_q)          # define q = M_faint/M_bright <= 1
o["q_adopt"] = q; o["e_q_adopt"] = o.dr4_e_q*np.where(o.dr4_q <= 1, 1, 1/o.dr4_q**2)
o["M_A"] = o.Mtot_new/(1+o.q_adopt); o["M_B"] = o.Mtot_new*o.q_adopt/(1+o.q_adopt)
fq = o.e_q_adopt/(1+o.q_adopt)
o["e_M_A"] = o.M_A*np.hypot(o.e_Mtot_new/o.Mtot_new, fq)
o["e_M_B"] = o.M_B*np.hypot(o.e_Mtot_new/o.Mtot_new, np.hypot(fq, o.e_q_adopt/o.q_adopt))
o.to_csv("data/curated/mann19_revised_dr4.csv", index=False)
print("\nindividual masses (Mann orbit + DR4 plx + DR4 q):")
print(o[o.q_adopt.notna()][["Name","MK_A","MK_B","M_A","e_M_A","M_B","e_M_B","q_adopt","e_q_adopt","review"]].round(4).to_string())
print("\nall review flags:"); print(o[o.review != ""][["Name","plx_source","review"]].to_string())
