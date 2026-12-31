"""Search for stars with an independent dynamical mass, an independent radius and M_K, without eclipsing binaries.

Part (a)/(b) for our calibration binaries (hbm/data/input_final_kcontfixed.csv, 28 systems with a mass ratio q):
  - individual masses M_A = Mtot/(1+q), M_B = q*M_A, with Mtot = a^3/P^2/plx^3 (a3p2 in arcsec^3/yr^2);
  - individual M_K from the system Ks, Delta K and the DR4 parallax;
  - resolved photometry available: per-component Gaia DR4 G and pseudocolour from the resolved-pair orbit (RPO) table,
    Gaia DR4 BP/RP (XP) blending statistics for each component's own gaia_source entry, AO contrasts in J/H/K from
    Mann+19 Table 2 (data/raw/mann19_src/anc/Table2.mrt);
  - expected precision of a per-component "SED radius": calibrated here on the Mann+15 single stars
    (data/curated/radius_typeB_mann15_dr4.csv), by fitting the angular diameter implied by Mann+15 (theta from Fbol and
    Teff) as a function of Ks and the G-Ks colour (a surface-brightness relation) and Teff and bolometric correction
    BC_K as functions of G-Ks. The scatter of these fits, plus the propagated errors of resolved G and K, gives the
    radius precision achievable for each component;
  - literature interferometric radii and other inputs from data/raw/radius_search/mass_radius_literature.csv
    (compiled by a literature search) and data/raw/radius_search/typeC_literature.csv.
Output: data/curated/radius_mass_mk_candidates.csv (one row per star)."""
import sys, os, numpy as np, pandas as pd
R0 = "./"
sys.path.insert(0, R0 + "scripts"); import gaia_fetch as gf
C = R0 + "data/raw/radius_search/candidates/"; os.makedirs(C, exist_ok=True)

H = pd.read_csv(R0 + "hbm/data/input_final_kcontfixed.csv", comment="#")
H = H[H.q.notna()].copy()
H["Mtot"] = np.where(H.a3p2.notna(), H.a3p2/(H.plx/1000)**3, H.Mtot)
fa = np.where(H.a3p2.notna(), H.e_a3p2/H.a3p2, H.e_Mtot/H.Mtot)
H["e_Mtot"] = H.Mtot*np.sqrt(fa**2 + (3*H.e_plx/H.plx)**2)
H["MA"] = H.Mtot/(1 + H.q); H["MB"] = H.q*H.MA
H["e_MA"] = H.MA*np.sqrt((H.e_Mtot/H.Mtot)**2 + (H.e_q/(1 + H.q))**2)
H["e_MB"] = H.MB*np.sqrt((H.e_Mtot/H.Mtot)**2 + (H.e_q/(H.q*(1 + H.q)))**2)
fA = 1/(1 + 10**(-0.4*H.dK))
H["KA"] = H.Ks_sys - 2.5*np.log10(fA); H["KB"] = H.KA + H.dK
dm = 5*np.log10(H.plx/100); e_dm = 5/np.log(10)*H.e_plx/H.plx
H["MKA"] = H.KA + dm; H["MKB"] = H.KB + dm
# error: system Ks, dK (dK enters A weakly through fA, B strongly), parallax
H["e_MKA"] = np.sqrt(H.e_Ks_sys**2 + ((1 - fA)*H.e_dK)**2 + e_dm**2)
H["e_MKB"] = np.sqrt(H.e_Ks_sys**2 + (fA*H.e_dK)**2 + e_dm**2)

# ---- resolved photometry: Gaia RPO per-component G and pseudocolour
r1 = pd.read_csv(R0 + "data/curated/mann19_dr4_resolved_pair_orbit.csv")
r2 = pd.read_csv(R0 + "data/curated/dr4_rpo_new_lowmass_calibrators.csv")
rpo = pd.concat([r1, r2], ignore_index=True).drop_duplicates("source_id")
mm = pd.read_csv(R0 + "data/curated/mann19_dr4_gaia_source_matches.csv")
sysmap = {}
for s in H.system:
    if s.startswith("DR4 "): sysmap[s] = int(s.split()[1]); continue
    base = s.rsplit(" ", 1)[0].replace("GJ 2005", "GJ 2005")
    ids = set(mm[mm.system == base].source_id)
    hit = rpo[rpo.source_id.isin(ids) | rpo.source_id_secondary.isin(ids)]
    if len(hit): sysmap[s] = int(hit.source_id.iloc[0])
H["rpo_source_id"] = H.system.map(sysmap)
R = rpo.set_index("source_id")
for c in ["phot_g_mag_primary", "phot_g_mag_primary_error", "phot_g_mag_secondary", "phot_g_mag_secondary_error",
          "pseudocolour_primary", "pseudocolour_primary_error", "pseudocolour_secondary", "pseudocolour_secondary_error",
          "source_id_secondary", "mass_ratio", "flag"]:
    H["rpo_" + c] = H.rpo_source_id.map(R[c])

# ---- AO contrasts other than K from Mann+19 Table 2
L = [l for l in open(R0 + "data/raw/mann19_src/anc/Table2.mrt").read().splitlines()[40:] if len(l) > 80]
T2 = pd.DataFrame({"name": [l[0:10].strip() for l in L], "filt": [l[73:80].strip() for l in L], "dm": [l[81:87].strip() for l in L],
                   "edm": [l[88:93].strip() for l in L], "src": [l[94:140].strip() for l in L]})
T2 = T2[T2.dm != ""]; T2["dm"] = pd.to_numeric(T2.dm); T2["edm"] = pd.to_numeric(T2.edm, errors="coerce")
band = lambda f: "J" if f.startswith(("J", "PaBe", "NB1.26", "NB1.04")) else ("H" if f.startswith(("H", "FeII", "CH4", "UH", "NB1.75")) and not f.startswith("H2") else ("K" if f.startswith(("K", "BrG", "H2", "CO", "IB2", "Ks")) else ("L" if f.startswith(("L", "Ms")) else "other")))
T2["band"] = T2.filt.map(band)
summ = T2.groupby(["name", "band"]).agg(n=("dm", "size"), dm=("dm", "median"), sd=("dm", "std")).reset_index()
def ao(s):
    base = s.rsplit(" ", 1)[0]
    x = summ[summ.name == base]
    return "; ".join(f"{b}: {r.dm:.2f} (n={r.n}{', sd %.2f' % r.sd if r.n > 1 else ''})" for b, r in x.set_index("band").iterrows())
H["ao_contrasts_mann19_table2"] = H.system.map(ao)
H["has_resolved_JorH"] = H.ao_contrasts_mann19_table2.fillna("").str.contains(r"\b[JH]:", regex=True)

# ---- per-component gaia_source entries and XP blending
comp_ids = pd.concat([H.rpo_source_id, H.rpo_source_id_secondary]).dropna().astype("int64").unique().tolist()
xf = C + "xp_summary_components.csv"
if not os.path.exists(xf):
    gf._run("""SELECT source_id, bp_n_transits, bp_n_blended_transits, bp_n_contaminated_transits, rp_n_transits,
               rp_n_blended_transits, rp_n_contaminated_transits FROM gaiadr4.xp_summary WHERE source_id IN ({ids})""", comp_ids).to_csv(xf, index=False)
XS = pd.read_csv(xf).set_index("source_id")
gsf = C + "gaia_source_components.csv"
if not os.path.exists(gsf): gf.gaia_by_dr4(comp_ids).to_csv(gsf, index=False)
GS = pd.read_csv(gsf).set_index("source_id")
def xpinfo(sid):
    if pd.isna(sid): return "no own source"
    sid = int(sid); g = GS.loc[sid] if sid in GS.index else None
    s = "in gaia_source" if g is not None else "not in gaia_source"
    if g is not None: s += f" (G={g.phot_g_mean_mag:.2f}, BP-RP={'%.2f' % g.bp_rp if pd.notna(g.bp_rp) else 'none'})"
    if sid in XS.index:
        x = XS.loc[sid]
        s += f"; XP: BP {int(x.bp_n_blended_transits)}/{int(x.bp_n_transits)} blended, RP {int(x.rp_n_blended_transits)}/{int(x.rp_n_transits)} blended"
    else: s += "; no XP spectrum"
    return s
H["xp_A"] = H.rpo_source_id.map(xpinfo); H["xp_B"] = H.rpo_source_id_secondary.map(xpinfo)

# ---- calibrate photometric (SED-type) radius precision on Mann+15 singles
B = pd.read_csv(R0 + "data/curated/radius_typeB_mann15_dr4.csv")
b = B[B.gaia_clean & B.parallax.notna() & B.ks_m.notna()].copy()
b["GK"] = b.phot_g_mean_mag - b.ks_m
b["lt"] = np.log10(b.theta_LD_equiv_mas) + 0.2*b.ks_m             # surface-brightness quantity
SIG = 5.670374e-5
# BC_K = m_bol - Ks with m_bol = -2.5 log10(Fbol / 2.518e-5 erg/s/cm^2)  (IAU 2015 zero point)
b["BCK"] = -2.5*np.log10(b.Fbol*1e-8/2.518e-5) - b.ks_m
fits = {}
for yname in ("lt", "Teff", "BCK"):
    co = np.polyfit(b.GK, b[yname], 3); res = b[yname] - np.polyval(co, b.GK)
    fits[yname] = (co, res.std(ddof=4), 1.4826*np.median(np.abs(res - res.median())))
sd_lt = fits["lt"][1]; sd_T = fits["Teff"][1]; sd_BC = fits["BCK"][1]
cal = dict(n=len(b), sd_logtheta=sd_lt, sd_R_pct_SB=100*np.log(10)*sd_lt, sd_Teff_K=sd_T, sd_BCK=sd_BC,
           dlogtheta_dGK=None)
GKg = np.linspace(b.GK.min(), b.GK.max(), 200)
dlt = np.gradient(np.polyval(fits["lt"][0], GKg), GKg)
print("photometric-radius calibration on", len(b), "clean Mann+15 singles:")
print(f"  surface-brightness fit log(theta)+0.2Ks vs G-Ks: scatter {sd_lt:.4f} dex = {100*np.log(10)*sd_lt:.1f}% in R")
print(f"  Teff vs G-Ks: scatter {sd_T:.0f} K;  BC_K vs G-Ks: scatter {sd_BC:.3f} mag")
pd.DataFrame([{**{k: v for k, v in cal.items() if v is not None}, "GK_min": b.GK.min(), "GK_max": b.GK.max()}]).to_csv(C + "photometric_radius_calibration.csv", index=False)

def expected_R_err(G, eG, K, eK):
    """fractional radius error of a component from the SB relation: scatter + colour error * slope + K error"""
    if pd.isna(G) or pd.isna(K): return np.nan
    gk = G - K; s = np.interp(gk, GKg, dlt)
    e_gk = np.hypot(eG, eK)
    e_lt = np.sqrt(sd_lt**2 + (s*e_gk)**2 + (0.2*eK)**2)   # K error enters G-K and 0.2K with opposite signs; ignoring that is conservative
    return np.log(10)*e_lt
rows = []
for _, h in H.iterrows():
    for comp, M_, eM_, K_, MK_, eMK_, Gc, eGc, pc, epc, sid in [
            ("A", h.MA, h.e_MA, h.KA, h.MKA, h.e_MKA, h.rpo_phot_g_mag_primary, h.rpo_phot_g_mag_primary_error, h.rpo_pseudocolour_primary, h.rpo_pseudocolour_primary_error, h.rpo_source_id),
            ("B", h.MB, h.e_MB, h.KB, h.MKB, h.e_MKB, h.rpo_phot_g_mag_secondary, h.rpo_phot_g_mag_secondary_error, h.rpo_pseudocolour_secondary, h.rpo_pseudocolour_secondary_error, h.rpo_source_id_secondary)]:
        frac = 1/(1 + 10**(-0.4*h.dK))
        eK_comp = np.sqrt(h.e_Ks_sys**2 + ((frac if comp == "B" else 1 - frac)*h.e_dK)**2)
        # Gaia RPO per-component G: the formal errors (<0.002 mag) are unrealistically small for 0.1-0.6" pairs;
        # adopt max(formal, 0.02 mag) as a floor (our own judgement, see the report)
        eG_use = max(eGc, 0.02) if pd.notna(eGc) else np.nan
        suf = h.system.split()[-1] if h.system.split()[-1] in ("AB", "BC", "AC") else "AB"
        lab = suf[0] if comp == "A" else suf[1]        # e.g. Gl 695 BC -> components B and C
        rows.append(dict(system=h.system, component=lab, source=h.source, gaia_dr4_source_id=sid, sep_arcsec=h.sep_arcsec,
                         M_dyn=M_, e_M_dyn=eM_, M_frac_err=eM_/M_, mass_ref=f"our orbit ({h.orbit_source}); Mtot and q",
                         K_comp=K_, e_K_comp=eK_comp, MK=MK_, e_MK=eMK_, MK_ref="Ks_sys, dK (input_final_kcontfixed) + DR4/orbit parallax",
                         G_comp_rpo=Gc, e_G_comp_rpo=eGc, pseudocolour_rpo=pc, e_pseudocolour_rpo=epc,
                         GK_comp=Gc - K_ if pd.notna(Gc) else np.nan,
                         ao_contrasts_mann19_table2=h.ao_contrasts_mann19_table2, has_resolved_JorH=h.has_resolved_JorH,
                         xp_status=h.xp_A if comp == "A" else h.xp_B,
                         R_frac_err_SED_expected=expected_R_err(Gc, eG_use, K_, eK_comp)))
P = pd.DataFrame(rows)

# ---- literature: radii for calibration components, and other non-eclipsing systems
Lt = pd.read_csv(R0 + "data/raw/radius_search/mass_radius_literature.csv", comment="#")
Lt["comp1"] = Lt.component.astype(str).str.strip().str.split().str[0].str.upper()
Lt["key"] = Lt.system.astype(str).str.replace("GJ", "Gl").str.replace(" ", "").str.upper()
P["key"] = P.system.str.replace("GJ", "Gl").str.replace(" ", "").str.upper()
P["R"] = np.nan; P["e_R"] = np.nan; P["R_method"] = ""; P["R_ref"] = ""; P["lit_mass"] = np.nan; P["lit_e_mass"] = np.nan; P["lit_mass_ref"] = ""; P["lit_notes"] = ""
for i, r in P.iterrows():
    hit = Lt[(Lt.key == r.key) & (Lt.comp1 == r.component)]
    if len(hit):
        hh = hit.iloc[0]
        P.loc[i, ["R", "e_R", "lit_mass", "lit_e_mass"]] = [hh.R_rsun, hh.e_R_rsun, pd.to_numeric(hh.M_dyn_msun, errors="coerce"), pd.to_numeric(hh.e_M_dyn, errors="coerce")]
        P.loc[i, ["R_method", "R_ref", "lit_mass_ref", "lit_notes"]] = [str(hh.R_method), str(hh.R_ref), str(hh.mass_ref), str(hh.notes)[:300]]
P = P.drop(columns="key")
def rclass(m):
    m = str(m).lower()
    if "interferom" in m: return "interferometry"
    if "bt-settl" in m or "model" in m: return "model-atmosphere fit to resolved spectrum (model-dependent)"
    if "sed" in m: return "empirical SED (Fbol + spectroscopic Teff + parallax)"
    return ""
P["R_class"] = P.R_method.map(rclass)
P["in_calibration_sample"] = True
def verdict(r):
    if pd.notna(r.R):
        return "usable now" if r.R_class != "model-atmosphere fit to resolved spectrum (model-dependent)" else "usable with caution (model-dependent radius)"
    if pd.notna(r.R_frac_err_SED_expected): return f"needs work: per-component SED radius feasible at ~{100*r.R_frac_err_SED_expected:.0f}% (photometric Teff), better with resolved spectra"
    return "needs work: no resolved optical photometry for an SED radius"
P["verdict"] = P.apply(verdict, axis=1)
P.to_csv(C + "calibration_components.csv", index=False)

# other systems (not among our 28 with q): literature rows with a radius and a dynamical mass
TC = pd.read_csv(R0 + "data/curated/radius_typeC_interferometry_stars.csv")
tcp = dict(zip(TC.star.str.replace(" ", "").str.upper(), zip(TC.parallax, TC.parallax_error)))
O = Lt[Lt.R_rsun.notna() & pd.to_numeric(Lt.M_dyn_msun, errors="coerce").notna()].copy()
calib_keys = set((k, c) for k, c in zip(P.system.str.replace("GJ", "Gl").str.replace(" ", "").str.upper(), P.component))
O = O[[(k, c) not in calib_keys for k, c in zip(O.key, O.comp1)]]
# parallaxes for M_K of the non-calibration stars: hbm input (calibration systems), type C and type B tables
Hall = pd.read_csv(R0 + "hbm/data/input_final_kcontfixed.csv", comment="#")
norm = lambda x: str(x).replace("Gl ", "GJ").replace("GJ ", "GJ").replace(" ", "").upper()
plx_of = {}
Bt = pd.read_csv(R0 + "data/curated/radius_typeB_mann15_dr4.csv")
for a, b, c in zip(Bt.cns3, Bt.parallax, Bt.parallax_error):
    if pd.notna(a): plx_of[norm(a)] = (b, c, "DR4 (type B table)")
for a, b, c in zip(TC.star, TC.parallax, TC.parallax_error): plx_of[norm(a)] = (b, c, "DR4 (type C table)")
ALIAS = {"40ERIBC": "GJ166", "61CYGAB": "GJ820", "GJ702AB": "GJ702", "GJ566AB": "GJ566", "GL896AB": "GJ896"}
rows = []
for _, r in O.iterrows():
    K_ = pd.to_numeric(r.resolved_K_mag, errors="coerce")
    sysn = r.system.split(" (")[0].split(" +")[0]
    base = norm(sysn); base = ALIAS.get(base, base)
    stem = base[:-2] if base.endswith(("AB", "BC", "AC")) else base.rstrip("A")
    nm = stem + r.comp1
    in_cal = sysn in set(Hall.system)
    if in_cal:
        hh = Hall[Hall.system == sysn].iloc[0]; plx = (hh.plx, hh.e_plx, "hbm input parallax")
    else: plx = plx_of.get(nm, (np.nan, np.nan, ""))
    rows.append(dict(system=r.system, component=r.component, in_calibration_sample=in_cal,
                     M_dyn=pd.to_numeric(r.M_dyn_msun, errors="coerce"), e_M_dyn=pd.to_numeric(r.e_M_dyn, errors="coerce"),
                     mass_ref=r.mass_ref, K_comp=K_, MK=K_ + 5*np.log10(plx[0]/100) if pd.notna(plx[0]) else np.nan,
                     e_MK=np.nan, MK_ref=f"K: {r.resolved_K_src}; plx: {plx[2]} ({nm})" if pd.notna(plx[0]) else f"K: {r.resolved_K_src}; no DR4 parallax attached ({nm})",
                     R=r.R_rsun, e_R=r.e_R_rsun, R_method=r.R_method, R_ref=r.R_ref, R_class=("empirical SED (Fbol + spectroscopic Teff + parallax)" if ("SED (B)" in str(r.R_method) and r.comp1 == "B") else rclass(r.R_method)), sep_arcsec=r.sep_arcsec,
                     lit_notes=str(r.notes)[:300], verdict=("usable with caution (model-dependent radius); lit verdict: " + str(r.verdict)) if rclass(r.R_method).startswith("model") else str(r.verdict)))
O2 = pd.DataFrame(rows)
O2["M_frac_err"] = O2.e_M_dyn/O2.M_dyn
cols = ["system", "component", "in_calibration_sample", "gaia_dr4_source_id", "sep_arcsec", "M_dyn", "e_M_dyn", "M_frac_err", "mass_ref",
        "lit_mass", "lit_e_mass", "lit_mass_ref", "K_comp", "e_K_comp", "MK", "e_MK", "MK_ref", "R", "e_R", "R_method", "R_class", "R_ref",
        "G_comp_rpo", "e_G_comp_rpo", "pseudocolour_rpo", "e_pseudocolour_rpo", "GK_comp", "ao_contrasts_mann19_table2",
        "has_resolved_JorH", "xp_status", "R_frac_err_SED_expected", "lit_notes", "verdict"]
OUT = pd.concat([P, O2], ignore_index=True)
OUT["R_frac_err"] = OUT.e_R/OUT.R
OUT[cols + ["R_frac_err"]].to_csv(R0 + "data/curated/radius_mass_mk_candidates.csv", index=False)
pd.set_option("display.width", 250)
print(OUT[["system", "component", "M_dyn", "M_frac_err", "MK", "R", "R_frac_err", "R_class", "R_frac_err_SED_expected", "verdict"]].to_string())
print(OUT.verdict.str[:30].value_counts())
