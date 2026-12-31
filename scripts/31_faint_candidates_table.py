"""Part B: assemble data/curated/faint_calibrator_candidates.csv (one row per candidate) from
  scripts/26 (DR4 resolved-pair orbits with a faint component), scripts/30 (Dupuy & Liu 2017 systems not used by Mann+19),
  scripts/28 + 32 (ORB6 visual orbits: hand-identified, nothing new; two photocentre-only systems listed), and the literature search
  (SCR J1546-5534 from Vrijmoet+2026, plus systems checked and rejected).
Component M_K: from 2MASS system Ks and a measured or G-predicted Delta K where available; otherwise from each star's
own G through the G-to-K single-star locus (scripts/gk_model.py), error = locus scatter at that M_G.
Run with .venv-analysis."""
import sys, numpy as np, pandas as pd
R = "./"
src = open(R + "scripts/17_validate_apply.py").read(); exec(src[:src.index("out = {}")])   # predict_dK, m, pmed
MJ = 0.000954588
rows = []
def add(**k): rows.append(k)
def mk_from_g(MG):
    MG = np.atleast_1d(np.asarray(MG, float)); return MG - m.f(pmed, MG), np.sqrt(m.s(pmed, MG)**2 + m.beta(pmed, MG)**2*sigF**2)

# ---------- 1. Literature: SCR J1546-5534 AB (Vrijmoet et al. 2026, SOAR speckle orbit)
a, ea, P, eP = 0.2152, 0.0014, 6.58595, 0.070          # Vrijmoet+2026 table 4 (local MRT)
a3p2 = a**3/P**2; fr = np.hypot(3*ea/a, 2*eP/P)
G1, G2, Ks, eKs = 14.6246, 16.36, 9.112, 0.019             # Gaia DR4 gaia_source (two sources 0.15" apart); 2MASS 15464185-5534468
plx, eplx = 111.30, 0.08                                    # DR4 parallax of the fainter source (5-parameter, RUWE n/a)
eplx_sys = 0.65                                             # half the spread to the DR4 10-pc-paper barycentre value 109.98 +/- 0.89
M = a3p2/(plx/1000)**3; eM = M*np.hypot(fr, 3*np.hypot(eplx, eplx_sys)/plx)
dk, sdk, *_ = predict_dK(np.array([G1]), np.array([G2]), np.array([plx]), 0.003, 0.01)
sdk_cs = np.hypot(sdk[0], 0.10)                             # extra error below 0.20" (close-separation report)
fb = 1/(1 + 10**(-0.4*dk[0])); KA = Ks - 2.5*np.log10(fb); mu = 5*np.log10(plx/100)
eKA = np.hypot(eKs, sdk_cs*(1-fb)); eKB = np.hypot(eKs, sdk_cs*fb)
add(name="SCR J1546-5534 AB", ids="WDS 15467-5535; Gaia DR4 5884382654720707715 + 5884382654720707584; 2MASS J15464185-5534468",
    search="literature (Vrijmoet+2026 SOAR M-dwarf orbits)", reference="Vrijmoet et al. 2026 (arXiv:2601.18905) Table 4",
    spt="M7.5-M8 (combined)", MK_A=KA+mu, e_MK_A=eKA, MK_B=KA+dk[0]+mu, e_MK_B=eKB, Mtot=M, e_Mtot=eM, M_A=np.nan, e_M_A=np.nan,
    M_B=np.nan, e_M_B=np.nan, P_yr=P, coverage="11 SOAR epochs 2019-2025 (about one full period); a^3/P^2 to 2.9%",
    dK=dk[0], e_dK=sdk_cs, dK_source="predicted from DR4 G (G-to-K model), close-separation error added; no measured dK (SOAR dI~1.4-1.7)",
    sep_arcsec=0.15, plx=plx, e_plx=np.hypot(eplx, eplx_sys), plx_source="Gaia DR4 (fainter component, 5-par); DR4 10-pc paper barycentre 109.98+/-0.89",
    ruwe="142.8 (brighter source)", flags="PARALLAX CONFLICT: Vrijmoet's 0.136+/-0.005 Msun uses ~119 mas (DR2/DR3); DR4 gives 110-111 mas -> mass +23%. "
    "Separation 0.15\" (<0.2\": blending regime, G-based dK less tested). DR4 10-pc paper labels the faint source a T6 with 0.033 Msun, inconsistent with "
    "its G=16.36 (M_G 16.6, a late-M star): probably a mislabel, but a hidden third body is not excluded. "
    "Mass at DR4 parallax matches the Mann+19 relation for the two M_K (expected ~0.17); at 119 mas it is 18% low.",
    verdict="use with caution", reason="Only new candidate with a star at M_K>10.5 and a <5% total mass, but its mass hinges on the parallax choice and its dK is predicted, not measured. Needs: AO/speckle K contrast; joint orbit+parallax refit with DR4 epoch astrometry (Octofitter) to settle the parallax.")

# ---------- 2. DR4 resolved_pair_orbit pairs with a faint component (scripts/26)
f = pd.read_csv(R + "data/curated/faint_rpo_scan.csv")
names = {6412596012147286784: "eps Ind Ba,Bb", 5353626573566855040: "Luhman 16 AB", 1097353325108835968: "RAO 686 (WDS 08259+6902)",
         4594186745415135616: "LSPM J1735+2634 AB", 5302788969816553600: "TSN 146 (WDS 08380-5856)", 4872659471264137472: "SIG 4 (WDS 04293-3124)",
         5110641513191522304: "TSN 128 (WDS 03543-1438)", 975968340910692608: "WNO 49 Ba,Bb (DC9+DC9 white dwarfs)"}
for _, s in f.iterrows():
    k1, e1 = mk_from_g(s.MG1); k2, e2 = mk_from_g(s.MG2)
    wd = "WD" in str(s.flag); bd = s.MG1 > XHI or s.MG2 > XHI
    if isinstance(s.mann19_system, str): v, why = "reject", "already a calibrator (" + s.mann19_system + ")"
    elif wd: v, why = "reject", "DR4 flags a white-dwarf pair; not M dwarfs"
    elif bd: v, why = "reject", "brown dwarfs (L/T; M_G beyond the G-to-K range, Gaia masses < 0.07 Msun)"
    else:
        v = "reject"; why = "orbit coverage tier 3 (sweep %.0f deg, period error %.0f%%)" % (s.sweep_deg, 100*s.fP)
        if "MROnly" in str(s.flag): why += "; DR4 MROnly flag: total mass unreliable"
        if s.P_yr > 100: why += "; period > 100 yr"
    add(name=names.get(s.source_id, "Gaia DR4 %d" % s.source_id), ids="Gaia DR4 %d + %d" % (s.source_id, s.source_id_secondary),
        search="Gaia DR4 resolved_pair_orbit", reference="Gaia DR4", spt="",
        MK_A=k1[0], e_MK_A=e1[0], MK_B=k2[0], e_MK_B=e2[0], Mtot=s.Mtot_dr4, e_Mtot=s.e_Mtot_dr4, M_A=s.mass_primary, e_M_A=np.nan,
        M_B=s.mass_secondary, e_M_B=np.nan, P_yr=s.P_yr, coverage="tier %d (sweep %.0f deg, fP %.3f)" % (s.tier, s.sweep_deg, s.fP),
        dK=k2[0]-k1[0], e_dK=np.nan, dK_source="each star's M_K from its own G via the G-to-K locus (rough)", sep_arcsec=s.semi_major_axis/1000,
        plx=s.parallax, e_plx=s.parallax_error, plx_source="Gaia DR4 resolved_pair_orbit", ruwe="",
        flags="DR4 flag: " + (s.flag if isinstance(s.flag, str) and s.flag else "none") + ("; M_G outside G-to-K range" if bd else ""),
        verdict=v, reason=why + ("; earlier selection removed it by: " + s.excluded_by))

# ---------- 3. Dupuy & Liu 2017 systems not used by Mann+19 (scripts/30)
d = pd.read_csv(R + "data/raw/faint_search/dl17_extra_systems.csv")
young = {"LP349-25AB": "young (INT-G gravity; ~260 Myr, Curiel+2024) and B is 0.064 Msun (brown dwarf)", "Gl569Bab": "young (100-500 Myr) brown-dwarf pair",
         "Gl417BC": "young (~750 Myr) L dwarfs", "HD130948BC": "young (~0.8 Gyr) brown dwarfs; 2MASS Ks is the G2V primary",
         "LP415-20AB": "Hyades (~650 Myr); no DR4 parallax match; mass 11%"}
for _, s in d.iterrows():
    spt = str(s.SpT); late = any(c in spt for c in "LT") and not spt.startswith("M")
    reasons = []
    if s.ID in young: reasons.append(young[s.ID])
    if late: reasons.append("L/T dwarfs: components at or below the hydrogen-burning limit")
    if s.ID == "LHS2397aAB": reasons.append("B is L7.5 (brown dwarf, M_K 12.8); A alone M_K 10.1")
    if s.ID == "2MASSJ1750+4424AB": reasons.append("period 210 yr, total mass error 21-24%")
    if s.ID == "2MASSJ1847+5522AB": reasons.append("both stars M_K < 9.1 (not faint); mass error 4% only at DR4 parallax, but RUWE 3.8")
    if s.e_Mtot_dl17/s.Mtot_dl17 > 0.06 and not reasons: reasons.append("mass error > 6%")
    mx = np.nanmax([s.MK_A, s.MK_B]) if np.isfinite(s.MK_A) else np.nan
    if np.isfinite(mx) and mx < 10 and s.ID not in young: reasons.append("no star at M_K > 10")
    use_dr4 = np.isfinite(s.plx_dr4) and s.plx_dr4 > 0 and (not np.isfinite(s.ruwe) or s.ruwe < 1.4)
    p_ = s.plx_dr4 if use_dr4 else s.plx_dl17
    fb_ = 1/(1 + 10**(-0.4*s.dK)); s.MK_A = s.Ks_sys - 2.5*np.log10(fb_) + 5*np.log10(p_/100); s.MK_B = s.MK_A + s.dK
    if not use_dr4: s.Mtot_rescaled = s.Mfix*(1000/p_/s.d_fix)**3
    add(name=s.Name if isinstance(s.Name, str) else s.ID, ids=s.ID + (" ; Gaia DR4 %d" % s.gaia_source_id if np.isfinite(s.gaia_source_id) else ""),
        search="literature (Dupuy & Liu 2017)", reference="Dupuy & Liu 2017 ApJS 231, 15", spt=spt,
        MK_A=s.MK_A, e_MK_A=np.nan, MK_B=s.MK_B, e_MK_B=np.nan,
        Mtot=s.Mtot_rescaled, e_Mtot=s.e_Mtot_rescaled if use_dr4 else s.e_Mtot_dl17,
        M_A=np.nan, e_M_A=np.nan, M_B=np.nan, e_M_B=np.nan, P_yr=s.P_yr, coverage="published orbit (DL17)",
        dK=s.dK, e_dK=s.e_dK_stat, dK_source="DL17 tables 2-3, weighted mean of K/Ks/K' epochs (sd %.3f)" % s.sd_dK if np.isfinite(s.dK) else "",
        sep_arcsec=np.nan, plx=p_, e_plx=s.e_plx_dr4 if use_dr4 else np.nan,
        plx_source="Gaia DR4 (GAVO mirror), RUWE<1.4" if use_dr4 else "DL17 (DR4 parallax missing or RUWE>=1.4)",
        ruwe="%.1f" % s.ruwe if np.isfinite(s.ruwe) else "", flags="", verdict="reject", reason="; ".join(reasons) or "see notes")

# ---------- 4. Other literature systems checked
lit = [
 ("LHS 1070 BC", "= GJ 2005 BC", "Koehler+2012; Rajpurohit+2012", "M8.5+M9-9.5", 10.38, 10.70, "already a calibrator as GJ 2005 BC (same system)"),
 ("GJ 1245 AC", "", "Gaia DR4 10-pc paper (arXiv:2612.03619)", "M5.5+M8.5", np.nan, 9.97, "already a calibrator; DR4 gives a=0.82630\" (ours 0.83023\") and barycentre plx 214.702 mas -> total 0.2002 vs our 0.2031 Msun (-1.4%): worth adopting"),
 ("GJ 105 C", "companion to K3V GJ 105 A", "Dedrick+2025 (arXiv:2505.08042); Golimowski+2000", "M7", np.nan, 9.35, "individual mass 0.098+/-0.002 but M_K 9.35 (not > 10); no ground-based Ks for C (2MASS saturated); DR4 could not solve the system. Useful for the M_K 9-10 band, not here"),
 ("HIP 55507 B", "companion to K6V HIP 55507 A", "Xuan+2024 (arXiv:2312.02297)", "M7.5", np.nan, 9.63, "M_K 9.63 (not > 10); mass 0.084+/-0.003 relies on a prior on the primary mass and Hipparcos-Gaia accelerations; P ~266 yr"),
 ("LSPM J1314+1320 AB", "NLTT 33370", "Dupuy+2016; Forbrich+2016; Vrijmoet+2026", "M7+M7", np.nan, np.nan, "young (~80 Myr), over-luminous pre-main-sequence stars"),
 ("G 89-32 AB", "", "Vrijmoet+2026; Gaia DR4 10-pc paper", "M4.5-M5", np.nan, np.nan, "components M_K ~8-9 (not faint); DR4 and SOAR periods disagree (19.8 vs 24.0 yr)"),
 ("DENIS J0630-18 (triple)", "", "Sahlmann+2021", "M8.5 + BDs", np.nan, np.nan, "brown dwarfs ~0.05 Msun, ~200 Myr, probable triple"),
 ("LSR J1610-0040", "", "Dahn+2016 (ORB6 grade 9); DR4 nss_two_body_orbit", "sdM", np.nan, np.nan, "metal-poor subdwarf, photocentre orbit only, companion substellar"),
 ("2MASS J0149+2956", "WDS 01491+2956", "USNO 2015 (ORB6 grade 9)", "M9.5", np.nan, np.nan, "photocentre (astrometric) orbit only, no total mass"),
 ("TIC 39591415", "WDS 17504-0016", "Henry+2018 (ORB6 grade 9)", "", np.nan, np.nan, "photocentre orbit only, implied a^3/P^2 negligible; no total mass"),
 ("DENIS J0823-4912", "", "Sahlmann+2015 (ORB6 grade 9); DR4 nss_two_body_orbit", "L1.5+L5.5", np.nan, np.nan, "L dwarf with brown-dwarf companion; photocentre orbit only, no total mass"),
]
for n, ids, ref, spt, ka, kb, why in lit:
    add(name=n, ids=ids, search="literature", reference=ref, spt=spt, MK_A=ka, e_MK_A=np.nan, MK_B=kb, e_MK_B=np.nan, Mtot=np.nan, e_Mtot=np.nan,
        M_A=np.nan, e_M_A=np.nan, M_B=np.nan, e_M_B=np.nan, P_yr=np.nan, coverage="", dK=np.nan, e_dK=np.nan, dK_source="", sep_arcsec=np.nan,
        plx=np.nan, e_plx=np.nan, plx_source="", ruwe="", flags="", verdict="reject" if not why.startswith("already") else "already in sample",
        reason=why)

o = pd.DataFrame(rows)
o.insert(1, "MK_faint", o[["MK_A", "MK_B"]].max(axis=1))
o.to_csv(R + "data/curated/faint_calibrator_candidates.csv", index=False, float_format="%.4g")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(o[["name","search","MK_A","MK_B","Mtot","e_Mtot","P_yr","verdict","reason"]].round(3).to_string())
print(o.verdict.value_counts())
