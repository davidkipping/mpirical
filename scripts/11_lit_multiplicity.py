"""Compile literature multiplicity / radial-velocity classifications for nearby M dwarfs into one long table
(one row per star per survey). Inputs are VizieR tables downloaded to data/raw/gold_singles/ (run with python -I).

Output: data/curated/lit_multiplicity_long.csv with columns
  survey, name, lit_class (single | wide_only | multiple | multiple_sep_unknown | rv_constant | rv_variable | none),
  min_sep (closest known companion separation in the system, arcsec, where given), gaia_dr3, gaia_dr2, tmass,
  ra2000, dec2000 (J2000 position at epoch ~2000, used only when no catalogue identifier is given),
  feh, e_feh, feh_ref
"""
import sys, numpy as np, pandas as pd
R = "./"
sys.path.insert(0, R + "scripts"); from vz_io import read_vz
D = R + "data/raw/gold_singles/"
rows = []
WIDE = 10.0   # arcsec: companions all wider than this leave Gaia G and 2MASS Ks of each star uncontaminated
              # -> class 'wide_only' (photometrically single). Closer, spectroscopic or unknown -> 'multiple'.
def add(df, **kw):
    df = df.copy()
    for k, v in kw.items(): df[k] = v
    rows.append(df)
def sid(s):
    s = s.astype(str).str.strip()
    return s.where(s.str.fullmatch(r"\d{6,20}"), "")

# 1. Cifuentes et al. 2025 (A&A 693, A228), CARMENES input catalogue IX: 2214 M dwarfs, literature + Gaia DR3,
#    from spectroscopic binaries (~0.01 au) to ultra-wide pairs. Type: Single / Multiple / Multiple+ / Candidate.
c = read_vz(D + "J_A_A_693_A228_tablea1.tsv", idcols=("GaiaDR3", "2MASS"))
c = c[c.Type.isin(["Single", "Multiple", "Multiple+", "Candidate"])].copy()
# system-level closest known separation; spectroscopic or sub-resolved components (Aab, SB...) count as close
c["close_flag"] = (c.SB.fillna("") != "") | c.Comp.astype(str).str.contains("ab|AB|BC|CD", regex=True)
sysg = c.groupby("IDsystem")
c["sys_min_sep"] = c.IDsystem.map(sysg.rho01.min()); c["sys_close"] = c.IDsystem.map(sysg.close_flag.any())
cls = np.where(c.Type == "Single", "single",
       np.where(c.Type.isin(["Multiple", "Multiple+"]) & ~c.sys_close & (c.sys_min_sep > WIDE), "wide_only", "multiple"))
o = pd.DataFrame(dict(name=c.Name, karmn=c.Karmn, gaia_dr3=sid(c.GaiaDR3), tmass=c["2MASS"].str.lstrip("J"),
                      lit_class=cls, min_sep=c.sys_min_sep,
                      detail=c.Type + " " + c.SB.fillna(""), feh=c["[Fe/H]"], feh_ref=c["r_[Fe/H]"]))
add(o, survey="Cifuentes2025")

# 2. Winters et al. 2019 (AJ 157, 216): 1120 M dwarf primaries within 25 pc (southern-sky RECONS sample), own
#    I-band search 2-300 arcsec + literature (speckle, AO, RV, astrometric perturbations). Nsys=1 -> single.
w = read_vz(D + "J_AJ_157_216_table4.tsv")
w = w[w.Nsys.notna()]
t11 = read_vz(D + "J_AJ_157_216_table11.tsv")
t11["close"] = t11.Tech.astype(str).str.contains("SB|RV|ast|orb", case=False) | t11.l_Sep.fillna("").eq("<") | ~(t11.Sep > WIDE)
wsys = t11.groupby("Name").agg(min_sep=("Sep", "min"), close=("close", "any"))
w["min_sep"] = w.Name.map(wsys.min_sep); w["close"] = w.Name.map(wsys.close).fillna(True)
o = pd.DataFrame(dict(name=w.Name + " " + w.m_Name.fillna(""), ra2000=w._RAJ2000, dec2000=w._DEJ2000, ks_lit=w.Ksmag,
                      lit_class=np.where(w.Nsys == 1, "single", np.where(~w.close.astype(bool), "wide_only", "multiple")),
                      min_sep=w.min_sep, detail="Nsys=" + w.Nsys.astype(int).astype(str)))
add(o, survey="Winters2019")

# 3. Winters et al. 2021 (AJ 161, 63): 512 mid-to-late M dwarfs (0.1-0.3 Msun) within 15 pc; HRCam speckle
#    (~0.02-1.5 arcsec), Gaia, literature. Conf blank -> single.
w3 = read_vz(D + "J_AJ_161_63_table3.tsv")
w3["close"] = w3.Tech.astype(str).str.contains("rad|ast|SB|orb", case=False) | ~(w3.Sep > WIDE)
w3s = w3[w3.Conf.fillna("") != ""].groupby("Name").agg(min_sep=("Sep", "min"), close=("close", "any"))
w3 = w3[w3["2MASS"].astype(str).str.len() > 5].copy()
w3["min_sep"] = w3.Name.map(w3s.min_sep); w3["close"] = w3.Name.map(w3s.close)
o = pd.DataFrame(dict(name=w3.Name + " " + w3.Comp.fillna(""), tmass=w3["2MASS"].astype(str), min_sep=w3.min_sep,
                      lit_class=np.where(w3.Conf.fillna("") == "", "single",
                                         np.where(w3.close.fillna(True).astype(bool), "multiple", "wide_only")), detail=w3.Conf.fillna("")))
add(o, survey="Winters2021")

# 4. Pass et al. 2023 (AJ 166, 11): TRES/CHIRON radial velocities (4 epochs over ~4-10 yr, ~20-50 m/s) for 200
#    single stars from Winters 2021. Pchi2 = probability that a constant RV explains the data.
p = read_vz(D + "J_AJ_166_11_table2.tsv")
o = pd.DataFrame(dict(name=p.Name, tmass=p["2MASS"].str.lstrip("J"),
                      lit_class=np.where(p.Pchi2 < 0.01, "rv_variable", "rv_constant"), detail="Pchi2=" + p.Pchi2.astype(str)))
add(o, survey="Pass2023")

# 5. Clark et al. 2024 (AJ 167, 174), POKEMON III: 455 M dwarf primaries within 15 pc; speckle at Gemini/Lowell
#    (~0.02-1.2 arcsec, contrast ~5 mag) + literature. Comp=N -> no known companion.
k = read_vz(D + "J_AJ_167_174_table2.tsv", idcols=("GaiaDR3",))
k = k[k.Comp.isin(["Y", "N"])].copy()
k4 = read_vz(D + "J_AJ_167_174_table4.tsv")
k4["close"] = k4.Tech.astype(str).str.contains("rad|ast|SB|orb|rv", case=False) | ~(k4.AngSep > WIDE)
ks_ = k4.groupby("Name").agg(min_sep=("AngSep", "min"), close=("close", "any"))
k["min_sep"] = k.Name.map(ks_.min_sep); k["close"] = k.Name.map(ks_.close).fillna(True)
o = pd.DataFrame(dict(name=k.Name, gaia_dr3=sid(k.GaiaDR3.str.replace("Gaia DR3", "").str.strip()), min_sep=k.min_sep,
                      lit_class=np.where(k.Comp == "N", "single", np.where(~k.close.astype(bool), "wide_only", "multiple")), detail="Comp=" + k.Comp))
add(o, survey="Clark2024")

# 6. Reyle et al. 2021 (A&A 650, A201): 10 pc census, systems with all known members (stars, brown dwarfs,
#    white dwarfs; planets ignored here). M dwarf (ObjType LM) alone in its system -> single.
r = read_vz(D + "J_A_A_650_A201_tablea1.tsv", idcols=("GaiaEDR3",))
r = r[r.Sys.notna()]
nonplan = r[~r.ObjType.astype(str).str.startswith("Planet")]
nsys = nonplan.groupby("Sys").size()
lm = nonplan[nonplan.ObjType.isin(["LM", "LM?"])].copy()
lm["n"] = lm.Sys.map(nsys)
o = pd.DataFrame(dict(name=lm.ObjName, gaia_dr3=sid(lm.GaiaEDR3), lit_class=np.where(lm.n == 1, "single", "multiple_sep_unknown"),
                      detail="n_members=" + lm.n.astype(str)))
add(o, survey="Reyle2021")

# 7. Ward-Duong et al. 2015 (MNRAS 449, 2618), MinMs: 245 K7-M6 dwarfs within 15 pc (Hipparcos); NACO/PALAO AO
#    (~0.1-10 arcsec) + digitised plates (to ~5 arcmin). Not listed in the companion table -> single.
wd = read_vz(D + "J_MNRAS_449_2618_table1.tsv")
t4 = read_vz(D + "J_MNRAS_449_2618_table4.tsv"); t4 = t4[t4.HIP.notna()]
wmin = t4.groupby(t4.HIP.astype(int)).rho.min()
comp = set(wmin.index); wide = set(wmin[wmin > WIDE].index)
o = pd.DataFrame(dict(name="HIP " + wd.HIP.astype(int).astype(str), ra2000=wd.RAJ2000, dec2000=wd.DEJ2000, ks_lit=wd.Ksmag,
                      lit_class=np.where(wd.HIP.astype(int).isin(wide), "wide_only", np.where(wd.HIP.astype(int).isin(comp), "multiple", "single")),
                      min_sep=wd.HIP.astype(int).map(wmin), detail="",
                      feh=wd["[Fe/H]"], feh_ref="WardDuong2015 compil."))
add(o, survey="WardDuong2015")

# 8. Lamman et al. 2020 (AJ 159, 139): Robo-AO i'-band imaging of 5566 LSPM M dwarfs within ~100 pc (~0.15-4 arcsec,
#    contrast to ~4-6 mag) + Gaia DR2 common-parallax companions. NAO=0 and NGaia=0 -> single.
l = read_vz(D + "J_AJ_159_139_table5.tsv", idcols=("Gaia",))
l = l[l.NAO.notna()]
o = pd.DataFrame(dict(name="LSPM " + l.LSPM, gaia_dr2=sid(l.Gaia),
                      lit_class=np.where((l.NAO == 0) & (l.NGaia == 0), "single", np.where(l.NAO > 0, "multiple", "multiple_sep_unknown")),
                      detail="NAO=" + l.NAO.astype(int).astype(str) + " NGaia=" + l.NGaia.astype(int).astype(str)))
add(o, survey="Lamman2020")

# 9. Ribas et al. 2023 (A&A 670, A139), CARMENES DR1: 362 M dwarfs with ~1-2 m/s radial velocities, typically
#    tens of epochs over ~5 yr. Known binaries closer than ~5 arcsec were excluded from the target list a priori;
#    the Comm column flags double-lined (SB2) / triple (ST3) / visual binaries found later -> multiple.
#    Not flagged and >= 10 RVs -> rv_constant at the km/s level (planet signals of m/s do not matter here).
rb = read_vz(D + "J_A_A_670_A139_table1.tsv")
rb = rb[rb.Karmn.astype(str).str.startswith("J")]
cls = np.where(rb.Comm.fillna("") != "", "multiple", np.where(rb.NRVC >= 10, "rv_constant", "none"))
o = pd.DataFrame(dict(name=rb.Name, karmn=rb.Karmn, lit_class=cls, detail="NRVC=" + rb.NRVC.astype(str) + " " + rb.Comm.fillna("")))
add(o, survey="Ribas2023")

# 10. Mann et al. 2015 (ApJ 804, 64): 183 M dwarfs with spectroscopic [Fe/H] (+-0.08 dex); used only for [Fe/H].
m = read_vz(D + "J_ApJ_804_64_stars.tsv")
m = m[m.RAJ2000.notna()]
o = pd.DataFrame(dict(name=m.Name, ra2000=m.RAJ2000, dec2000=m.DEJ2000, ks_lit=m.Ksmag, lit_class="none", detail="",
                      feh=m["[Fe/H]"], e_feh=m["e_[Fe/H]"], feh_ref="Mann2015"))
add(o, survey="Mann2015")

L = pd.concat(rows, ignore_index=True)
# Ribas 2023 rows: borrow Gaia DR3 / 2MASS ids from Cifuentes 2025 via the Karmn identifier
kmap = L[L.survey == "Cifuentes2025"].drop_duplicates("karmn").set_index("karmn")
ri = L.survey == "Ribas2023"
L.loc[ri, "gaia_dr3"] = L.loc[ri, "karmn"].map(kmap.gaia_dr3)
L.loc[ri, "tmass"] = L.loc[ri, "karmn"].map(kmap.tmass)
for col in ("gaia_dr3", "gaia_dr2", "tmass", "karmn"): L[col] = L[col].fillna("").astype(str)
L.loc[L.survey.eq("Cifuentes2025") & L.feh.notna(), "e_feh"] = np.nan
L.to_csv(R + "data/curated/lit_multiplicity_long.csv", index=False)
print(L.groupby(["survey", "lit_class"]).size().unstack(fill_value=0))
print("rows with Gaia DR3 id:", (L.gaia_dr3 != "").sum(), " DR2 id:", (L.gaia_dr2 != "").sum(),
      " 2MASS id:", (L.tmass != "").sum(), " position only:", ((L.gaia_dr3 == "") & (L.gaia_dr2 == "") & (L.tmass == "")).sum())
