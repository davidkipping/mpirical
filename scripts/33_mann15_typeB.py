"""Type B radius sample: Mann et al. (2015, ApJ 804, 64) single stars, re-based on Gaia DR4.

Mann+15 give, per star, bolometric flux Fbol, effective temperature Teff (from spectra, calibrated on interferometric
stars), radius R = d*sqrt(Fbol/(sigma Teff^4)) and a mass M that is NOT measured (it comes from M_K via an older relation).
The table does not list the parallax they used, so we recover it exactly from R, Fbol and Teff:
    plx_M15 = sqrt(Fbol/(sigma Teff^4)) / R
and its fractional error from the quoted radius error, (e_R/R)^2 = (e_F/2F)^2 + (2 e_T/T)^2 + (e_plx/plx)^2.

Steps
 1. parse the fixed-width table (data/raw/kipping_repo/Mann2015_Tables5_6_7.txt);
 2. identify each star in SIMBAD (cone at the Mann+15 J2000 position; CfA mirror) -> Gaia DR3 id -> DR4 id;
    cross-checked against the earlier position match in data/curated/lit_multiplicity_long_dr4.csv;
 3. Gaia DR4 astrometry/photometry, all_source_flags (non-single-star bitmask), RVS epoch-RV statistics, DR3->2MASS,
    DR3 neighbours within 2", DR4 neighbours within 5" (scripts/gaia_neighbours.py), NSS solutions, the SEAPipe
    environment table (close components found around each source), 2MASS cc_flg from IRSA;
 4. the vetting checks of scripts/13_vetting.py, with the same thresholds;
 5. R with the DR4 parallax: R_DR4 = R_M15 * plx_M15/plx_DR4, error recomputed with the DR4 parallax error;
 6. binary flags from Gaia and from the literature multiplicity compilation (scripts/11-12).
Output: data/curated/radius_typeB_mann15_dr4.csv
"""
import sys, os, subprocess, numpy as np, pandas as pd
R0 = "./"
sys.path.insert(0, R0 + "scripts")
import gaia_fetch as gf, simbad as sb
from tap import q
C = R0 + "data/raw/radius_search/mann15_xmatch/"; os.makedirs(C, exist_ok=True)
def cached(name, fn):
    f = C + name
    if not os.path.exists(f): fn().to_csv(f, index=False)
    return pd.read_csv(f, dtype={"gaia_dr3": str, "oid": str})

# ---- 1. parse
L = [l for l in open(R0 + "data/raw/kipping_repo/Mann2015_Tables5_6_7.txt").read().splitlines()[67:] if l.strip()]
cs = [(0,16,'name'),(17,27,'cns3'),(28,37,'ra'),(38,47,'dec'),(48,56,'Fbol'),(57,64,'e_Fbol'),(65,69,'Teff'),
      (70,72,'e_Teff'),(73,79,'R_M15'),(80,86,'e_R_M15'),(87,93,'M_M15'),(94,100,'e_M_M15'),(101,106,'feh'),
      (107,111,'e_feh'),(112,118,'spt'),(249,255,'Ks_syn'),(256,261,'e_Ks_syn'),(262,268,'G_syn')]
M = pd.DataFrame({n: [l[a:b].strip() for l in L] for a, b, n in cs})
for c in M.columns:
    if c not in ("name", "cns3", "spt"): M[c] = pd.to_numeric(M[c])
assert len(M) == 183
SIG, RSUN, PC = 5.670374e-5, 6.957e10, 3.0857e18
ang = np.sqrt(M.Fbol*1e-8/(SIG*M.Teff**4))                        # R/d (radians)
M["theta_LD_equiv_mas"] = 2*ang*206264806.2                         # equivalent angular diameter
M["plx_M15"] = 1000/(M.R_M15*RSUN/ang/PC)
fr2 = (M.e_R_M15/M.R_M15)**2 - (0.5*M.e_Fbol/M.Fbol)**2 - (2*M.e_Teff/M.Teff)**2
M["fe_plx_M15"] = np.sqrt(fr2.clip(lower=0))                        # implied fractional parallax error (rounding-limited)
M["e_plx_M15"] = M.fe_plx_M15*M.plx_M15

# ---- 2. SIMBAD identification
def _sim():
    from concurrent.futures import ThreadPoolExecutor
    import time
    os.makedirs(C + "cones", exist_ok=True)
    def one(i):
        r = M.loc[i]; f = C + f"cones/{i}.csv"
        if os.path.exists(f): return pd.read_csv(f, dtype={"oid": str}).assign(row=i)
        for k in range(8):
            try: c = sb.cone(r.ra, r.dec, 12.0); break
            except RuntimeError: time.sleep(15*(k + 1))
        else: raise RuntimeError(f"SIMBAD cone failed for row {i}")
        c.to_csv(f, index=False); return c.assign(row=i)
    with ThreadPoolExecutor(max_workers=4) as ex: rows = list(ex.map(one, M.index))
    return pd.concat(rows, ignore_index=True)
# The SIMBAD mirror times out on identifier lookups, so SIMBAD is used only for the epoch-2000 position and proper
# motion of the object nearest the Mann+15 position; the DR4 counterpart is then found directly in DR4 around the
# position moved to epoch 2017.5, choosing the source that is closest and whose G agrees with Mann+15's synthetic G.
_sim()  # make sure all cones are cached (without the identifier step)
S = pd.concat([pd.read_csv(C + f"cones/{i}.csv", dtype={"oid": str}).assign(row=i) for i in M.index], ignore_index=True)
S = S[S.otype.astype(str).str.contains(r"\*|PM|Star|BY|Fl|Er|Ro|dM|Low|V", regex=True) | S.pmra.notna()]
best = S.sort_values(["row", "sep"]).drop_duplicates("row").set_index("row")
M["simbad_id"] = best.main_id.reindex(M.index); M["simbad_sep"] = best.sep.reindex(M.index)
dt = 2017.5 - 2000.0
pmra = best.pmra.reindex(M.index); pmde = best.pmdec.reindex(M.index)
ra0 = best.ra.reindex(M.index).fillna(M.ra); de0 = best.dec.reindex(M.index).fillna(M.dec)
haspm = pmra.notna()
P = pd.DataFrame({"source_id": -(M.index.values + 1),
                  "ra": ra0 + pmra.fillna(0)/3.6e6/np.cos(np.radians(de0))*dt, "dec": de0 + pmde.fillna(0)/3.6e6*dt})
nbf0 = C + "dr4_counterparts.csv"
if not os.path.exists(nbf0):
    import gaia_neighbours as gn
    os.environ["NB_CACHE"] = C + "nb_cache"
    a = gn.neighbours(P[haspm.values], 6.0); b = gn.neighbours(P[~haspm.values], 40.0) if (~haspm).any() else None
    pd.concat([a, b]).to_csv(nbf0, index=False)
N0 = pd.read_csv(nbf0, dtype={"nb_source_id": "int64"}); N0["row"] = -N0.source_id - 1
N0 = N0.merge(M[["G_syn"]], left_on="row", right_index=True)
N0["dG"] = (N0.nb_g - N0.G_syn).abs()
N0 = N0[N0.dG < 0.75]
N0["score"] = N0.nb_sep + 5*N0.dG
bm = N0.sort_values(["row", "score"]).drop_duplicates("row").set_index("row")
M["source_id"] = pd.array([bm.nb_source_id.get(k, pd.NA) for k in M.index], dtype="Int64")
M["match_sep_2017"] = bm.nb_sep.reindex(M.index); M["match_dG"] = bm.dG.reindex(M.index)
M["n_dr4_candidates"] = N0.groupby("row").size().reindex(M.index).fillna(0).astype(int)
print("DR4-identified:", M.source_id.notna().sum(), "of", len(M))
# cross-check against the earlier position match (scripts/12) for the Mann2015 rows
Lm = pd.read_csv(R0 + "data/curated/lit_multiplicity_long_dr4.csv", dtype={"dr4_id": "Int64"})
Lm = Lm[Lm.survey == "Mann2015"]
prev = dict(zip(Lm.name, Lm.dr4_id))
M["dr4_id_prev_posmatch"] = pd.array([prev.get(n, pd.NA) for n in M.name], dtype="Int64")
# Barnard's star (10.4"/yr) was missed by the automatic step; its DR4 source was found by a direct cone search at the
# position moved to epoch 2017.5 (G = 8.2, pmdec = 10364 mas/yr).
MANUAL = {"PM I17578+0441N": 4472832822427129472}
for k, v in MANUAL.items():
    M.loc[(M.name == k) & M.source_id.isna(), "source_id"] = v
fb = M.source_id.isna() & M.dr4_id_prev_posmatch.notna()      # fall back to the earlier position match (scripts/12)
M.loc[fb, "source_id"] = M.loc[fb, "dr4_id_prev_posmatch"]; M["match_method"] = np.where(fb, "earlier_position_match", np.where(M.source_id.notna(), "simbad_pm+dr4", ""))
M.loc[M.name.isin(list(MANUAL)), "match_method"] = "manual_cone"
print("fallback to earlier match:", int(fb.sum()), "| still unmatched:", int(M.source_id.isna().sum()), list(M.loc[M.source_id.isna(), "name"]))
dis = M.source_id.notna() & M.dr4_id_prev_posmatch.notna() & (M.source_id != M.dr4_id_prev_posmatch)
print("disagree with earlier position match:", int(dis.sum()))
import radius_vet
D, chk = radius_vet.vet(M, C, exclude_survey="Mann2015")   # Gaia/2MASS fetch, checks, binary flags (scripts/radius_vet.py)

# ---- 5. DR4-based radius and M_K
D["plx_ratio_M15_over_DR4"] = D.plx_M15/D.parallax
D["R_DR4"] = D.R_M15*D.plx_ratio_M15_over_DR4
fR_noplx = np.sqrt((0.5*D.e_Fbol/D.Fbol)**2 + (2*D.e_Teff/D.Teff)**2)
D["fe_R_noplx"] = fR_noplx
D["e_R_DR4"] = D.R_DR4*np.sqrt(fR_noplx**2 + (D.parallax_error/D.parallax)**2)
D["dR_pct"] = 100*(D.R_DR4/D.R_M15 - 1)
D["dR_sigma_M15plx"] = (D.R_DR4 - D.R_M15)/(D.R_M15*D.fe_plx_M15).replace(0, np.nan)
D["MKs"] = D.ks_m + 5*np.log10(D.parallax/100)
D["e_MKs"] = np.hypot(D.ks_msigcom, 5/np.log(10)*D.parallax_error/D.parallax)
D["Ks_minus_Ks_syn"] = D.ks_m - D.Ks_syn
D["MG"] = D.phot_g_mean_mag + 5*np.log10(D.parallax/100)

keep = ["name", "cns3", "simbad_id", "ra", "dec", "dr3_id", "source_id", "dr4_id_prev_posmatch", "simbad_sep",
        "match_method", "match_sep_2017", "match_dG", "n_dr4_candidates", "spt", "Fbol", "e_Fbol", "Teff", "e_Teff", "R_M15", "e_R_M15", "M_M15", "e_M_M15", "feh", "e_feh",
        "theta_LD_equiv_mas", "plx_M15", "e_plx_M15", "fe_plx_M15", "parallax", "parallax_error", "plx_ratio_M15_over_DR4",
        "R_DR4", "e_R_DR4", "fe_R_noplx", "dR_pct", "dR_sigma_M15plx",
        "tmass_id", "ks_m", "ks_msigcom", "ph_qual", "cc_flg", "Ks_syn", "Ks_minus_Ks_syn", "MKs", "e_MKs", "MG",
        "phot_g_mean_mag", "bp_rp", "ruwe", "ipd_frac_multi_peak", "ipd_gof_harmonic_amplitude", "ipd_gof_amp_limit",
        "plx_source", "ruwe_adopted", "astrometry_origin", "non_single_star", "nss_solutions", "rv_nb_transits", "rv_renormalised_gof",
        "std_dev_over_rms_err_rv", "rv_tested", "n_nb2", "nb2_min_sep_mas", "n_nb5", "nb5_min_sep", "nb5_desc",
        "n_env_components", "env_desc"] + [c for c in D.columns if c.startswith("ok_")] + \
       ["gaia_clean", "fail_reasons", "lit_multiplicity", "lit_says_multiple", "suspected_binary", "binary_evidence"]
D[keep].to_csv(R0 + "data/curated/radius_typeB_mann15_dr4.csv", index=False)
print("rows", len(D), "DR4 matched", D.source_id.notna().sum(), "gaia_clean", int(D.gaia_clean.sum()),
      "suspected binaries", int(D.suspected_binary.sum()))
print((~chk).sum().rename("n_fail"))
print(D.dR_pct.describe())
