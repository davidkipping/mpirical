"""Type C radius sample: interferometric angular diameters of K/M dwarfs, re-based on Gaia DR4.

Input: data/raw/radius_search/typeC_literature.csv (one row per star per paper, compiled from the papers by a
literature search; see its notes column). For each distinct star:
  - SIMBAD (CfA mirror) epoch-2000 position and proper motion -> position at the DR4 epoch 2017.5 -> nearest DR4 source
    within 4" (HEALPix-range method, scripts/gaia_neighbours.py);
  - Gaia DR4 + 2MASS vetting as for the type B sample (scripts/radius_vet.py, thresholds of scripts/13);
  - radius with the DR4 parallax, R = (theta_LD/2) * d, i.e. R[Rsun] = 0.107516 * theta_LD[mas] * (1000/plx[mas]);
  - M_K from 2MASS Ks (many of these stars are bright enough to be saturated in 2MASS: see ph_qual / ks_msigcom).
Outputs: data/curated/radius_typeC_interferometry.csv (one row per measurement) and
         data/curated/radius_typeC_interferometry_stars.csv (one row per star: error-weighted mean of the independent
         limb-darkened diameters, with a reduced chi-square of their agreement)."""
import sys, os, time, numpy as np, pandas as pd
R0 = "./"
sys.path.insert(0, R0 + "scripts")
import simbad as sb, radius_vet as rv
C = R0 + "data/raw/radius_search/typeC_xmatch/"; os.makedirs(C + "cones", exist_ok=True)
L = pd.read_csv(R0 + "data/raw/radius_search/typeC_literature.csv")
S = L.drop_duplicates("star")[["star", "ra_deg", "dec_deg"]].reset_index(drop=True)

rows = []
for i, r in S.iterrows():
    f = C + f"cones/{r.star.replace(' ', '_')}.csv"
    if not os.path.exists(f):
        for k in range(8):
            try: c = sb.cone(r.ra_deg, r.dec_deg, 3.0); break
            except RuntimeError: time.sleep(15*(k + 1))
        else: raise RuntimeError("cone failed " + r.star)
        c.to_csv(f, index=False)
    c = pd.read_csv(f).sort_values("sep")
    c = c[c.pmra.notna()] if c.pmra.notna().any() else c
    rows.append(c.iloc[0] if len(c) else pd.Series(dtype=object))
B = pd.DataFrame(rows).reset_index(drop=True)
S["simbad_main_id"] = B.main_id; S["pmra"] = B.pmra; S["pmdec"] = B.pmdec
ra0 = B.ra.fillna(S.ra_deg); de0 = B.dec.fillna(S.dec_deg); dt = 17.5
P = pd.DataFrame({"source_id": -(S.index.values + 1),
                  "ra": ra0 + S.pmra.fillna(0)/3.6e6/np.cos(np.radians(de0))*dt, "dec": de0 + S.pmdec.fillna(0)/3.6e6*dt})
nf = C + "dr4_counterparts.csv"
if not os.path.exists(nf):
    import gaia_neighbours as gn
    os.environ["NB_CACHE"] = C + "nb_cache"
    gn.neighbours(P, 4.0).to_csv(nf, index=False)
N0 = pd.read_csv(nf, dtype={"nb_source_id": "int64"}); N0["row"] = -N0.source_id - 1
N0 = N0[N0.nb_g.notna()].sort_values(["row", "nb_sep"])
bm = N0.drop_duplicates("row").set_index("row")
S["source_id"] = pd.array([bm.nb_source_id.get(k, pd.NA) for k in S.index], dtype="Int64")
S["match_sep_2017"] = bm.nb_sep.reindex(S.index)
S["n_dr4_within4as"] = N0.groupby("row").size().reindex(S.index).fillna(0).astype(int)
# The pixel-range fetch can come back silently truncated from the overloaded archive; for stars still unmatched,
# run a direct 4" cone search on gaia_source at the propagated position (cached).
from tap import q
cf = C + "direct_cones.csv"
miss = S.index[S.source_id.isna()]
if len(miss) and not os.path.exists(cf):
    out = []
    for i in miss:
        d = q(f"""SELECT source_id, phot_g_mean_mag, DISTANCE(POINT(ra, dec), POINT({P.ra[i]}, {P.dec[i]}))*3600 AS sep
                 FROM gaiadr4.gaia_source WHERE 1 = CONTAINS(POINT(ra, dec), CIRCLE({P.ra[i]}, {P.dec[i]}, {4/3600}))""")
        out.append(d.assign(row=i))
    pd.concat(out).to_csv(cf, index=False)
if os.path.exists(cf):
    dc = pd.read_csv(cf, dtype={"source_id": "int64"}).sort_values(["row", "sep"]).drop_duplicates("row").set_index("row")
    for i in miss:
        if i in dc.index:
            S.loc[i, "source_id"] = dc.source_id[i]; S.loc[i, "match_sep_2017"] = dc.sep[i]
print("DR4 matched", S.source_id.notna().sum(), "of", len(S), "| unmatched:", list(S.star[S.source_id.isna()]))
D, chk = rv.vet(S.copy(), C, exclude_survey="none")
D["MKs"] = D.ks_m + 5*np.log10(D.parallax/100)
D["e_MKs"] = np.hypot(D.ks_msigcom, 5/np.log(10)*D.parallax_error/D.parallax)
vc = ["star", "simbad_main_id", "source_id", "match_sep_2017", "n_dr4_within4as", "parallax", "parallax_error", "phot_g_mean_mag",
      "bp_rp", "tmass_id", "ks_m", "ks_msigcom", "ph_qual", "cc_flg", "MKs", "e_MKs", "ruwe", "non_single_star", "nss_solutions",
      "n_nb2", "n_nb5", "nb5_desc", "n_env_components", "env_desc"] + [c for c in D.columns if c.startswith("ok_")] + \
     ["gaia_clean", "fail_reasons", "suspected_binary", "binary_evidence"]
V = D[vc]

# ---- per measurement
X = L.merge(V, on="star", how="left")
K = 0.5e-3*215.032   # R[Rsun] per (mas * pc)
X["R_DR4"] = K*X.theta_LD_mas*1000/X.parallax
X["e_R_DR4"] = X.R_DR4*np.hypot(X.e_theta_LD_mas/X.theta_LD_mas, X.parallax_error/X.parallax)
X["plx_ratio_used_over_DR4"] = X.plx_used_mas/X.parallax
X["R_pub_rescaled_minus_R_DR4_pct"] = 100*(X.R_rsun*X.plx_used_mas/X.parallax/X.R_DR4 - 1)
X["indep"] = X.independent_measurement.astype(str).str.lower().isin(["y", "partly"])
X.to_csv(R0 + "data/curated/radius_typeC_interferometry.csv", index=False)

# ---- per star (independent limb-darkened diameters; GJ 551: Anugu 2026 supersedes Rabus 2019, which it re-reduces)
Y = X[X.indep & X.theta_LD_mas.notna() & X.e_theta_LD_mas.notna()].copy()
Y = Y[~((Y.star == "GJ 551") & Y.reference.str.contains("Rabus"))]
def comb(g):
    w = 1/g.e_theta_LD_mas**2; m = (w*g.theta_LD_mas).sum()/w.sum(); e = w.sum()**-0.5
    chi2 = ((g.theta_LD_mas - m)**2*w).sum(); n = len(g)
    e_infl = e*np.sqrt(max(1, chi2/(n - 1))) if n > 1 else e
    return pd.Series(dict(n_meas=n, theta_LD_mean=m, e_theta_LD_stat=e, e_theta_LD=e_infl, chi2_red=chi2/(n - 1) if n > 1 else np.nan,
                          refs=" | ".join(g.reference.str.split(",").str[0] + " " + g.reference.str.extract(r"(\d{4})")[0].fillna("")),
                          Teff_lit=g.Teff_K.dropna().iloc[-1] if g.Teff_K.notna().any() else np.nan,
                          Fbol_lit=g.Fbol_1e8cgs.dropna().iloc[-1] if g.Fbol_1e8cgs.notna().any() else np.nan,
                          feh_lit=g.feh.dropna().iloc[-1] if g.feh.notna().any() else np.nan,
                          binary_note=";".join(sorted(set(g.binary_note.dropna().astype(str))))[:200]))
Z = Y.groupby("star").apply(comb).reset_index().merge(V, on="star", how="left")
Z["R_DR4"] = K*Z.theta_LD_mean*1000/Z.parallax
Z["e_R_DR4"] = Z.R_DR4*np.hypot(Z.e_theta_LD/Z.theta_LD_mean, Z.parallax_error/Z.parallax)
Z["fe_R"] = Z.e_R_DR4/Z.R_DR4
Z["in_scope_MK_ge_4"] = Z.MKs >= 4
Z.to_csv(R0 + "data/curated/radius_typeC_interferometry_stars.csv", index=False)
pd.set_option("display.width", 250)
print(Z[["star", "n_meas", "theta_LD_mean", "e_theta_LD", "chi2_red", "parallax", "R_DR4", "fe_R", "MKs", "ph_qual", "gaia_clean", "fail_reasons"]].to_string())
print("stars with LD diameters:", len(Z), "| M_K>=4:", int(Z.in_scope_MK_ge_4.sum()), "| clean:", int(Z.gaia_clean.sum()))
print("median fractional R error", Z.fe_R.median())
print("published R (rescaled to DR4 plx) - R_DR4 [%]:", X.R_pub_rescaled_minus_R_DR4_pct.describe().round(2).to_dict())
