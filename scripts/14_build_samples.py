"""Build the gold / silver single-star sample and the clean wide-pair sample from the vetting table (scripts/13)
and the literature table (scripts/11-12).

gold   : called single (or only wide companions > 10") by at least one literature survey, never called a close
         multiple or radial-velocity variable by any survey, AND passes every Gaia/2MASS check.
silver : passes every Gaia/2MASS check, lies within 40 pc, but is not in any of the literature surveys.
reject : everything else, with the reason(s).
Science range: 4.0 <= M_Ks <= 11.0 (Mann et al. 2019 range; M_Ks = 4 is ~0.7 Msun).
Outputs: data/curated/gold_singles.csv (all vetted stars in range, with tier and reasons),
         data/curated/wide_pairs_gk.csv"""
import numpy as np, pandas as pd
R = "./"
S = pd.read_csv(R + "data/curated/star_vetting.csv", dtype={"dr3_source_id": "Int64"})
L = pd.read_csv(R + "data/curated/lit_multiplicity_long_dr4.csv", dtype={"dr4_id": "Int64", "dr3_id": "Int64"})
L = L[L.dr4_id.notna()].copy(); L["dr4_id"] = L.dr4_id.astype("int64")

# ---- literature summary per star
g = L.groupby("dr4_id")
agg = pd.DataFrame(dict(
    lit_surveys=g.survey.apply(lambda s: ";".join(sorted(set(s)))),
    n_single=g.lit_class.apply(lambda s: s.isin(["single", "wide_only"]).sum()),
    n_wide=g.lit_class.apply(lambda s: (s == "wide_only").sum()),
    n_close=g.lit_class.apply(lambda s: (s == "multiple").sum()),
    n_unknown=g.lit_class.apply(lambda s: (s == "multiple_sep_unknown").sum()),
    rv_const=g.lit_class.apply(lambda s: (s == "rv_constant").sum()),
    rv_var=g.lit_class.apply(lambda s: (s == "rv_variable").sum()),
    lit_names=g.name.apply(lambda s: " | ".join(dict.fromkeys(map(str, s)))),
))
agg["lit_multiplicity_surveys"] = g.apply(lambda d: ";".join(sorted(set(d.survey[d.lit_class.isin(
    ["single", "wide_only", "multiple", "multiple_sep_unknown"])]))))
# metallicity: Mann 2015 (+-0.08 dex) > Ward-Duong 2015 compilation (+-0.15) > Cifuentes 2025 compilation (+-0.15)
pri = {"Mann2015": (0, 0.08), "WardDuong2015": (1, 0.15), "Cifuentes2025": (2, 0.15)}
F = L[L.feh.notna() & L.survey.isin(pri)].copy()
F["rank"] = F.survey.map(lambda s: pri[s][0]); F["e_feh_adopt"] = F.survey.map(lambda s: pri[s][1])
F = F.sort_values(["dr4_id", "rank"]).drop_duplicates("dr4_id").set_index("dr4_id")
agg["feh"] = F.feh; agg["e_feh"] = F.e_feh_adopt; agg["feh_src"] = F.survey
S = S.merge(agg, left_on="source_id", right_index=True, how="left")
S["in_lit"] = S.lit_surveys.notna()
S["lit_single"] = (S.n_single.fillna(0) >= 1) & (S.n_close.fillna(0) == 0) & (S.rv_var.fillna(0) == 0) \
                  & ((S.n_unknown.fillna(0) == 0) | (S.n_wide.fillna(0) >= 1))
inrange = S.MKs.between(4.0, 11.0)
T = S[inrange].copy()
T["in_pool40pc"] = T.parallax > 25
T["tier"] = np.where(T.lit_single & T.gaia_clean, "gold",
            np.where(~T.in_lit & T.gaia_clean & T.in_pool40pc, "silver", "reject"))
def why(r):
    w = []
    if r.in_lit and not r.lit_single:
        if r.n_close > 0: w.append("lit_close_multiple")
        if r.rv_var > 0: w.append("lit_rv_variable")
        if r.n_unknown > 0 and r.n_wide == 0: w.append("lit_multiple_sep_unknown")
        if r.n_single == 0 and r.n_close == 0 and r.n_unknown == 0 and r.rv_var == 0: w.append("lit_no_multiplicity_survey")
    if not r.in_lit and not r.in_pool40pc: w.append("not_in_lit_and_beyond_40pc")
    if not r.gaia_clean: w += ["gaia_" + x for x in str(r.fail_reasons).split(";") if x]
    return ";".join(w)
T["reject_reasons"] = T.apply(why, axis=1)
T.loc[T.tier != "reject", "reject_reasons"] = ""
T["e_GK"] = np.hypot(T.ks_msigcom, 2.5/np.log(10)/T.phot_g_mean_flux_over_error)
keep = ["source_id", "dr3_source_id", "tmass_id", "ra", "dec", "parallax", "parallax_error", "phot_g_mean_mag", "bp_rp",
        "ks_m", "ks_msigcom", "MG", "MKs", "GK", "e_GK", "ruwe", "ipd_frac_multi_peak", "ipd_gof_harmonic_amplitude",
        "non_single_star", "n_nb2", "nb2_min_sep_mas", "rv_nb_transits", "rv_renormalised_gof", "std_dev_over_rms_err_rv", "rv_tested",
        "grvs_mag", "lit_names", "lit_surveys", "lit_multiplicity_surveys", "n_single", "n_wide", "n_close", "n_unknown",
        "rv_const", "rv_var", "feh", "e_feh", "feh_src", "in_pool40pc", "gaia_clean", "fail_reasons", "tier", "reject_reasons"]
T[keep].to_csv(R + "data/curated/gold_singles.csv", index=False)
print(T.tier.value_counts())
print("gold with [Fe/H]:", ((T.tier == "gold") & T.feh.notna()).sum(), " silver with [Fe/H]:", ((T.tier == "silver") & T.feh.notna()).sum())

# ---- wide pairs
E = pd.read_csv(R + "data/raw/gaia_pool/elbadry_mm_candidates_dr4.csv", dtype={"dr4_1": "Int64", "dr4_2": "Int64", "Source1": "Int64", "Source2": "Int64"}).dropna(subset=["dr4_1", "dr4_2"])
E["dr4_1"] = E.dr4_1.astype("int64"); E["dr4_2"] = E.dr4_2.astype("int64")
cols = ["source_id", "ra", "dec", "parallax", "parallax_error", "pmra", "pmdec", "phot_g_mean_mag", "phot_g_mean_flux_over_error",
        "ks_m", "ks_msigcom", "tmass_id", "MG", "MKs", "GK", "gaia_clean", "fail_reasons", "n_nb2", "feh"]
A = S[cols].add_suffix("_a"); B = S[cols].add_suffix("_b")
P = E.merge(A, left_on="dr4_1", right_on="source_id_a").merge(B, left_on="dr4_2", right_on="source_id_b")
# order so that star 1 is the brighter in G
sw = P.phot_g_mean_mag_b < P.phot_g_mean_mag_a
for c in cols:
    a, b = P[c + "_a"].copy(), P[c + "_b"].copy()
    P[c + "_1"] = np.where(sw, b, a); P[c + "_2"] = np.where(sw, a, b)
P = P.drop(columns=[c + s for c in cols for s in ("_a", "_b")])
dra = (P.ra_2 - P.ra_1)*np.cos(np.radians(P.dec_1))*3600; dde = (P.dec_2 - P.dec_1)*3600
P["sep_arcsec"] = np.hypot(dra, dde)
P["dplx_sig"] = (P.parallax_1 - P.parallax_2).abs()/np.hypot(P.parallax_error_1, P.parallax_error_2)
pm_orb = 0.44*P.parallax_1**1.5*P.sep_arcsec**-0.5      # El-Badry+2021 bound-orbit limit (mas/yr)
P["dpm"] = np.hypot(P.pmra_1 - P.pmra_2, P.pmdec_1 - P.pmdec_2); P["dpm_lim"] = pm_orb
def soft_clean(fr):    # the companion itself is > 5" so 'nbr' cannot be caused by it; all other checks must pass
    return fr.fillna("").str.len() == 0
P["ok_both"] = soft_clean(P.fail_reasons_1) & soft_clean(P.fail_reasons_2)
P["ok_range"] = P.MKs_1.between(4, 11) & P.MKs_2.between(4, 11)
P["ok_kin"] = (P.dplx_sig < 4) & (P.dpm < P.dpm_lim + 1.0)
P["ok_2mass"] = (P.tmass_id_1 != P.tmass_id_2) & P.ks_m_1.notna() & P.ks_m_2.notna() & (P.sep_arcsec >= 5)
P["clean"] = P.ok_both & P.ok_range & P.ok_kin & P.ok_2mass
P["dG"] = P.phot_g_mean_mag_2 - P.phot_g_mean_mag_1
P["dK_2mass"] = P.ks_m_2 - P.ks_m_1; P["e_dK_2mass"] = np.hypot(P.ks_msigcom_1, P.ks_msigcom_2)
rng = np.random.default_rng(42); P["holdout"] = rng.random(len(P)) < 0.5
P.to_csv(R + "data/curated/wide_pairs_gk.csv", index=False)
print("pairs:", len(P), "clean:", P.clean.sum(), "| fail both-clean", (~P.ok_both).sum(), "range", (~P.ok_range).sum(),
      "kinematics", (~P.ok_kin).sum(), "2MASS", (~P.ok_2mass).sum())
print(pd.cut(P.loc[P.clean, "dG"], [0, 0.5, 1, 2, 3, 4, 6]).value_counts().sort_index())
