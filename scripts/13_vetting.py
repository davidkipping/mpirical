"""Gaia DR4 + 2MASS single-star vetting for every star we may use: the 40 pc pool, literature stars, and members of
El-Badry et al. (2021) wide pairs (5-60 arcsec, both stars M_G 7-17). Writes data/curated/star_vetting.csv
(one row per DR4 source) with pass/fail columns for each check and a text field 'fail_reasons'.

Checks (all must pass for 'gaia_clean'):
  plx      parallax/error > 100 (parallax better than 1%)
  astsol   astrometry from the standard single-star solution (astrometry_origin = all_source_astrometry), ruwe present,
           unreliable_astrometry = False
  ruwe     RUWE < 1.2 (RUWE = renormalised unit-weight error: ~1 for a well-behaved single star; binaries with
           photocentre wobble or partially resolved companions push it up)
  ipd      ipd_frac_multi_peak <= 2  (percent of scans where the onboard image showed two peaks)
           and ipd_gof_harmonic_amplitude below the 95th percentile of clean reference stars at the same G
           (image-fit quality varying with scan angle: sign of a ~0.1-1" pair)
  nss      not in any DR4 non-single-star table (all_source_flags.non_single_star = 0)
  photflag blended = 0 and unreliable_g_photometry = False
  nbr      no other Gaia DR3 source within 2 arcsec (from gaiadr4.dr3_neighbourhood); optionally (DO_NB5=1) no DR4
           source within 5 arcsec brighter than G_star + 5
  rv       Gaia RVS radial-velocity constancy: rv_renormalised_gof < 4 (needs >= 10 transits; applied for G < 12.5),
           epoch RV scatter / typical error (std_dev_over_rms_err_rv) < 2 (applied for G < 14), rv_assumed_sb2 False,
           fraction_double_lined < 0.1. Fainter stars are untested and pass by default (flag rv_tested).
  tmass    2MASS Ks quality 'A', Ks error <= 0.03 mag, best-neighbour separation < 1", no other Gaia source matched
           to the same 2MASS source (number_of_mates = 0), and no two DR4 sources sharing one 2MASS source.
  (The 2MASS contamination/confusion flag cc_flg is not in the Gaia archive copy of 2MASS and the VizieR 2MASS
   service was unreachable, so it is not applied; the 5-arcsec Gaia neighbour check covers stellar contamination.)
"""
import sys, os, subprocess, numpy as np, pandas as pd
R = "./"
sys.path.insert(0, R + "scripts"); import gaia_fetch as gf
from vz_io import read_vz
C = R + "data/raw/gaia_pool/"
def cached(name, fn):
    f = C + name
    if not os.path.exists(f): fn().to_csv(f, index=False)
    return pd.read_csv(f)

pool = pd.read_csv(C + "dr4_tmass_pool_plx25.csv", dtype={"dr3_source_id": "Int64"})
pool = pool[pool.MKs.between(3.5, 11.5)]
lit = pd.read_csv(R + "data/curated/lit_multiplicity_long_dr4.csv", dtype={"dr4_id": "Int64", "dr3_id": "Int64"})
lit_ids = set(lit.dr4_id.dropna().astype("int64"))

# wide pairs: El-Badry 2021 (EDR3 ids) -> DR4
e = read_vz(R + "data/raw/wide_pairs/elbadry21_plx12_sep5-60.tsv", idcols=("Source1", "Source2"))
for k in "12": e["MG" + k] = e["Gmag" + k] + 5*np.log10(e["Plx" + k]/100)
e = e[(e.BinType == "MSMS") & e.MG1.between(7, 17) & e.MG2.between(7, 17)].copy()
e["Source1"] = e.Source1.astype("int64"); e["Source2"] = e.Source2.astype("int64")
m34 = cached("pairs_dr3_to_dr4.csv", lambda: gf.dr3_to_dr4(pd.concat([e.Source1, e.Source2])))
mp = dict(zip(m34.dr3_source_id, m34.source_id))
mp = {int(a): int(b) for a, b in mp.items()}
e["dr4_1"] = pd.array([mp.get(int(v), pd.NA) for v in e.Source1], dtype="Int64")
e["dr4_2"] = pd.array([mp.get(int(v), pd.NA) for v in e.Source2], dtype="Int64")
e.to_csv(C + "elbadry_mm_candidates_dr4.csv", index=False)
pair_ids = set(pd.concat([e.dr4_1, e.dr4_2]).dropna().astype("int64"))

need = sorted((lit_ids | pair_ids) - set(pool.source_id))
print("pool", len(pool), "lit", len(lit_ids), "pair stars", len(pair_ids), "extra to fetch", len(need), flush=True)
def _extra():
    pre = pd.read_csv(C + "prefetch_gaia.csv") if os.path.exists(C + "prefetch_gaia.csv") else pd.DataFrame(columns=["source_id"])
    pre = pre[pre.source_id.isin(need)]
    rest = sorted(set(need) - set(pre.source_id))
    return pd.concat([pre, gf.gaia_by_dr4(rest)], ignore_index=True) if rest else pre
xg = cached("extra_gaia.csv", _extra)
xm = cached("extra_dr3map.csv", lambda: gf._run("""SELECT source_id, dr3_source_id, angular_distance, probable_match
                   FROM gaiadr4.dr3_neighbourhood WHERE source_id IN ({ids})""", need, n=1000))
xm["pm_ok"] = xm.probable_match.astype(str).str.lower().isin(["true", "1", "t"])
xm = xm.sort_values(["source_id", "pm_ok", "angular_distance"], ascending=[True, False, True]).drop_duplicates("source_id")
xt = cached("extra_tmass.csv", lambda: gf.tmass_by_dr3(xm.dr3_source_id))
xm["dr3_source_id"] = xm.dr3_source_id.astype("Int64"); xt["dr3_source_id"] = xt.dr3_source_id.astype("Int64")
xt = xt.drop_duplicates("dr3_source_id")
xg = xg.merge(xm[["source_id", "dr3_source_id", "pm_ok"]], on="source_id", how="left").merge(xt, on="dr3_source_id", how="left")
xg["MKs"] = xg.ks_m + 5*np.log10(xg.parallax/100)
xg["MG"] = xg.phot_g_mean_mag + 5*np.log10(xg.parallax/100)
S = pd.concat([pool, xg], ignore_index=True).drop_duplicates("source_id")
S = S[S.MKs.between(3.5, 11.5) | S.source_id.isin(lit_ids | pair_ids)]
print("stars to vet", len(S), flush=True)

fl = cached("vet_flags.csv", lambda: gf.flags_by_dr4(S.source_id))
rvs_ids = S.loc[S.rv_nb_transits.fillna(0) > 0, "source_id"]
rs = cached("vet_rvstats.csv", lambda: gf.rvstats_by_dr4(rvs_ids))
S = S.merge(fl.drop_duplicates("source_id"), on="source_id", how="left").merge(rs.drop_duplicates("source_id"), on="source_id", how="left")

tb = lambda s: s.astype(str).str.lower().isin(["true", "1", "t"])
chk = pd.DataFrame(index=S.index)
chk["plx"] = S.parallax_over_error > 100
chk["astsol"] = (S.astrometry_origin == "all_source_astrometry") & S.ruwe.notna() & ~tb(S.unreliable_astrometry)
chk["ruwe"] = S.ruwe < 1.2
# DR4's ipd_gof_harmonic_amplitude has a brightness-dependent scale (median ~0.07-0.15, unlike DR3's ~0.02-0.05),
# so the cut is the 95th percentile of a reference set (RUWE < 1.1, no multi-peak windows) in 1-mag G bins.
ref = S[(S.ruwe < 1.1) & (S.ipd_frac_multi_peak == 0) & S.MKs.between(4, 11)]
gb = np.arange(5, 20.1, 1.0); gc = 0.5*(gb[1:] + gb[:-1])
q95 = np.array([ref.ipd_gof_harmonic_amplitude[(ref.phot_g_mean_mag >= a) & (ref.phot_g_mean_mag < b)].quantile(0.95)
                if ((ref.phot_g_mean_mag >= a) & (ref.phot_g_mean_mag < b)).sum() > 30 else np.nan for a, b in zip(gb[:-1], gb[1:])])
ok = np.isfinite(q95); S["ipd_gof_amp_limit"] = np.interp(S.phot_g_mean_mag, gc[ok], q95[ok])
pd.DataFrame(dict(G_centre=gc, ipd_gof_amp_q95=q95)).to_csv(C + "ipd_gof_amp_limits.csv", index=False)
chk["ipd"] = (S.ipd_frac_multi_peak <= 2) & (S.ipd_gof_harmonic_amplitude < S.ipd_gof_amp_limit)
chk["nss"] = S.non_single_star.fillna(0) == 0
chk["photflag"] = (S.blended.fillna(0) == 0) & ~tb(S.unreliable_g_photometry)
# Usable brightness limits, found empirically for these red stars (scripts/13 notes in the report): the RV
# goodness-of-fit flags 6-26% of otherwise clean stars at G = 12.5-14 (a calibration effect, not binaries), so it is
# used only for G < 12.5; the epoch RV scatter / error ratio is well behaved (1-4% flagged) to G = 14.
G_GOF, G_SD = 12.5, 14.0
rvt = (S.rv_nb_transits.fillna(0) >= 10) & (S.phot_g_mean_mag < G_GOF)
sdt = S.std_dev_over_rms_err_rv.notna() & (S.phot_g_mean_mag < G_SD)
S["rv_tested"] = rvt | sdt
rv_bad = (rvt & (S.rv_renormalised_gof > 4)) | tb(S.rv_assumed_sb2) | (S.fraction_double_lined.fillna(0) >= 0.1) \
         | (sdt & (S.std_dev_over_rms_err_rv > 2))
chk["rv"] = ~rv_bad
chk["tmass"] = S.ph_qual.astype(str).str[2].eq("A") & (S.ks_msigcom <= 0.03) & (S.tm_sep < 1.0) & (S.number_of_mates == 0)
chk["tmass"] &= ~S.tmass_id.duplicated(keep=False)   # one 2MASS source claimed by two DR4 sources (DR3 source split in DR4)
# Neighbours within 2": gaiadr4.dr3_neighbourhood lists every Gaia DR3 source within 2" of each DR4 source. Any DR3
# source there other than the star's own counterpart (probable_match) is a neighbour -> fail. This catches
# companions/background stars that would blend in 2MASS (2MASS images have ~2.5-3" resolution).
# The full 5" search with DR4 itself (scripts/gaia_neighbours.py) is too slow on the current archive (~1 s per
# sky pixel); it is run only when DO_NB5=1, for stars passing every other check.
dm = pd.concat([pd.read_csv(C + "pool_dr3map.csv"), pd.read_csv(C + "extra_dr3map.csv")]).drop_duplicates(["source_id", "dr3_source_id"])
dm["is_match"] = dm.probable_match.astype(str).str.lower().isin(["true", "1", "t"])
own = dm[dm.is_match].sort_values("angular_distance").drop_duplicates("source_id").set_index("source_id").dr3_source_id
dm["own"] = dm.source_id.map(own) == dm.dr3_source_id
nb2 = dm[~dm.own & (dm.angular_distance < 2000)].groupby("source_id").agg(n_nb2=("dr3_source_id", "size"),
                                                                          nb2_min_sep_mas=("angular_distance", "min"))
S = S.merge(nb2, left_on="source_id", right_index=True, how="left"); S["n_nb2"] = S.n_nb2.fillna(0).astype(int)
S["has_dr3_map"] = S.source_id.isin(dm.source_id)
chk["nbr"] = (S.n_nb2 == 0).values
S["nb5_searched"] = False; S["n_nb"] = 0
if os.environ.get("DO_NB5"):
    cand = S[chk.all(axis=1).values]
    nbf = C + "vet_neighbours.csv"; posf = C + "vet_positions.csv"
    searched = set(pd.read_csv(posf).source_id) if (os.path.exists(nbf) and os.path.exists(posf)) else set()
    new = cand[~cand.source_id.isin(searched)]
    if len(new):
        new[["source_id", "ra", "dec"]].to_csv(C + "vet_positions_new.csv", index=False)
        subprocess.run(["./.venv-analysis/bin/python", R + "scripts/gaia_neighbours.py",
                        C + "vet_positions_new.csv", C + "vet_neighbours_new.csv", "5"], check=True)
        pd.concat([pd.read_csv(nbf) if searched else None, pd.read_csv(C + "vet_neighbours_new.csv")]).to_csv(nbf, index=False)
        pd.concat([pd.read_csv(posf) if searched else None, new[["source_id", "ra", "dec"]]]).to_csv(posf, index=False)
    searched = set(pd.read_csv(posf).source_id); nb = pd.read_csv(nbf).merge(S[["source_id", "phot_g_mean_mag"]], on="source_id")
    bright = nb[nb.nb_g < nb.phot_g_mean_mag + 5]
    n5 = bright.groupby("source_id").size()
    S["nb5_searched"] = S.source_id.isin(searched); S["n_nb"] = S.source_id.map(n5).fillna(0).astype(int).values
    chk["nbr"] = chk["nbr"].values & (S.n_nb == 0).values
S = pd.concat([S, chk.add_prefix("ok_")], axis=1)
S["gaia_clean"] = chk.all(axis=1)
S["fail_reasons"] = chk.apply(lambda r: ";".join(c for c in chk.columns if not r[c]), axis=1)
S["MG"] = S.phot_g_mean_mag + 5*np.log10(S.parallax/100)
S["GK"] = S.phot_g_mean_mag - S.ks_m
S.to_csv(R + "data/curated/star_vetting.csv", index=False)
print("vetted", len(S), "clean", S.gaia_clean.sum())
print((~chk).sum().rename("n_fail"))
