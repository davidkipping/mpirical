"""Helpers to pull Gaia DR4 / DR3-2MASS data for lists of source identifiers (chunked IN-lists via sync TAP)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "./scripts"); from tap import q

GCOLS = """g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.parallax_over_error, g.pmra, g.pmdec,
 g.phot_g_mean_mag, g.phot_g_mean_flux_over_error, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp, g.ruwe,
 g.astrometric_excess_noise, g.astrometric_params, g.visibility_periods_used,
 g.ipd_frac_multi_peak, g.ipd_gof_harmonic_amplitude, g.ipd_frac_odd_win, g.ipd_frac_high_gof,
 g.blended, g.unreliable_astrometry, g.unreliable_g_photometry, g.g_photometry_origin, g.astrometry_origin,
 g.phot_proc_flag, g.radial_velocity, g.radial_velocity_error, g.rv_nb_transits, g.rv_renormalised_gof,
 g.rv_assumed_sb2, g.fraction_double_lined, g.rv_single_outlier_probability, g.rv_expected_sig_to_noise,
 g.has_systemic_rv, g.grvs_mag, g.rv_invalid_reason, g.phot_variable_flag, g.teff, g.mh, g.logg"""
TCOLS = """b.source_id AS dr3_source_id, t.designation AS tmass_id, t.ra AS tm_ra, t.dec AS tm_dec, t.j_m, t.h_m, t.ks_m,
 t.ks_msigcom, t.ph_qual, t.j_date, b.number_of_neighbours, b.number_of_mates, b.angular_distance AS tm_sep"""

def _chunks(ids, n):
    ids = list(dict.fromkeys(int(i) for i in ids if pd.notna(i) and str(i) != ""))
    for k in range(0, len(ids), n): yield ids[k:k + n]

def _run(tmpl, ids, n=800, key=None, tries=3):
    """Run tmpl for chunks of ids. The archive sometimes returns silently truncated results when overloaded, so if
    `key` is given and fewer than 97% of the chunk's ids come back, the chunk is re-queried (up to `tries` times) and
    the union kept."""
    out = []
    for ch in _chunks(ids, n):
        d = q(tmpl.format(ids=",".join(map(str, ch))))
        if key is not None:
            for _ in range(tries - 1):
                if d[key].nunique() >= 0.97*len(ch): break
                d = pd.concat([d, q(tmpl.format(ids=",".join(map(str, ch))))]).drop_duplicates()
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

def dr3_to_dr4(ids):
    m = _run("""SELECT dr3_source_id, source_id, angular_distance, magnitude_difference, probable_match
                FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id IN ({ids})""", ids, key="dr3_source_id")
    if m.empty: return m
    m["pm_ok"] = m.probable_match.astype(str).str.lower().isin(["true", "1", "t"])
    m = m.sort_values(["dr3_source_id", "pm_ok", "angular_distance"], ascending=[True, False, True])
    return m.drop_duplicates("dr3_source_id")

def dr2_to_dr3(ids):
    m = _run("""SELECT dr2_source_id, dr3_source_id, angular_distance, magnitude_difference
                FROM gaiadr3.dr2_neighbourhood WHERE dr2_source_id IN ({ids})""", ids, key="dr2_source_id")
    if m.empty: return m
    m["score"] = m.angular_distance + 1000 * m.magnitude_difference.abs()
    return m.sort_values(["dr2_source_id", "score"]).drop_duplicates("dr2_source_id")

def tmass_by_dr3(ids):
    return _run(f"""SELECT {TCOLS} FROM gaiadr3.tmass_psc_xsc_best_neighbour AS b
                    JOIN gaiadr1.tmass_original_valid AS t ON t.designation = b.original_ext_source_id
                    WHERE b.source_id IN ({{ids}})""", ids, key="dr3_source_id")

def tmass_designation_to_dr3(desigs):
    desigs = list(dict.fromkeys(desigs)); out = []
    for k in range(0, len(desigs), 600):
        lst = ",".join("'" + d + "'" for d in desigs[k:k + 600])
        out.append(q(f"""SELECT b.source_id AS dr3_source_id, b.original_ext_source_id AS tmass_id
                         FROM gaiadr3.tmass_psc_xsc_best_neighbour AS b WHERE b.original_ext_source_id IN ({lst})"""))
    return pd.concat(out, ignore_index=True)

def gaia_by_dr4(ids):
    return _run(f"SELECT {GCOLS} FROM gaiadr4.gaia_source AS g WHERE g.source_id IN ({{ids}})", ids, key="source_id")

def flags_by_dr4(ids):
    return _run("""SELECT source_id, non_single_star, sea_env_flag, has_epoch_rv
                   FROM gaiadr4.all_source_flags WHERE source_id IN ({ids})""", ids, n=1000, key="source_id")

def rvstats_by_dr4(ids):
    return _run("""SELECT source_id, num_selected_rv, std_dev_rv, std_dev_over_rms_err_rv, range_rv, time_duration_rv,
                   outlier_median_rv FROM gaiadr4.vari_rad_vel_statistics WHERE source_id IN ({ids})""", ids, n=1000)

def neighbours_by_dr4(ids, radius_arcsec=5.0):
    """All DR4 sources within radius of each listed source (excluding itself)."""
    r = radius_arcsec / 3600.0
    return _run(f"""SELECT a.source_id, n.source_id AS nb_source_id, n.phot_g_mean_mag AS nb_g, n.parallax AS nb_plx,
                    DISTANCE(POINT(a.ra, a.dec), POINT(n.ra, n.dec))*3600 AS nb_sep
                    FROM gaiadr4.gaia_source AS a JOIN gaiadr4.gaia_source AS n
                    ON 1 = CONTAINS(POINT(n.ra, n.dec), CIRCLE(a.ra, a.dec, {r}))
                    WHERE a.source_id IN ({{ids}}) AND n.source_id <> a.source_id""", ids, n=400)
