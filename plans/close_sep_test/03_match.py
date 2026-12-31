"""Match ground-based contrast measurements to Gaia DR4 resolved pairs.

Gaia pairs: gaiadr4.resolved_pair_orbit (all 480, 'RPO') and gaiadr4.nss_resolved_pair rows with separation < 0.7"
and parallax > 4 mas ('NRP').
A ground measurement is attached to a Gaia pair when (i) the target position is within 8" of the Gaia position moved
back to J2000 with its proper motion, and (ii) the measured relative position agrees with the Gaia relative position
predicted at the ground epoch (RPO: full orbit; NRP: position + relative proper motion, only within 5 yr of J2017.5):
separation within a factor 1.33 and position angle within 20 deg (modulo 180 deg, since speckle has a quadrant
ambiguity and Gaia's "primary" need not be the brighter star). Other measurements of the same WDS system / Mann name
whose separation is within a factor 2 of Gaia's are attached to a pair that passed (ii) at least once.
Output: data/raw/close_sep_test/matched_measurements.csv, data/raw/close_sep_test/gaia_pairs_matched.csv
Run with python -I."""
import sys, numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
R = "./"
sys.path.insert(0, R + "scripts")
from gaia_fetch import _run

C = pd.read_csv(R + "data/raw/close_sep_test/ground_contrasts_long.csv", dtype={"wds": str})
C = C[C.good].reset_index(drop=True)
C["wds"] = C.wds.fillna("")
C["sys_key"] = np.where(C.wds != "", "W" + C.wds, "N" + C.name.fillna("").astype(str))

# ---------------- Gaia pairs
rpo = pd.read_csv(R + "data/curated/dr4_resolved_pair_orbit_all.csv")
nrp = pd.read_csv(R + "data/raw/close_sep_test/nrp_lt700_plx4.csv")
nrp["kind"] = "NRP"; rpo["kind"] = "RPO"
GP = pd.concat([
    rpo.assign(ra0=rpo.ra, dec0=rpo.dec, pmra0=rpo.pmra, pmdec0=rpo.pmdec, sep_ref=np.nan),
    nrp.assign(ra0=nrp.ra_primary, dec0=nrp.dec_primary, pmra0=nrp.pmra_primary, pmdec0=nrp.pmdec_primary,
               sep_ref=nrp.separation/1000.0)], ignore_index=True)
GP["gp"] = GP.kind + "_" + GP.source_id.astype(str)
GP = GP.drop_duplicates("gp").reset_index(drop=True)
dt0 = 2000.0 - 2017.5
GP["ra2000"] = GP.ra0 + GP.pmra0*dt0/3.6e6/np.cos(np.radians(GP.dec0))
GP["dec2000"] = GP.dec0 + GP.pmdec0*dt0/3.6e6

# NRP offsets: check whether ra_diff includes cos(dec)
x = GP[GP.kind == "NRP"].head(2000)
s1 = np.hypot(x.ra_diff*3.6e6*np.cos(np.radians(x.dec0)), x.dec_diff*3.6e6)
s2 = np.hypot(x.ra_diff*3.6e6, x.dec_diff*3.6e6)
cosfac = np.median(np.abs(s1 - x.separation)) < np.median(np.abs(s2 - x.separation))
print("NRP ra_diff needs cos(dec):", cosfac)

def rel_orbit(r, t):
    """RPO relative position (dE, dN) in arcsec of secondary minus primary at year t (sign convention unverified)."""
    td = (t - 2017.5)*365.25
    M = 2*np.pi*(td - r.t_periastron)/r.period; E = np.array(M, float)
    for _ in range(60): E = E - (E - r.eccentricity*np.sin(E) - M)/(1 - r.eccentricity*np.cos(E))
    X = np.cos(E) - r.eccentricity; Y = np.sqrt(1 - r.eccentricity**2)*np.sin(E)
    w, W, i, a = np.radians(r.arg_periastron), np.radians(r.pos_ascending_node), np.radians(r.inclination), r.semi_major_axis/1000
    A = a*(np.cos(w)*np.cos(W) - np.sin(w)*np.sin(W)*np.cos(i)); B = a*(np.cos(w)*np.sin(W) + np.sin(w)*np.cos(W)*np.cos(i))
    F = a*(-np.sin(w)*np.cos(W) - np.cos(w)*np.sin(W)*np.cos(i)); G = a*(-np.sin(w)*np.sin(W) + np.cos(w)*np.cos(W)*np.cos(i))
    return B*X + G*Y, A*X + F*Y

def rel_pred(r, t):
    if r.kind == "RPO":
        return rel_orbit(r, t)
    if abs(t - 2017.5) > 5: return np.nan, np.nan
    dE = r.ra_diff*3.6e3*(np.cos(np.radians(r.dec0)) if cosfac else 1) + r.pmra_diff*(t - 2017.5)/1000
    dN = r.dec_diff*3.6e3 + r.pmdec_diff*(t - 2017.5)/1000
    return dE, dN

# RPO: mean separation and range over the DR4 window 2014.56-2020.05
tt = np.linspace(2014.56, 2020.05, 200)
GP["sep_gaia_mean"] = GP.sep_ref; GP["sep_gaia_min"] = GP.sep_ref; GP["sep_gaia_max"] = GP.sep_ref
for k in GP.index[GP.kind == "RPO"]:
    dE, dN = rel_orbit(GP.loc[k], tt); s = np.hypot(dE, dN)
    GP.loc[k, ["sep_gaia_mean", "sep_gaia_min", "sep_gaia_max"]] = s.mean(), s.min(), s.max()
    GP.loc[k, "sep_ref"] = np.hypot(*rel_orbit(GP.loc[k], np.array([2017.5])))[0]

# ---------------- positional candidates
cg = SkyCoord(C.ra.values*u.deg, C.dec.values*u.deg)
gg = SkyCoord(GP.ra2000.values*u.deg, GP.dec2000.values*u.deg)
# astropy: self.search_around_sky(other) -> (index into other, index into self, separation, distance)
ig, ic, d2d, _ = cg.search_around_sky(gg, 8*u.arcsec)
cand = pd.DataFrame(dict(ic=ic, ig=ig, dpos=d2d.arcsec))
print("positional candidates:", len(cand), "measurements:", cand.ic.nunique(), "Gaia pairs:", cand.ig.nunique())

rows = []
for _, c in cand.iterrows():
    m = C.loc[c.ic]; r = GP.loc[c.ig]
    dE, dN = rel_pred(r, m.epoch)
    sp = np.hypot(dE, dN); pap = np.degrees(np.arctan2(dE, dN)) % 360
    ok = False; dpa = np.nan; ratio = np.nan
    if np.isfinite(sp) and sp > 0:
        ratio = m.sep/sp
        dpa = abs(((m.pa - pap) % 180 + 90) % 180 - 90) if np.isfinite(m.pa) else 0.0
        ok = (0.75 < ratio < 1.333) and (dpa < 20 or (m.sep < 0.08 and dpa < 40))
    rows.append(dict(ic=c.ic, ig=c.ig, dpos=c.dpos, sep_pred=sp, pa_pred=pap, sep_ratio=ratio, dpa=dpa, astro_ok=ok))
K = pd.DataFrame(rows)
# a measurement may have several candidate pairs: keep the best astrometric match
K["score"] = np.abs(np.log(K.sep_ratio)).fillna(9) + K.dpa.fillna(90)/90
passed = K[K.astro_ok].sort_values("score").drop_duplicates("ic")
# extend to other measurements of the same system (sys_key) with sep within x2 of Gaia sep_ref
pairs_ok = passed.assign(sys_key=C.loc[passed.ic, "sys_key"].values)[["ig", "sys_key"]].drop_duplicates()
ext = K[~K.ic.isin(passed.ic)].copy()
ext["sys_key"] = C.loc[ext.ic, "sys_key"].values
ext = ext.merge(pairs_ok, on=["ig", "sys_key"])
ext["sep_ratio_ref"] = C.loc[ext.ic, "sep"].values/GP.loc[ext.ig, "sep_gaia_mean"].values
ext = ext[(ext.sep_ratio_ref > 0.5) & (ext.sep_ratio_ref < 2)].sort_values("score").drop_duplicates("ic")
ext["astro_ok"] = False
M = pd.concat([passed.assign(how="astrometric"), ext.assign(how="same_system")], ignore_index=True)
M = M.drop(columns=["sys_key"]).join(C, on="ic").merge(GP[["gp", "kind", "source_id", "source_id_secondary", "sep_ref", "sep_gaia_mean"]].reset_index()
                                .rename(columns={"index": "ig"}), on="ig")
# guard: a measurement attached to both an RPO and an NRP entry of the same pair is fine (different ig); keep both
M.to_csv(R + "data/raw/close_sep_test/matched_measurements.csv", index=False)
print("matched measurements:", len(M), "(astrometric", (M.how == "astrometric").sum(), ") Gaia pairs:", M.gp.nunique())
print(M.groupby(["kind", "band"], observed=True).gp.nunique())

# ---------------- Gaia per-component information for matched pairs
G = GP[GP.gp.isin(M.gp)].copy()
ids = pd.concat([G.source_id, G.source_id_secondary]).astype("int64").unique()
cols = """g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.phot_g_mean_mag, g.phot_g_mean_flux_over_error,
 g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp, g.ruwe, g.ipd_frac_multi_peak, g.ipd_gof_harmonic_amplitude,
 g.ipd_frac_odd_win, g.ipd_frac_high_gof, g.blended, g.unreliable_g_photometry, g.g_photometry_origin,
 g.astrometry_origin, g.phot_g_n_obs, g.astrometric_n_good_obs_al, g.astrometric_matched_transits,
 g.winning_source_id_phot, g.phot_proc_flag, g.astrometric_params, g.visibility_periods_used"""
S = _run(f"SELECT {cols} FROM gaiadr4.gaia_source AS g WHERE g.source_id IN ({{ids}})", ids, n=500, key="source_id")
S.to_csv(R + "data/raw/close_sep_test/gaia_source_components.csv", index=False)
G.to_csv(R + "data/raw/close_sep_test/gaia_pairs_matched.csv", index=False)
print("components fetched:", len(S), "of", len(ids))
