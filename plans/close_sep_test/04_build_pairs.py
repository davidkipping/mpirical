"""Per-pair comparison table: Gaia DR4 component G magnitudes vs ground-based resolved contrasts.

For each matched Gaia pair and each band (V-like 543-562 nm, R-like 650-700 nm, I-like 754-900 nm, K):
  dm_obs   : median of the ground measurements (speckle magnitude differences are always >= 0: brighter star first)
  e_dm_obs : per-measurement error (from repeat measurements, see below) / sqrt(n), floor 0.03 mag
  dm_pred  : contrast predicted from Gaia's two G values. Optical: each star's magnitude in the band is
             X = G - (G - X)(M_G), with (G - X) taken from the main-sequence colour table of Pecaut & Mamajek
             (EEM_dwarf_UBVIJHK_colors_Teff.txt, version downloaded 2026-12-28): V-like -> G-V, R-like -> G-Rc,
             I-like -> G-Ic. K: the project's G-to-K model (scripts/gk_model.py, posterior gk_model_posterior.npz).
  k        : d(dm_pred)/d(dG), the slope that converts a band contrast error into a G-contrast error
  dG_resid : (dm_obs - dm_pred)/k, i.e. how much larger the true G contrast is than Gaia's (positive = Gaia's dG too small)
Run with the gk_env python, -I. Output data/raw/close_sep_test/pair_band_comparison.csv
"""
import sys, numpy as np, pandas as pd
R = "./"
M = pd.read_csv(R + "data/raw/close_sep_test/matched_measurements.csv")
GP = pd.read_csv(R + "data/raw/close_sep_test/gaia_pairs_matched.csv")
S = pd.read_csv(R + "data/raw/close_sep_test/gaia_source_components.csv").drop_duplicates("source_id").set_index("source_id")

# ---------------- main-sequence colours vs M_G
lines = open(R + "data/raw/close_sep_test/mamajek/EEM_dwarf_UBVIJHK_colors_Teff.txt", encoding="latin-1").read().splitlines()
i0 = next(i for i, l in enumerate(lines) if l.startswith("#SpT"))
hdr = lines[i0].lstrip("#").split()
rows = []
for l in lines[i0 + 1:]:
    if l.startswith("#"): break
    p = l.split()
    if len(p) < len(hdr) - 1: continue
    rows.append(p[:len(hdr)])
T = pd.DataFrame(rows, columns=hdr[:len(rows[0])])
num = lambda s: pd.to_numeric(s.astype(str).str.rstrip(":"), errors="coerce")
T = pd.DataFrame({c: num(T[c]) for c in ["M_G", "G-V", "V-Rc", "V-Ic"]}).dropna()
T = T[T.M_G.diff().fillna(1) > 0]                      # keep a monotonic M_G sequence
T["G-Rc"] = T["G-V"] + T["V-Rc"]; T["G-Ic"] = T["G-V"] + T["V-Ic"]
XLO_T, XHI_T = T.M_G.min(), T.M_G.max()
col = {"V": "G-V", "R": "G-Rc", "I": "G-Ic"}
def gx(band, MG): return np.interp(MG, T.M_G.values, T[col[band]].values, left=np.nan, right=np.nan)

# ---------------- G-to-K model
sys.path.insert(0, R + "scripts")
from gk_model import Model, XLO, XHI
Z = np.load(R + "data/curated/gk_model_posterior.npz"); chain = Z["chain"]; mK = Model(int(Z["n_int"]))
pmed = np.median(chain, axis=0); sigF = float(Z["sigF"]); TH = Z["rho_theta"]
def gk(MG): return mK.f(pmed, np.atleast_1d(MG))
def dK_err(xb, xf):
    vb = mK.s(pmed, xb)**2 + mK.beta(pmed, xb)**2*sigF**2; vf = mK.s(pmed, xf)**2 + mK.beta(pmed, xf)**2*sigF**2
    rho = np.tanh(TH[0] + TH[1]*(xf - xb)); return np.sqrt(np.maximum(vb + vf - 2*rho*np.sqrt(vb*vf), 0))

def pred(band, Gb, Gf, mu):
    xb, xf = Gb + mu, Gf + mu
    if band == "K":
        if not (XLO <= xb <= XHI and XLO <= xf <= XHI): return np.nan, np.nan, np.nan
        f = lambda gf: (gf - gk(gf + mu)[0]) - (Gb - gk(xb)[0])
        return f(Gf), (f(Gf + 0.01) - f(Gf - 0.01))/0.02, float(dK_err(np.array([xb]), np.array([xf]))[0])
    f = lambda gf: (gf - gx(band, gf + mu)) - (Gb - gx(band, xb))
    d = f(Gf); k = (f(Gf + 0.01) - f(Gf - 0.01))/0.02
    # colour-table error: star-to-star scatter of G-X at fixed M_G, mostly shared by the two stars;
    # adopt 0.02 mag per magnitude of dG for I/R, 0.03 for V (checked against the wide pairs in the analysis)
    return d, k, (0.02 if band in "IR" else 0.03)*abs(Gf - Gb) + 0.01

# ---------------- per-measurement error of ground contrasts. Repeat measurements of the same pair in different years
# (one value per year, to avoid same-night duplicates; computed in plans/close_sep_test/04_build_pairs.py history):
# SOAR I: 68th percentile of |deviation| 0.07 mag, rms 0.13 (heavy tails); SOAR y (V-like) 0.08/0.18;
# DSSI/NESSI/'Alopeke-type 0.15-0.18/0.24-0.27; Keck/other K-band AO 0.045/0.07. No clear trend with separation
# (0.07 mag at every separation bin 0.1-0.5"). Adopted per-year errors below; the analysis also fits an extra scatter.
M["fam"] = np.select([M.cat.str.startswith("SOAR") | M.cat.str.startswith("Vrij"), M.cat.str.startswith("Mann")],
                     ["SOAR", "AO_K"], "DSSI")
ERR = {("SOAR", "I"): 0.08, ("SOAR", "V"): 0.10, ("SOAR", "R"): 0.10, ("DSSI", "I"): 0.18, ("DSSI", "R"): 0.18,
       ("DSSI", "V"): 0.18, ("AO_K", "K"): 0.045}
M["yr"] = M.epoch.round(0)

# ---------------- per pair, per band
GP = GP.set_index("gp")
out = []
for (gp, band, fam), d in M.groupby(["gp", "band", "fam"], observed=True):
    r = GP.loc[gp]
    s1, s2 = int(r.source_id), int(r.source_id_secondary)
    a = S.loc[s1] if s1 in S.index else None; b = S.loc[s2] if s2 in S.index else None
    if r.kind == "RPO":
        G1, G2, o1, o2 = r.phot_g_mag_primary, r.phot_g_mag_secondary, r.phot_g_mag_primary_origin, r.phot_g_mag_secondary_origin
        e1, e2 = r.phot_g_mag_primary_error, r.phot_g_mag_secondary_error
    else:
        if a is None or b is None: continue
        G1, G2, o1, o2 = a.phot_g_mean_mag, b.phot_g_mean_mag, a.g_photometry_origin, b.g_photometry_origin
        e1, e2 = 1.0857/a.phot_g_mean_flux_over_error, 1.0857/b.phot_g_mean_flux_over_error
    if not (np.isfinite(G1) and np.isfinite(G2)): continue
    sw = G2 < G1                                   # bright = brighter in G
    Gb, Gf = (G2, G1) if sw else (G1, G2)
    cb, cf = (b, a) if sw else (a, b)
    plx = r.parallax; mu = 5*np.log10(plx/100)
    dp, k, etr = pred(band, Gb, Gf, mu)
    n = len(d); dm_obs = d.dm.median()
    ny = d.yr.nunique()
    dm_obs = d.groupby("yr").dm.median().median()           # median over years of the per-year medians
    e_obs = ERR.get((fam, band), 0.18)/np.sqrt(ny)
    gaia_g = lambda c, f: (c[f] if c is not None and f in c.index else np.nan)
    rec = dict(gp=gp, kind=r.kind, source_id=s1, source_id_secondary=s2, band=band, fam=fam, n_meas=n, n_years=ny,
               cats=";".join(sorted(d.cat.unique())), wds=d.wds.dropna().astype(str).iloc[0] if d.wds.notna().any() else "",
               name=d.name.dropna().astype(str).iloc[0] if d.name.notna().any() else "",
               lam_nm=d.lam_nm.median(), sep_ground_med=d.sep.median(), epoch_med=d.epoch.median(),
               sep_gaia=r.sep_gaia_mean, sep_ref=r.sep_ref, parallax=plx, G_bright=Gb, G_faint=Gf, dG=Gf - Gb,
               eG_bright=e2 if sw else e1, eG_faint=e1 if sw else e2,
               origin_bright=o2 if sw else o1, origin_faint=o1 if sw else o2, bright_is_primary=not sw,
               MG_bright=Gb + mu, MG_faint=Gf + mu, dm_obs=dm_obs, dm_obs_sd=d.dm.std() if n > 1 else np.nan,
               e_dm_obs=e_obs, dm_pred=dp, k=k, e_pred=etr)
    for nm, c in (("bright", cb), ("faint", cf)):
        for f in ("phot_g_mean_mag", "g_photometry_origin", "phot_g_n_obs", "ipd_frac_multi_peak", "ipd_frac_odd_win",
                  "ipd_gof_harmonic_amplitude", "ruwe", "blended", "unreliable_g_photometry", "astrometry_origin",
                  "astrometric_matched_transits", "bp_rp", "phot_bp_mean_mag", "phot_rp_mean_mag", "astrometric_params"):
            rec[f"{f}_{nm}"] = gaia_g(c, f)
    if r.kind == "NRP":
        nb, nf = (r.num_used_secondary, r.num_used_primary) if sw else (r.num_used_primary, r.num_used_secondary)
        rec.update(num_used_bright=nb, num_used_faint=nf, solution_type=r.solution_type, nrp_flags=r.flags)
    out.append(rec)
P = pd.DataFrame(out)
P["resid"] = P.dm_obs - P.dm_pred
P["dG_resid"] = P.resid/P.k
P["e_dG_resid"] = np.hypot(P.e_dm_obs, P.e_pred)/P.k.abs()
P["nobs_ratio"] = P.phot_g_n_obs_faint/P.phot_g_n_obs_bright
P.to_csv(R + "data/raw/close_sep_test/pair_band_comparison.csv", index=False)
print(len(P), "pair-band rows;", P.gp.nunique(), "pairs")
print(P.groupby(["kind", "band"]).size())
