"""Apply the close-separation test to the 9 tier 1-2 new DR4 pairs.

For each pair:
  1. separation over the DR4 observing window (2014.56-2020.05) from its resolved_pair_orbit elements: mean, min, max,
     and the fraction of the window spent closer than 0.10" and 0.15".
  2. Gaia dG bias b and extra scatter s for its separation bin, from the resolved_pair_orbit (RPO) cells of the fit in
     05_fit_bias.py (posterior draws). The reference ("no bias") is taken anywhere between the NRP pairs wider than
     0.40" (the fit's reference) and the RPO pairs wider than 0.40" (0.04 mag apart), uniformly.
  3. dK recomputed with the G-to-K model for each draw of dG' = dG + b + s*N(0,1); the two G values are moved
     apart (or together) keeping their summed flux fixed. dK error = original model error (+) spread of the draws.
  4. If the pair itself has ground-based speckle contrasts (I-like or R-like band), the draws are re-weighted by how
     well each reproduces them, i.e. the pair's own measurement refines its correction.
Verdict: "use (own speckle contrast agrees)" / "use" / "use only with inflated error" / "do not use".
Run with the gk_env python. Output: data/curated/new_pairs_dK_predicted_closesep.csv, plans/close_sep_test/apply_summary.json
"""
import sys, json, numpy as np, pandas as pd
R = "./"
sys.path.insert(0, R + "scripts"); sys.path.insert(0, R + "plans/close_sep_test")
from gk_model import Model, XLO, XHI

Z = np.load(R + "data/curated/gk_model_posterior.npz")
chain = Z["chain"]; m = Model(int(Z["n_int"])); sigF = float(Z["sigF"]); TH = Z["rho_theta"]; THC = Z["rho_theta_cov"]
rng = np.random.default_rng(7)
draws = chain[rng.choice(len(chain), 300, replace=False)]; pmed = np.median(chain, axis=0)
rho_of = lambda dg, th=TH: np.tanh(th[0] + th[1]*np.asarray(dg))

def predict_dK(Gb, Gf, plx, eGb=0.0, eGf=0.0):
    """Same as scripts/17_validate_apply.py: mean dK and total error (intrinsic, G errors, model)."""
    Gb, Gf, plx = map(np.atleast_1d, (Gb, Gf, plx)); mu = 5*np.log10(plx/100); xb, xf = Gb + mu, Gf + mu
    dk = np.array([(Gf - m.f(p, xf)) - (Gb - m.f(p, xb)) for p in draws]); mean = dk.mean(0); sd_model = dk.std(0)
    vb = m.s(pmed, xb)**2 + m.beta(pmed, xb)**2*sigF**2; vf = m.s(pmed, xf)**2 + m.beta(pmed, xf)**2*sigF**2
    rho_ = rho_of(Gf - Gb); sd_int = np.sqrt(np.maximum(vb + vf - 2*rho_*np.sqrt(vb*vf), 0))
    ths = rng.multivariate_normal(TH, THC, 300)
    sd_rho = np.std([np.sqrt(np.maximum(vb + vf - 2*np.tanh(t[0] + t[1]*(Gf - Gb))*np.sqrt(vb*vf), 0)) for t in ths], axis=0)
    sd_int = np.sqrt(sd_int**2 + sd_rho**2)
    h = 1e-3; slope = lambda x: (m.f(pmed, x + h) - m.f(pmed, x - h))/(2*h)
    sd_G = np.sqrt(((1 - slope(xf))*eGf)**2 + ((1 - slope(xb))*eGb)**2)
    return mean, np.sqrt(sd_int**2 + sd_G**2 + sd_model**2)

def dK_mean_fast(Gb, Gf, plx):
    mu = 5*np.log10(plx/100)
    return (Gf - m.f(pmed, Gf + mu)) - (Gb - m.f(pmed, Gb + mu))

def split(Gb, Gf, dGnew):
    F = 10**(-0.4*Gb) + 10**(-0.4*Gf); r = 10**(-0.4*dGnew)
    Gb2 = -2.5*np.log10(F/(1 + r)); return Gb2, Gb2 + dGnew

# ---- orbit separations over the DR4 window
rpo = pd.read_csv(R + "data/curated/dr4_resolved_pair_orbit_all.csv").drop_duplicates("source_id").set_index("source_id")
def rel_orbit(r, t):
    td = (t - 2017.5)*365.25
    M = 2*np.pi*(td - r.t_periastron)/r.period; E = np.array(M, float)
    for _ in range(60): E = E - (E - r.eccentricity*np.sin(E) - M)/(1 - r.eccentricity*np.cos(E))
    X = np.cos(E) - r.eccentricity; Y = np.sqrt(1 - r.eccentricity**2)*np.sin(E)
    w, W, i, a = np.radians(r.arg_periastron), np.radians(r.pos_ascending_node), np.radians(r.inclination), r.semi_major_axis/1000
    A = a*(np.cos(w)*np.cos(W) - np.sin(w)*np.sin(W)*np.cos(i)); B = a*(np.cos(w)*np.sin(W) + np.sin(w)*np.cos(W)*np.cos(i))
    F = a*(-np.sin(w)*np.cos(W) - np.cos(w)*np.sin(W)*np.cos(i)); G = a*(-np.sin(w)*np.sin(W) + np.cos(w)*np.cos(W)*np.cos(i))
    return B*X + G*Y, A*X + F*Y
tt = np.linspace(2014.56, 2020.05, 1000)

# ---- close-separation fit posterior (by table)
# two versions of the fit: with all test pairs, and without the 9 new pairs. A new pair that is itself in the test
# sample (it has its own I-band speckle contrast) uses the second, so its own data are not counted twice (they are
# folded in below instead); the others use the first.
CH = {}
for lab, fn in (("all", "fit_chain_bytable.npz"), ("excl9", "fit_chain_bytable_excl9.npz")):
    C = np.load(R + "data/raw/close_sep_test/" + fn, allow_pickle=True)
    CH[lab] = (C["chain"], list(C["cells"]), list(C["fams"]))
ch, cells, fams = CH["all"]; nf = len(fams)
bidx = lambda c: 2*nf + cells.index(c); sidx = lambda c: 2*nf + len(cells) + cells.index(c)
BINS = [0.10, 0.20, 0.25, 0.30, 0.40, 2.6]; BLAB = ["0.10-0.20", "0.20-0.25", "0.25-0.30", "0.30-0.40", "0.40+"]
def cell_draws(sep, version="all"):
    global ch, cells, fams, nf
    ch, cells, fams = CH[version]; nf = len(fams)
    lab = BLAB[int(np.searchsorted(BINS, sep, side="right")) - 1] if sep >= 0.10 else "0.10-0.20"
    c = "RPO|" + lab
    # reference for "unbiased": the fit measures b against the 153 nss_resolved_pair pairs wider than 0.40"; the 29
    # resolved_pair_orbit pairs wider than 0.40" sit 0.04 +- 0.03 mag higher. Not knowing which is right, each draw
    # takes a random point between the two references.
    u = np.random.default_rng(11).uniform(0, 1, len(ch))
    b = ch[:, bidx(c)] - u*ch[:, bidx("RPO|0.40+")]
    s = ch[:, sidx(c)]
    return c, b, s

N = pd.read_csv(R + "data/curated/new_pairs_dK_predicted.csv")
T = pd.read_csv(R + "data/curated/close_sep_contrast_test.csv")
PB = pd.read_csv(R + "data/raw/close_sep_test/pair_band_comparison.csv")
fs = json.load(open(R + "plans/close_sep_test/fit_summary.json"))["main_by_table"]
zp = {f: (fs[f"offset_{f}"][1], fs[f"scale_{f}"][1], fs[f"extra_sd_{f}"][1]) for f in fams}

fsR = json.load(open(R + "plans/close_sep_test/fit_summary.json"))["check_band_R"]
zpR = (fsR["offset_DSSI"][1], fsR["scale_DSSI"][1], fsR["extra_sd_DSSI"][1])
from scipy.stats import norm

rows = []
for _, n in N.iterrows():
    r = rpo.loc[n.source_id]
    dE, dN = rel_orbit(r, tt); sp = np.hypot(dE, dN)
    sep_mean, sep_min, sep_max = sp.mean(), sp.min(), sp.max()
    f10, f15 = (sp < 0.10).mean(), (sp < 0.15).mean()
    in_test = bool(((T.source_id == n.source_id) | (T.source_id_secondary == n.source_id)).any())
    cell, b, s = cell_draws(sep_mean, "excl9" if in_test else "all")
    k = rng.choice(len(b), 40000)
    delta = b[k] + s[k]*rng.standard_normal(len(k))          # prior draws of (true dG - Gaia dG) from the test pairs
    # Gaia's choice of which star is brighter is kept (speckle cannot tell which star is brighter, so a mirrored
    # solution with the stars swapped would otherwise fit equally well): drop draws that make dG negative
    delta = delta[n.dG + delta >= 0]
    # the pair's own ground contrasts (I-like band with the fitted SOAR/DSSI zero point and scale; R-like 692-700 nm
    # with the zero point from the R-band check fit; V-like not used: only one, faint, y-band value exists)
    chk = []; logw = np.zeros(len(delta))
    for _, g in PB[(PB.source_id == n.source_id) & (PB.kind == "RPO")].iterrows():
        if g.band == "I" and g.fam in zp: c0, a0, s0 = zp[g.fam]
        elif g.band == "R" and g.fam == "DSSI": c0, a0, s0 = zpR
        else: c0, a0, s0 = 0.0, 0.0, 0.0
        pred = (1 + a0)*g.dm_pred + c0; sd = np.sqrt(g.e_dm_obs**2 + g.e_pred**2 + s0**2)
        used = g.band in ("I", "R")
        chk.append(dict(band=g.band, fam=g.fam, n_years=int(g.n_years), dm_obs=round(g.dm_obs, 2), dm_pred=round(pred, 2),
                        sd=round(sd, 3), z=round((g.dm_obs - pred)/sd, 2), used=used))
        if used:
            mu = pred + (1 + a0)*g.k*delta
            logw += np.log(norm.pdf(g.dm_obs, mu, sd) + norm.pdf(g.dm_obs, -mu, sd) + 1e-300)
    w = np.exp(logw - logw.max()); w /= w.sum()
    n_eff = 1/np.sum(w**2)
    dGd = n.dG + delta
    Gb2, Gf2 = split(n.G_bright, n.G_faint, dGd)
    dKd = dK_mean_fast(Gb2, Gf2, n.parallax)
    dK0 = float(np.ravel(dK_mean_fast(n.G_bright, n.G_faint, n.parallax))[0])
    wmean = lambda x: float(np.sum(w*x)); wsd = lambda x: float(np.sqrt(np.sum(w*(x - np.sum(w*x))**2)))
    shift = wmean(dKd) - dK0
    dK_new = n.dK_pred + shift
    dK_err_new = float(np.hypot(n.dK_pred_err, wsd(dKd)))
    prior_sd_dK = float(np.std(dKd))
    best = max([c for c in chk if c["band"] == "I"], key=lambda c: c["n_years"], default=None)
    own = [c for c in chk if c["used"]]
    # verdict
    reasons = []
    if f10 > 0.10: reasons.append(f"closer than 0.10\" for {f10:.0%} of the DR4 window (min {sep_min:.3f}\")")
    if sep_mean < 0.20 and not own: reasons.append("mean separation < 0.20\" and no own speckle contrast: only the 9 test pairs at 0.10-0.20\" constrain it")
    bad_ground = any(abs(c["z"]) > 3 for c in own)
    if bad_ground: reasons.append("own speckle contrast disagrees (|z| > 3)")
    if "Blended" in str(n.G_origin_note): reasons.append("a G value flagged Blended")
    if bad_ground or "Blended" in str(n.G_origin_note): verdict = "do not use"
    elif own: verdict = "use (own speckle contrast agrees)"
    elif sep_mean >= 0.20 and f10 <= 0.10: verdict = "use"
    else: verdict = "use only with inflated error"
    rows.append(dict(source_id=n.source_id, tier=n.tier, P_yr=n.P_yr, semi_major_axis_arcsec=r.semi_major_axis/1000,
                     sep_dr4_mean=sep_mean, sep_dr4_min=sep_min, sep_dr4_max=sep_max, frac_window_lt_0p10=f10,
                     frac_window_lt_0p15=f15, G_bright=n.G_bright, G_faint=n.G_faint, dG=n.dG, G_origin=n.G_origin_note,
                     test_cell=cell, test_fit_version="excl9" if in_test else "all", dG_bias_med=np.median(b), dG_bias_lo=np.percentile(b, 16), dG_bias_hi=np.percentile(b, 84),
                     dG_extra_sd_med=np.median(s), dG_extra_sd_84=np.percentile(s, 84),
                     dG_correction=wmean(delta), dG_correction_sd=wsd(delta), n_eff_draws=n_eff,
                     dK_pred_orig=n.dK_pred, dK_pred_err_orig=n.dK_pred_err, dK_shift=shift,
                     dK_err_from_test_only=float(np.hypot(n.dK_pred_err, prior_sd_dK)),
                     dK_pred_closesep=dK_new, dK_pred_err_closesep=dK_err_new,
                     own_ground_checks=json.dumps(chk), own_I_dm_obs=best["dm_obs"] if best else np.nan,
                     own_I_dm_pred=best["dm_pred"] if best else np.nan, own_I_z=best["z"] if best else np.nan,
                     verdict=verdict, verdict_reasons="; ".join(reasons), Ks_sys=n.Ks_sys, e_Ks_sys=n.e_Ks_sys,
                     parallax=n.parallax, mass_primary=n.mass_primary, mass_secondary=n.mass_secondary,
                     bright_is_dr4_primary=n.bright_is_dr4_primary))
O = pd.DataFrame(rows)
dm = 5*np.log10(O.parallax/100)
O["K_bright"] = O.Ks_sys + 2.5*np.log10(1 + 10**(-0.4*O.dK_pred_closesep)); O["K_faint"] = O.K_bright + O.dK_pred_closesep
O["MK_bright"] = O.K_bright + dm; O["MK_faint"] = O.K_faint + dm
fb = 10**(-0.4*O.dK_pred_closesep)/(1 + 10**(-0.4*O.dK_pred_closesep))
O["e_MK_bright"] = np.hypot(O.e_Ks_sys, fb*O.dK_pred_err_closesep); O["e_MK_faint"] = np.hypot(O.e_Ks_sys, (1 - fb)*O.dK_pred_err_closesep)
O.to_csv(R + "data/curated/new_pairs_dK_predicted_closesep.csv", index=False)
pd.set_option("display.width", 250)
print(O[["source_id", "sep_dr4_mean", "sep_dr4_min", "sep_dr4_max", "frac_window_lt_0p10", "dG", "test_cell", "dG_bias_med",
         "dG_extra_sd_med", "dG_correction", "dG_correction_sd", "dK_pred_orig", "dK_pred_err_orig", "dK_pred_closesep", "dK_pred_err_closesep",
         "own_I_dm_obs", "own_I_dm_pred", "own_I_z", "verdict"]].round(3).to_string())
for _, o in O.iterrows(): print(o.source_id, o.verdict, "|", o.verdict_reasons, "|", o.own_ground_checks)
json.dump(O.to_dict("records"), open(R + "plans/close_sep_test/apply_summary.json", "w"), indent=1, default=str)
