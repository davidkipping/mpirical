"""Is Gaia DR4's per-component G contrast (dG) biased or noisier at small separations?

Sample: one row per Gaia pair (data/raw/close_sep_test/pair_band_comparison.csv), I-like band (754-900 nm: SOAR I,
DSSI/NESSI/'Alopeke 832/880 nm), bright star on the main sequence range of the colour table and M_G(bright) >= 4.5
(dwarfs; brighter stars are mostly evolved F/A stars for which a main-sequence colour transformation is wrong).
If a pair is both in resolved_pair_orbit (RPO) and nss_resolved_pair (NRP) the RPO row is kept.
For each pair, the row with the smaller error (SOAR or DSSI) is used.

Model, in magnitudes of the ground band (speckle contrasts are always >= 0, so the likelihood is "folded"):
  dm_obs ~ |Normal((1 + a_fam) dm_pred + c_fam + k * b_cell, e_obs^2 + e_pred^2 + s0_fam^2 + k^2 s_cell^2)|
  with an outlier fraction f (same mean, sd 0.6 mag) for misidentified components, triples, bad speckle values.
  c_fam, a_fam, s0_fam : zero-point offset, scale error and extra scatter of each instrument family (SOAR, DSSI) -
                  these absorb errors of the colour transformation and of the speckle calibration (a wide-pair
                  residual trend with dG showed the scale term is needed), and are set mainly by the reference cell
  b_cell, s_cell: bias of Gaia's dG (true dG minus Gaia dG; positive = Gaia's contrast too small) and Gaia's extra
                  scatter, in G magnitudes, for each (table, separation bin) cell. Reference cell: NRP, 0.40-0.70"
                  (b = 0, s = 0 by definition).
Separation = mean separation over the DR4 observing window (RPO: from the orbit; NRP: at J2017.5).
Posterior with emcee. Outputs: data/curated/close_sep_contrast_test.csv (per pair), plans/close_sep_test/fit_summary.json
"""
import json, numpy as np, pandas as pd, emcee
from scipy.stats import norm, spearmanr
R = "./"
P = pd.read_csv(R + "data/raw/close_sep_test/pair_band_comparison.csv")
P["pair_key"] = [tuple(sorted((a, b))) for a, b in zip(P.source_id, P.source_id_secondary)]
P["src_ids"] = P.pair_key.astype(str)

def select(P, band="I", mg_min=4.5):
    X = P[(P.band == band) & P.dm_pred.notna() & (P.k > 0.3) & (P.MG_bright >= mg_min)].copy()
    X["kind_rank"] = (X.kind != "RPO").astype(int)
    X = X.sort_values(["kind_rank", "e_dG_resid"])
    # same physical pair in both tables: keep RPO
    seen, keep = set(), []
    for i, r in X.iterrows():
        ids = {r.source_id, r.source_id_secondary}
        if any(s in seen for s in ids): continue
        seen |= ids; keep.append(i)
    return X.loc[keep].copy()

BINS = [0.10, 0.20, 0.25, 0.30, 0.40, 2.6]
BLAB = ["0.10-0.20", "0.20-0.25", "0.25-0.30", "0.30-0.40", "0.40+"]

def fit(X, pooled=False, nwalk=64, nstep=3000, seed=1):
    X = X.copy()
    X["bin"] = pd.cut(X.sep_gaia, BINS, labels=BLAB, right=False).astype(str)
    X["cell"] = ("ALL" if pooled else X.kind) + "|" + X["bin"]
    ref = ("ALL" if pooled else "NRP") + "|0.40+"
    cells = sorted(c for c in X.cell.unique() if c != ref)
    fams = sorted(X.fam.unique())
    ci = np.array([cells.index(c) if c != ref else -1 for c in X.cell])
    fi = np.array([fams.index(f) for f in X.fam])
    y, mp, k = X.dm_obs.values, X.dm_pred.values, X.k.values
    e2 = X.e_dm_obs.values**2 + X.e_pred.values**2
    nc, nf = len(cells), len(fams)
    def unpack(p):
        c = p[:nf]; ls0 = p[nf:2*nf]; b = p[2*nf:2*nf + nc]; s = p[2*nf + nc:2*nf + 2*nc]; a = p[2*nf + 2*nc:3*nf + 2*nc]; f = p[-1]
        return c, ls0, b, s, a, f
    def lnp(p):
        c, ls0, b, s, a, f = unpack(p)
        if np.any(np.abs(a) > 0.5) or np.any(np.abs(c) > 1) or np.any(ls0 < -6) or np.any(ls0 > 0) or np.any(np.abs(b) > 1.5) or np.any(s < 0) \
           or np.any(s > 1.5) or not (0 <= f < 0.3): return -np.inf
        bb = np.where(ci >= 0, b[np.maximum(ci, 0)], 0.0); ss = np.where(ci >= 0, s[np.maximum(ci, 0)], 0.0)
        mu = (1 + a[fi])*mp + c[fi] + k*bb
        sd = np.sqrt(e2 + np.exp(2*ls0[fi]) + (k*ss)**2)
        core = norm.pdf(y, mu, sd) + norm.pdf(y, -mu, sd)
        out = norm.pdf(y, mu, 0.6) + norm.pdf(y, -mu, 0.6)
        return np.sum(np.log((1 - f)*core + f*out + 1e-300))
    p0 = np.r_[np.zeros(nf) + 0.03, np.zeros(nf) - 2.5, np.zeros(nc), np.zeros(nc) + 0.05, np.zeros(nf), 0.03]
    rng = np.random.default_rng(seed)
    w = p0 + 1e-3*rng.standard_normal((nwalk, len(p0))); w[:, 2*nf + nc:2*nf + 2*nc] = np.abs(w[:, 2*nf + nc:2*nf + 2*nc])
    w[:, -1] = np.abs(w[:, -1])
    sm = emcee.EnsembleSampler(nwalk, len(p0), lnp); sm.run_mcmc(w, nstep, progress=False)
    ch = sm.get_chain(discard=nstep//3, flat=True, thin=5)
    res = dict(n_pairs=len(X), reference_cell=ref, acceptance=float(np.mean(sm.acceptance_fraction)))
    for j, fm in enumerate(fams):
        res[f"offset_{fm}"] = list(np.percentile(ch[:, j], [16, 50, 84]))
        res[f"extra_sd_{fm}"] = list(np.percentile(np.exp(ch[:, nf + j]), [16, 50, 84]))
        res[f"scale_{fm}"] = list(np.percentile(ch[:, 2*nf + 2*nc + j], [16, 50, 84]))
    res["outlier_frac"] = list(np.percentile(ch[:, -1], [16, 50, 84]))
    tab = []
    for j, c in enumerate(cells + [ref]):
        n = int((X.cell == c).sum())
        if c == ref:
            tab.append(dict(cell=c, n=n, bias_med=0.0, bias_lo=0.0, bias_hi=0.0, sd_med=0.0, sd_lo=0.0, sd_hi=0.0, sd_95=0.0)); continue
        b = ch[:, 2*nf + j]; s = ch[:, 2*nf + nc + j]
        tab.append(dict(cell=c, n=n, bias_med=np.median(b), bias_lo=np.percentile(b, 16), bias_hi=np.percentile(b, 84),
                        sd_med=np.median(s), sd_lo=np.percentile(s, 16), sd_hi=np.percentile(s, 84), sd_95=np.percentile(s, 95)))
    # per-pair standardised residual and outlier probability at the posterior median
    pm = np.median(ch, axis=0); c, ls0, b, s, a, f = unpack(pm)
    bb = np.where(ci >= 0, b[np.maximum(ci, 0)], 0.0); ss = np.where(ci >= 0, s[np.maximum(ci, 0)], 0.0)
    mu = (1 + a[fi])*mp + c[fi] + k*bb; sd0 = np.sqrt(e2 + np.exp(2*ls0[fi]))
    X["resid_corr"] = y - ((1 + a[fi])*mp + c[fi])         # residual after the instrument zero point/scale, band mag
    X["dG_resid_corr"] = X.resid_corr/k                     # same, in G magnitudes
    X["z_no_gaia_term"] = X.resid_corr/sd0                  # standardised, without any Gaia term
    core = (1 - f)*(norm.pdf(y, mu, np.sqrt(sd0**2 + (k*ss)**2)) + norm.pdf(y, -mu, np.sqrt(sd0**2 + (k*ss)**2)))
    outl = f*(norm.pdf(y, mu, 0.6) + norm.pdf(y, -mu, 0.6))
    X["p_outlier"] = outl/(core + outl)
    X["e_dG_noGaia"] = sd0/k
    return res, pd.DataFrame(tab), X, ch, cells, fams

if __name__ == "__main__":
    out = {}
    X = select(P)
    print("main sample:", len(X), "pairs;", X.kind.value_counts().to_dict(), X.fam.value_counts().to_dict())
    res, tab, Xf, ch, cells, fams = fit(X)
    print(json.dumps({k: v for k, v in res.items()}, indent=1, default=float)); print(tab.round(3).to_string())
    out["main_by_table"] = dict(res, cells=tab.to_dict("records"))
    # RPO close cells relative to the RPO wide cell (posterior differences)
    jw = cells.index("RPO|0.40+"); rel = []
    for j, c in enumerate(cells):
        if not c.startswith("RPO|") or c == "RPO|0.40+": continue
        d = ch[:, 2*len(fams) + j] - ch[:, 2*len(fams) + jw]
        rel.append(dict(cell=c, bias_rel_RPOwide_med=float(np.median(d)), lo=float(np.percentile(d, 16)), hi=float(np.percentile(d, 84))))
    print(pd.DataFrame(rel).round(3).to_string()); out["main_by_table"]["RPO_close_minus_RPO_wide"] = rel
    # same fit without the 9 new pairs themselves (several are in the test sample); used when correcting those 9,
    # so that their own speckle data are not counted twice
    N9 = set(pd.read_csv(R + "data/curated/new_pairs_dK_predicted.csv").source_id)
    X9 = X[~(X.source_id.isin(N9) | X.source_id_secondary.isin(N9))]
    res9, tab9, _, ch9, cells9, fams9 = fit(X9)
    print("excluding the 9 new pairs:", len(X9)); print(tab9.round(3).to_string())
    out["main_by_table_excl9"] = dict(res9, cells=tab9.to_dict("records"))
    np.savez(R + "data/raw/close_sep_test/fit_chain_bytable_excl9.npz", chain=ch9, cells=np.array(cells9), fams=np.array(fams9))
    resP, tabP, XfP, chP, cellsP, famsP = fit(X, pooled=True)
    print(tabP.round(3).to_string())
    out["main_pooled"] = dict(resP, cells=tabP.to_dict("records"))
    np.savez(R + "data/raw/close_sep_test/fit_chain_pooled.npz", chain=chP, cells=np.array(cellsP), fams=np.array(famsP))
    np.savez(R + "data/raw/close_sep_test/fit_chain_bytable.npz", chain=ch, cells=np.array(cells), fams=np.array(fams))

    # ---- checks: all stars (incl. evolved/bright), V-like and R-like bands
    for lab, Xc in [("all_MG", select(P, mg_min=-9)), ("band_V", select(P, band="V")), ("band_R", select(P, band="R"))]:
        if len(Xc) < 20: continue
        r_, t_, *_ = fit(Xc, pooled=True, nstep=3000)
        print(lab, len(Xc)); print(t_.round(3).to_string())
        out["check_" + lab] = dict(r_, cells=t_.to_dict("records"))

    # ---- dependence on dG and Gaia flags among close pairs (sep < 0.30"), using the residual after zero point
    C = Xf[Xf.sep_gaia < 0.30].copy()
    W = Xf[Xf.sep_gaia >= 0.30].copy()
    dep = {}
    for nm, col in [("dG", "dG"), ("sep", "sep_gaia"), ("ruwe_bright", "ruwe_bright"), ("ruwe_faint", "ruwe_faint"),
                    ("ipd_multi_peak_bright", "ipd_frac_multi_peak_bright"), ("ipd_multi_peak_faint", "ipd_frac_multi_peak_faint"),
                    ("ipd_odd_win_bright", "ipd_frac_odd_win_bright"), ("nobs_ratio_faint_over_bright", "nobs_ratio"),
                    ("G_bright", "G_bright"), ("MG_bright", "MG_bright")]:
        for lab, D in (("close", C), ("wide", W)):
            d = D[[col, "dG_resid_corr"]].dropna()
            if len(d) > 8:
                rs = spearmanr(d[col], d.dG_resid_corr)
                dep[f"{lab}:{nm}"] = dict(n=len(d), spearman=float(rs.statistic), p=float(rs.pvalue))
    rsd = lambda x: 1.4826*np.median(np.abs(x - np.median(x)))
    grp = {}
    for lab, D in (("close", C), ("wide", W)):
        D = D.assign(origin=D.origin_bright.astype(str) + "/" + D.origin_faint.astype(str),
                     dGbin=pd.cut(D.dG, [-0.01, 0.5, 1, 2, 3, 6]).astype(str))
        for g in ("origin", "dGbin"):
            for v, d in D.groupby(g):
                grp[f"{lab}:{g}={v}"] = dict(n=len(d), median=float(d.dG_resid_corr.median()), robust_sd=float(rsd(d.dG_resid_corr)) if len(d) > 2 else None)
    out["dependence_spearman"] = dep; out["groups"] = grp
    print(json.dumps(dep, indent=0)); print(json.dumps(grp, indent=0))

    # per-pair output table
    keep = ["gp", "kind", "source_id", "source_id_secondary", "wds", "name", "band", "fam", "cats", "n_meas", "n_years",
            "lam_nm", "epoch_med", "sep_ground_med", "sep_gaia", "parallax", "G_bright", "G_faint", "dG", "eG_bright",
            "eG_faint", "origin_bright", "origin_faint", "MG_bright", "MG_faint", "dm_obs", "dm_obs_sd", "e_dm_obs",
            "dm_pred", "e_pred", "k", "resid", "resid_corr", "dG_resid_corr", "e_dG_noGaia", "z_no_gaia_term",
            "p_outlier", "ruwe_bright", "ruwe_faint", "ipd_frac_multi_peak_bright", "ipd_frac_multi_peak_faint",
            "ipd_frac_odd_win_bright", "ipd_frac_odd_win_faint", "phot_g_n_obs_bright", "phot_g_n_obs_faint",
            "nobs_ratio", "num_used_bright", "num_used_faint", "blended_bright", "blended_faint", "bin"]
    Xf["bin"] = pd.cut(Xf.sep_gaia, BINS, labels=BLAB, right=False).astype(str)
    Xf = Xf.rename(columns={"phot_g_mean_mag_bright": "gs_G_bright"})
    Xf[[c for c in keep if c in Xf]].sort_values("sep_gaia").to_csv(R + "data/curated/close_sep_contrast_test.csv", index=False)
    # the K-band AO pairs (Mann+19, raw per-filter contrasts, Kcont converted with the + sign) vs the G-to-K model
    K = P[(P.band == "K")].copy()
    K["bin"] = pd.cut(K.sep_gaia, BINS, labels=BLAB, right=False).astype(str)
    K["z"] = K.resid/np.hypot(K.e_dm_obs, K.e_pred)
    out["K_band_AO"] = dict(n=len(K), rows=K[["name", "kind", "sep_gaia", "dG", "dm_obs", "dm_pred", "e_pred", "resid", "z", "origin_bright", "origin_faint"]].round(3).to_dict("records"))
    print(K[["name", "kind", "sep_gaia", "dG", "dm_obs", "dm_pred", "e_pred", "resid", "z"]].sort_values("sep_gaia").round(3).to_string())
    json.dump(out, open(R + "plans/close_sep_test/fit_summary.json", "w"), indent=1, default=float)
