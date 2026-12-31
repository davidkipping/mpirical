"""Validate the G-to-Ks model and apply it to the 9 tier 1-2 new DR4 pairs.
(a) held-out wide pairs: Delta K predicted from the two G values vs 2MASS Delta K
(b) the Mann et al. (2019) pairs that DR4 resolves (LSJ1735+26 excluded: its primary G is flagged Blended and its
    DR4 mass ratio is unphysical), against three versions of the adaptive-optics Delta K:
      published  : Mann+19 Table as published
      kcont_flip : for systems measured only in Kcont, Mann's colour correction applied with the sign of his own
                   appendix fit (Delta Ks = raw Kcont + 0.005 + 0.031 raw) instead of the published (subtracted) sign
      remeasured : kcont_flip, plus the independent re-reductions of Gl 125, HIP 111685, HIP 86707
(c) prediction for the 9 new pairs, with component M_Ks from the combined-light 2MASS Ks.
Run with the gk_env scratch venv. Outputs: data/curated/gk_validation_wide_pairs.csv,
data/curated/gk_validation_mann19.csv, data/curated/new_pairs_dK_predicted.csv, data/curated/gk_validation_summary.json"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import norm
R = "./"
sys.path.insert(0, R + "scripts"); from gk_model import Model, XLO, XHI
Z = np.load(R + "data/curated/gk_model_posterior.npz")
chain = Z["chain"]; m = Model(int(Z["n_int"])); sigF = float(Z["sigF"])
TH = Z["rho_theta"]; THC = Z["rho_theta_cov"]
rho_of = lambda dg, th=TH: np.tanh(th[0] + th[1]*np.asarray(dg))
rng = np.random.default_rng(3)
draws = chain[rng.choice(len(chain), 400, replace=False)]
pmed = np.median(chain, axis=0)

def predict_dK(Gb, Gf, plx, eGb=0.0, eGf=0.0, rho_=None):
    """Delta K = K_faint - K_bright predicted from the two components' G (bright, faint) and the parallax (mas).
    Returns mean, total sd, and the parts: intrinsic (scatter, correlated with rho), G-error, model (posterior)."""
    Gb, Gf, plx = map(np.atleast_1d, (Gb, Gf, plx)); mu = 5*np.log10(plx/100)
    rho_ = rho_of(Gf - Gb) if rho_ is None else rho_
    xb, xf = Gb + mu, Gf + mu
    dk = np.array([(Gf - m.f(p, xf)) - (Gb - m.f(p, xb)) for p in draws])
    mean = dk.mean(0); sd_model = dk.std(0)
    vb = m.s(pmed, xb)**2 + m.beta(pmed, xb)**2*sigF**2; vf = m.s(pmed, xf)**2 + m.beta(pmed, xf)**2*sigF**2
    sd_int = np.sqrt(np.maximum(vb + vf - 2*rho_*np.sqrt(vb*vf), 0))
    # uncertainty of the fitted correlation itself (bootstrap covariance of its two parameters)
    ths = rng.multivariate_normal(TH, THC, 300)
    sd_rho_part = np.std([np.sqrt(np.maximum(vb + vf - 2*np.tanh(t[0] + t[1]*(Gf - Gb))*np.sqrt(vb*vf), 0)) for t in ths], axis=0)
    sd_int = np.sqrt(sd_int**2 + sd_rho_part**2)
    h = 1e-3
    slope = lambda x: (m.f(pmed, x + h) - m.f(pmed, x - h))/(2*h)
    sd_G = np.sqrt(((1 - slope(xf))*eGf)**2 + ((1 - slope(xb))*eGb)**2)
    return mean, np.sqrt(sd_int**2 + sd_G**2 + sd_model**2), sd_int, sd_G, sd_model

out = {}
# ---------------- (a) held-out wide pairs
W = pd.read_csv(R + "data/curated/wide_pairs_gk.csv")
W = W[W.clean & W.holdout & W.MG_1.between(XLO, XHI) & W.MG_2.between(XLO, XHI)].copy()
eG = lambda foe: 2.5/np.log(10)/foe
mu_, sd_, si_, sg_, sm_ = predict_dK(W.phot_g_mean_mag_1.values, W.phot_g_mean_mag_2.values, W.parallax_1.values,
                                     eG(W.phot_g_mean_flux_over_error_1.values), eG(W.phot_g_mean_flux_over_error_2.values))
W["dK_pred"] = mu_; W["dK_pred_err"] = sd_; W["resid"] = W.dK_2mass - W.dK_pred
W["z"] = W.resid/np.hypot(W.dK_pred_err, W.e_dK_2mass)
# naive version: no within-pair correlation
_, sd0, *_ = predict_dK(W.phot_g_mean_mag_1.values, W.phot_g_mean_mag_2.values, W.parallax_1.values, rho_=0.0)
W["dK_pred_err_rho0"] = sd0
W.to_csv(R + "data/curated/gk_validation_wide_pairs.csv", index=False)
rsd = lambda r: 1.4826*np.median(np.abs(r - np.median(r)))
tab = []
for lo, hi in [(0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 4), (4, 6)]:
    k = W.dG.between(lo, hi, inclusive="left")
    if k.sum() < 5: continue
    w = W[k]
    tab.append(dict(dG_lo=lo, dG_hi=hi, n=int(k.sum()), median_resid=float(w.resid.median()),
                    robust_sd_resid=float(rsd(w.resid)), rms_resid=float(np.sqrt(np.mean(w.resid**2))),
                    median_2mass_err=float(w.e_dK_2mass.median()),
                    robust_sd_minus_2mass=float(np.sqrt(max(rsd(w.resid)**2 - np.median(w.e_dK_2mass**2), 0))),
                    median_pred_err=float(w.dK_pred_err.median()), median_pred_err_rho0=float(w.dK_pred_err_rho0.median()),
                    robust_sd_z=float(rsd(w.z)), frac_abs_z_gt3=float((w.z.abs() > 3).mean())))
out["wide_holdout"] = dict(n=len(W), median_resid=float(W.resid.median()), robust_sd=float(rsd(W.resid)),
                           robust_sd_z=float(rsd(W.z)), frac_abs_z_gt3=float((W.z.abs() > 3).mean()), by_dG=tab)
print("held-out wide pairs:", json.dumps(out["wide_holdout"], indent=1))

# ---------------- predicted error grid (for the report)
grid = []
for MGb in (8, 10, 12, 14):
    for dG in (0, 0.5, 1, 2, 3, 4):
        _, sd, si, sg, sm = predict_dK(np.array([MGb]), np.array([MGb + dG]), np.array([100.0]))
        _, sd0, *_ = predict_dK(np.array([MGb]), np.array([MGb + dG]), np.array([100.0]), rho_=0.0)
        grid.append(dict(MG_bright=MGb, dG=dG, rho=float(rho_of(dG)), sd_total=float(sd[0]), sd_intrinsic=float(si[0]),
                         sd_model=float(sm[0]), sd_if_uncorrelated=float(sd0[0])))
pd.DataFrame(grid).to_csv(R + "data/curated/gk_dK_error_grid.csv", index=False)
out["error_grid"] = grid

# ---------------- (b) Mann+19 resolved pairs
X = pd.read_csv(R + "data/curated/mann19_dG_vs_dK_test.csv")
X = X[X.system != "LSJ1735+26"].copy()
mr = pd.read_csv(R + "data/curated/mann19_revised_dr4.csv").drop_duplicates("Name").set_index("Name")
if "[Fe/H]" not in X: X["[Fe/H]"] = X.system.map(mr["[Fe/H]"])
gb_ = np.minimum(X.phot_g_mag_primary, X.phot_g_mag_secondary); gf_ = np.maximum(X.phot_g_mag_primary, X.phot_g_mag_secondary)
swp = X.phot_g_mag_secondary < X.phot_g_mag_primary
egb = np.where(swp, X.phot_g_mag_secondary_error, X.phot_g_mag_primary_error)
egf = np.where(swp, X.phot_g_mag_primary_error, X.phot_g_mag_secondary_error)
mu_, sd_, si_, sg_, sm_ = predict_dK(gb_.values, gf_.values, X.parallax.values, np.nan_to_num(egb), np.nan_to_num(egf))
X["dG_abs"] = gf_ - gb_; X["dK_pred_new"] = mu_; X["dK_pred_err_new"] = sd_
kc = pd.read_csv(R + "plans/dK_remeasure/out/mann_kcont_only_systems.csv")
kcmap = dict(zip(kc.Name, kc.expected_if_plus))
rm = pd.read_csv(R + "data/curated/dK_remeasured_outliers.csv")
# adopted re-measured value: mean of the two colour-correction variants in the re-reduction (Mann's appendix fit
# and the IRTF-template synthetic correction); they differ by 0.01-0.06 mag
rm = rm[rm.Name != "LSJ1735+26"].assign(v=lambda d: 0.5*(d.dKs_mann_corr + d.dKs_irtf)).groupby("Name").v.mean()
X["dK_published"] = X.DeltaK
X["dK_kcont_flip"] = [kcmap.get(n, d) for n, d in zip(X.system, X.DeltaK)]
X["dK_remeasured"] = [rm.get(n, d) for n, d in zip(X.system, X.dK_kcont_flip)]
X["kcont_only"] = X.system.isin(kcmap)
mann = {}
for v in ("published", "kcont_flip", "remeasured"):
    e_obs = np.where(v == "remeasured", np.where(X.system.isin(rm.index), 0.032, X.e_DeltaK), X.e_DeltaK)
    r = X["dK_" + v] - X.dK_pred_new; X["resid_" + v] = r
    sig = np.hypot(X.dK_pred_err_new, e_obs); X["z_" + v] = r/sig
    out4 = X.system.isin(["Gl 125", "HIP 111685", "HIP 86707"])
    def p_at_least(thr):
        """probability, under the model, that at least as many of the 18 pairs miss by <= thr as observed"""
        p_each = norm.cdf(thr/sig); pmf = np.array([1.0])
        for pi in p_each: pmf = np.convolve(pmf, [1 - pi, pi])
        k = int((r <= thr).sum()); return k, float(pmf[k:].sum()) if k > 0 else 1.0, float(p_each.sum())
    nmiss, p017, exp017 = p_at_least(-0.17)
    thr3 = float(np.sort(r.values)[2])          # third most negative residual in this version
    k3, p3, exp3 = p_at_least(thr3)
    zsorted = np.sort((r/sig).values)
    mann[v] = dict(n=len(X), median=float(r.median()), rms=float(np.sqrt(np.mean(r**2))), robust_sd=float(rsd(r)),
                   rms_without_outliers=float(np.sqrt(np.mean(r[~out4]**2))), median_without=float(r[~out4].median()),
                   chi2=float(np.sum((r/sig)**2)), n_misses_le_m017=nmiss, p_at_least_nmiss_m017=p017, expected_misses_m017=exp017,
                   third_worst_resid=thr3, n_le_third=k3, p_at_least_3_le_third=p3, expected_le_third=exp3,
                   three_most_negative_z=zsorted[:3].tolist(),
                   corr_resid_feh=float(np.corrcoef(r[X["[Fe/H]"].notna()], X["[Fe/H]"].dropna())[0, 1]))
# separation dependence (semi-major axis of the relative orbit as the separation scale) and dG dependence
for v in ("published", "kcont_flip", "remeasured"):
    r = X["resid_" + v]
    A = np.vstack([np.ones(len(X)), X.semi_major_axis/1000.0]).T
    coef, res_, *_ = np.linalg.lstsq(A, r, rcond=None)
    s2 = np.sum((r - A @ coef)**2)/(len(X) - 2); cov = s2*np.linalg.inv(A.T @ A)
    mann[v]["slope_vs_sep_mag_per_arcsec"] = float(coef[1]); mann[v]["slope_err"] = float(np.sqrt(cov[1, 1]))
    mann[v]["spearman_resid_vs_sep"] = float(pd.Series(r.values).corr(pd.Series(X.semi_major_axis.values), method="spearman"))
    mann[v]["spearman_resid_vs_dG"] = float(pd.Series(r.values).corr(pd.Series(X.dG_abs.values), method="spearman"))
    mann[v]["spearman_resid_vs_feh"] = float(pd.Series(r.values).corr(pd.Series(X["[Fe/H]"].values), method="spearman")) if "[Fe/H]" in X else None
out["mann19"] = mann
X.to_csv(R + "data/curated/gk_validation_mann19.csv", index=False)
print(X[["system", "dG_abs", "semi_major_axis", "dK_published", "dK_kcont_flip", "dK_remeasured", "dK_pred_new",
         "dK_pred_err_new", "resid_published", "resid_remeasured"]].round(3).sort_values("dG_abs").to_string())
print(json.dumps(mann, indent=1))

# ---------------- (c) the 9 new pairs
N = pd.read_csv(R + "data/raw/new_pairs_2mass/new_pairs_tier12_2mass.csv")
t = pd.read_csv(R + "data/curated/dr4_new_pairs_coverage_tiers.csv")[["source_id", "tier", "P_yr"]]
N = N.merge(t, on="source_id")
gb_ = np.minimum(N.phot_g_mag_primary, N.phot_g_mag_secondary); gf_ = np.maximum(N.phot_g_mag_primary, N.phot_g_mag_secondary)
swp = N.phot_g_mag_secondary < N.phot_g_mag_primary
egb = np.where(swp, N.phot_g_mag_secondary_error, N.phot_g_mag_primary_error)
egf = np.where(swp, N.phot_g_mag_primary_error, N.phot_g_mag_secondary_error)
mu_, sd_, si_, sg_, sm_ = predict_dK(gb_.values, gf_.values, N.parallax.values, np.nan_to_num(egb), np.nan_to_num(egf))
N["G_bright"] = gb_; N["G_faint"] = gf_; N["dG"] = gf_ - gb_
N["bright_is_dr4_primary"] = ~swp
N["dK_pred"] = mu_; N["dK_pred_err"] = sd_; N["dK_err_intrinsic"] = si_; N["dK_err_Gphot"] = sg_; N["dK_err_model"] = sm_
dm = 5*np.log10(N.parallax/100)
N["K_bright"] = N.Ks_sys + 2.5*np.log10(1 + 10**(-0.4*N.dK_pred)); N["K_faint"] = N.K_bright + N.dK_pred
N["MK_bright"] = N.K_bright + dm; N["MK_faint"] = N.K_faint + dm
# uncertainties on component M_K: combine system Ks error and dK error (bright star depends weakly on dK)
fb = 10**(-0.4*N.dK_pred)/(1 + 10**(-0.4*N.dK_pred))
N["e_MK_bright"] = np.hypot(N.e_Ks_sys, fb*N.dK_pred_err); N["e_MK_faint"] = np.hypot(N.e_Ks_sys, (1 - fb)*N.dK_pred_err)
N["MG_bright"] = N.G_bright + dm; N["MG_faint"] = N.G_faint + dm
N["in_model_range"] = N.MG_bright.between(XLO, XHI) & N.MG_faint.between(XLO, XHI)
N["G_origin_note"] = N.phot_g_mag_primary_origin.astype(str) + "/" + N.phot_g_mag_secondary_origin.astype(str)
N.to_csv(R + "data/curated/new_pairs_dK_predicted.csv", index=False)
print(N[["source_id", "tier", "P_yr", "G_bright", "G_faint", "dG", "G_origin_note", "Ks_sys", "dK_pred", "dK_pred_err",
         "MK_bright", "e_MK_bright", "MK_faint", "e_MK_faint", "mass_primary", "mass_secondary"]].round(3).to_string())
json.dump(out, open(R + "data/curated/gk_validation_summary.json", "w"), indent=1, default=float)
