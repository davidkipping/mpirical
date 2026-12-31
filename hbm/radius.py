"""Joint mass-radius-density model: the binary mass model of hbm/model.py plus radius data (NumPyro).

For every star, with its true absolute magnitude M_K latent:
    ln M = ln10 * f(M_K)                       + eps_M          f: the mass relation of hbm/model.py (unchanged)
    ln R = ln10 * [g(M_K) (+ g_feh [Fe/H])]    + eps_R          g: a second monotone (decreasing) Bernstein polynomial
    (eps_M, eps_R) ~ bivariate normal(0; sigma_M, sigma_R, rho_MR)
    ln rho* = ln M - 3 ln R  (+ const)

Data added to the 70 binaries (built by hbm/build_radius_input.py):
  type B  Mann+15 single stars: Ks, DR4 parallax, Fbol, Teff ([Fe/H]).  R = d sqrt(Fbol / sigma_SB T^4) with
          T_true = Teff_obs + dT (shared zero-point), Fbol_true = s_F * Fbol_obs (optional shared scale).
  type C  interferometric limb-darkened diameters theta: R = theta/2 * d.
  type F  stars with a measured mass as well (GJ 15 A/B, EQ Peg A/B, 40 Eri C, 61 Cyg B): mass likelihood on top.
  attach  radius data of binary-sample stars (GJ 65 A/B interferometry; optionally 12 model-atmosphere radii),
          attached to the binary's own latent M_K, parallax and mass deviate.

How the scatter is handled, at no cost:
  * Every star whose mass enters the likelihood (binary components and type F stars) carries the existing mass
    deviate z ~ N(0, 1), eps_M = sigma_M z. Given z, eps_R ~ N(rho sigma_R z, sigma_R^2 (1 - rho^2)).
  * Stars without mass data have eps_R ~ N(0, sigma_R^2).
  * eps_R is never sampled: every radius measurement is a Gaussian in ln R, so eps_R is integrated out analytically
    (jointly over all the measurements of one star, e.g. a type B and a type C radius of the same star).
  * A binary star without radius data simply has no radius term: its eps_R integrates to 1.
  * The per-star Teff (type B) is also integrated out analytically: with a flat prior on T_true and a Gaussian Teff
    measurement, ln Fbol_obs is Gaussian about ln(sigma_SB R^2 T^4 / d^2) with variance (e_F/F)^2 + 16 (e_T/T)^2
    (first order in e_T/T ~ 2%).
  * Single stars: the true parallax and M_K are latent with flat priors, sampled exactly as
    plx = plx_obs + e_plx u, M_K = Ks_obs + 5 log10(plx/100) + e_Ks v, (u, v) ~ N(0, 1).
    So the parallax enters M_K (hence mass and radius) and d (hence the radius from theta or Fbol) consistently.

With RadiusConfig(enabled=False) (or no radius data) the log density is that of hbm.model.model exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value

from . import model as M
from . import relation as R

LN10 = np.log(10.0)
ROOT = Path(__file__).resolve().parents[1]
THETA_K = 0.10752                  # R[Rsun] = THETA_K * theta[mas] * d[pc]
SED_K = 5.8901e5                   # R[Rsun] = SED_K * d[pc] * sqrt(Fbol[1e-8 cgs]) / T^2  (checked vs type B R_DR4)
LN_RHO_SUN = np.log(1.98847e33 / (4.0 / 3.0 * np.pi * 6.957e10 ** 3))   # ln(mean solar density in g/cm^3)

# Mann et al. (2015) Table 1: R = a + b M_K + c M_K^2 (no [Fe/H] term; 2.89% scatter), valid 4.6 < M_K < 9.8
MANN15_R = (1.9515, -0.3520, 0.01680)
MANN15_R_FEH = (1.9305, -0.3466, 0.01647, 0.04458)   # ... * (1 + f [Fe/H]); 2.70% scatter


def mann15_R(mk, feh=None):
    mk = np.asarray(mk, float)
    if feh is None:
        a, b, c = MANN15_R
        return a + b * mk + c * mk ** 2
    a, b, c, f = MANN15_R_FEH
    return (a + b * mk + c * mk ** 2) * (1 + f * np.asarray(feh))


@dataclass
class RadiusConfig:
    enabled: bool = True
    use_B: bool = True                 # type B (Mann+15 clean stars)
    use_C: bool = True                 # type C (interferometry, M_K >= 4)
    C_clean_only: bool = False         # type C restricted to stars passing every single-star check
    use_F: bool = True                 # type F stars (mass + empirical radius + M_K)
    F_masses: bool = True              # include the type F mass measurements (False: they enter as radius-only stars)
    F_exclude: tuple = ()              # type F labels to drop entirely, e.g. ("40 Eri C",)
    F_mass_alt: tuple = ()             # type F labels that use the alternative mass (40 Eri C: Gaia DR4)
    exclude_stars: tuple = ()          # single-star names (column `star`) to drop entirely (exact leave-one-out refits)
    attach_empirical: bool = True      # GJ 65 A/B interferometric radii attached to the binary
    attach_model: bool = False         # the 12 model-atmosphere radii of binary components (sensitivity only)
    g_degree: int = 5
    g_lo: float = 3.75
    g_hi: float = 11.25
    g_drop: float = 1.0                # expected total drop of log10 R over [g_lo, g_hi] (increment scale)
    g_u_mu: float = 1.5
    g_u_sd: float = 3.0
    g_feh: bool = False                # + g_feh * [Fe/H] in log10 R
    dT: bool = True                    # shared Teff zero-point of type B (K): T_true = Teff_obs + dT
    dT_prior_sd: float = 100.0
    fbol_scale: bool = False           # shared Fbol scale of type B: Fbol_true = exp(ln_sF) * Fbol_obs
    fbol_scale_sd: float = 0.05
    teff_err_scale: bool = False       # free factor on the quoted type B Teff errors
    theta_jitter: bool = False         # extra fractional error sigma_C added in quadrature to every interferometric
                                       # diameter (type C singles and attached theta radii)
    theta_jitter_sd: float = 0.03      # half-normal scale of sigma_C
    sigma_R_prior_scale: float = 0.05  # half-normal scale for sigma_R (fractional)
    rho_prior: str = "flat"            # "flat" on [-1, 1]; "fixed" uses rho_value (simulation checks only)
    rho_value: float = 0.0
    singles_csv: str = "hbm/data/radius_singles.csv"
    attach_csv: str = "hbm/data/radius_binary_attach.csv"

    def tag(self):
        return "_".join(f"{k}={v}" for k, v in asdict(self).items()
                        if not k.endswith("_csv") and not (k == "exclude_stars" and not v))


def gbasis_of(rcfg):
    return R.Bernstein(rcfg.g_degree, rcfg.g_lo, rcfg.g_hi)


# ----------------------------------------------------------------------------------------------------------- data
def select_singles(S: pd.DataFrame, rcfg: RadiusConfig):
    """Rows and measurement flags actually used by a configuration."""
    S = S.copy()
    if rcfg.exclude_stars:
        S = S[~S.star.isin(rcfg.exclude_stars)]
    S["is_F"] = S.is_F.fillna(False).astype(bool)
    F = S.is_F & rcfg.use_F & ~S.F_label.fillna("").isin(rcfg.F_exclude)
    useB = (S.B_clean.astype(bool) & rcfg.use_B) | (F & S.in_B.astype(bool))
    Cok = S.in_C.astype(bool) & (S.C_clean.astype(bool) | (not rcfg.C_clean_only))
    useC = (Cok & rcfg.use_C) | (F & S.in_C.astype(bool))
    keep = useB | useC
    S["useB"], S["useC"], S["useM"] = useB, useC, F & rcfg.F_masses
    S = S[keep].reset_index(drop=True)
    alt = S.F_label.fillna("").isin(rcfg.F_mass_alt) & S.useM
    S.loc[alt, "M_obs"] = S.loc[alt, "M_alt"]
    S.loc[alt, "e_M_obs"] = S.loc[alt, "e_M_alt"]
    return S


def prepare_radius(bin_df: pd.DataFrame, rcfg: RadiusConfig, singles: pd.DataFrame | None = None,
                   attach: pd.DataFrame | None = None, preselected=False):
    """Arrays for the radius part. bin_df: the cleaned binary DataFrame returned by hbm.data.load_csv (row order of
    the binary arrays). Returns (rd dict of numpy arrays, singles DataFrame used, attach DataFrame used)."""
    if singles is None:
        singles = pd.read_csv(ROOT / rcfg.singles_csv, comment="#")
    if attach is None:
        attach = pd.read_csv(ROOT / rcfg.attach_csv, comment="#")
    # preselected: `singles` already carries boolean columns useB, useC, useM (simulations)
    S = singles.reset_index(drop=True).copy() if preselected else select_singles(singles, rcfg)
    f0 = lambda c, v: np.where(np.isfinite(S[c].to_numpy(float)), S[c].to_numpy(float), v)
    hasB, hasC, hasM = (S[k].to_numpy(float) for k in ("useB", "useC", "useM"))
    rd = dict(
        Ks=S.Ks.to_numpy(float), eKs=S.e_Ks.to_numpy(float), plx=S.plx.to_numpy(float),
        eplx=S.e_plx.to_numpy(float), feh=f0("feh", 0.0),
        hasB=hasB, lnF=np.log(f0("Fbol", 1.0)), eF=f0("e_Fbol", 0.01) / f0("Fbol", 1.0),
        T=f0("Teff", 3300.0), eT=f0("e_Teff", 60.0),
        hasC=hasC, lnth=np.log(f0("theta", 1.0)), eth=f0("e_theta", 0.01) / f0("theta", 1.0),
        hasM=hasM, lnMo=np.log(f0("M_obs", 0.3)), eM=f0("e_M_obs", 0.01) / f0("M_obs", 0.3),
    )
    # type F stars with a mass: index list (they get a mass deviate z)
    rd["idxM"] = np.where(hasM > 0)[0].astype(int)
    # attach
    kinds = []
    if preselected:
        kinds = list(attach.R_class.unique())
    elif rcfg.attach_empirical:
        kinds.append("empirical")
    if rcfg.attach_model:
        kinds.append("model")
    A = attach[attach.R_class.isin(kinds)].copy()
    sysidx = {s: i for i, s in enumerate(bin_df.system)}
    A = A[A.system.isin(sysidx)].reset_index(drop=True)
    rd.update(a_sys=np.array([sysidx[s] for s in A.system], int), a_isB=(A.comp == "B").to_numpy(float),
              a_theta=(A.kind == "theta").to_numpy(float),
              a_y=np.log(A.value.to_numpy(float)), a_e=(A.error / A.value).to_numpy(float))
    return rd, S, A


# ---------------------------------------------------------------------------------------------------------- model
def _star_loglik(y, e2, mask, mu, var):
    """log of  int prod_j N(y_j | mu + eps, e_j) N(eps | 0, var) d eps  over the masked measurement slots j.
    y, e2, mask: (N, J); mu, var: (N,). Stars with no measurement contribute 0."""
    w = mask / e2
    W = jnp.sum(w, axis=1)
    Ws = jnp.where(W > 0, W, 1.0)
    ybar = jnp.sum(w * y, axis=1) / Ws
    resid = jnp.sum(mask * (-0.5 * (y - ybar[:, None]) ** 2 / e2 - 0.5 * jnp.log(2 * np.pi * e2)), axis=1) \
        + 0.5 * jnp.log(2 * np.pi / Ws)
    tot = 1.0 / Ws + var
    main = -0.5 * (ybar - mu) ** 2 / tot - 0.5 * jnp.log(2 * np.pi * tot)
    return jnp.where(W > 0, resid + main, 0.0)


def radius_globals(rcfg, gbasis):
    c_ref = numpyro.sample("c_ref_R", dist.Normal(np.log10(0.27), 0.5))
    u = numpyro.sample("u_inc_R", dist.Normal(rcfg.g_u_mu, rcfg.g_u_sd).expand([gbasis.nbasis]).to_event(1))
    delta = numpyro.deterministic("delta_R", rcfg.g_drop / (2.0 * gbasis.nbasis) * jax.nn.softplus(u))
    gfeh = numpyro.sample("g_feh", dist.Normal(0.0, 0.5)) if rcfg.g_feh else 0.0
    sR = numpyro.sample("sigma_R", dist.HalfNormal(rcfg.sigma_R_prior_scale))
    if rcfg.rho_prior == "flat":
        rho = numpyro.sample("rho_MR", dist.Uniform(-1.0, 1.0))
    else:
        rho = rcfg.rho_value
    # sampled in prior-standardised units (better conditioned at the start of warmup)
    dT = numpyro.deterministic("dT", rcfg.dT_prior_sd * numpyro.sample("dT_std", dist.Normal(0.0, 1.0))) \
        if rcfg.dT else 0.0
    lnsF = numpyro.deterministic("ln_sF", rcfg.fbol_scale_sd * numpyro.sample("ln_sF_std", dist.Normal(0.0, 1.0))) \
        if rcfg.fbol_scale else 0.0
    sT = numpyro.sample("s_Terr", dist.LogNormal(0.0, 0.5)) if rcfg.teff_err_scale else 1.0
    sC = numpyro.sample("sigma_C", dist.HalfNormal(rcfg.theta_jitter_sd)) if rcfg.theta_jitter else 0.0
    g = lambda mk: gbasis.f(mk, c_ref, delta)
    return dict(g=g, gfeh=gfeh, sR=sR, rho=rho, dT=dT, lnsF=lnsF, sT=sT, sC=sC)


def joint_model(d, rd, cfg: M.ModelConfig, rcfg: RadiusConfig, basis=None, gbasis=None):
    out = M.model(d, cfg, basis)                 # the binary mass model, unchanged
    if rd is None or not rcfg.enabled:
        return
    assert cfg.scatter_mode == "per_star", "the radius extension needs per-star mass deviates"
    G = radius_globals(rcfg, gbasis)
    sM, sR, rho = out["sigma_M"], G["sR"], G["rho"]
    lnR_rel = lambda mk, feh: LN10 * (G["g"](mk) + G["gfeh"] * feh)

    # ---------------- single stars (types B, C, F) ----------------
    Ns = rd["Ks"].shape[0]
    if Ns > 0:
        with numpyro.plate("rstar", Ns):
            u = numpyro.sample("r_u_plx", dist.Normal(0.0, 1.0))
            v = numpyro.sample("r_v_mk", dist.Normal(0.0, 1.0))
        plx = rd["plx"] + rd["eplx"] * u
        mk = rd["Ks"] + 5.0 * jnp.log10(plx / 100.0) + rd["eKs"] * v
        lnd = jnp.log(1000.0 / plx)                                   # ln d[pc]
        nM = rd["idxM"].shape[0]
        mean_eps = jnp.zeros(Ns)
        var_eps = jnp.full(Ns, 1.0) * sR ** 2
        if nM > 0:
            with numpyro.plate("rstarM", nM):
                z = numpyro.sample("r_z", dist.Normal(0.0, 1.0))
            iM = rd["idxM"]
            mean_eps = mean_eps.at[iM].set(rho * sR * z)
            var_eps = var_eps.at[iM].set(sR ** 2 * (1.0 - rho ** 2))
            lnM_pred = LN10 * (out["f0"](mk[iM]) + out["f_feh"] * rd["feh"][iM]) + sM * z
            numpyro.factor("r_mass_obs", jnp.sum(dist.Normal(lnM_pred, rd["eM"][iM]).log_prob(rd["lnMo"][iM])))
        # radius measurements (two slots: B and C), as estimates of ln R
        Tt = rd["T"] + G["dT"]
        yB = 0.5 * (rd["lnF"] + G["lnsF"]) - 2.0 * jnp.log(Tt) + lnd + np.log(SED_K)
        eB2 = (0.5 * rd["eF"]) ** 2 + (2.0 * G["sT"] * rd["eT"] / Tt) ** 2
        yC = rd["lnth"] + np.log(THETA_K) + lnd
        eC2 = rd["eth"] ** 2 + G["sC"] ** 2
        y = jnp.stack([yB, yC], 1)
        e2 = jnp.stack([eB2, jnp.full(Ns, 1.0) * eC2], 1)
        mask = jnp.stack([rd["hasB"], rd["hasC"]], 1)
        mu = lnR_rel(mk, rd["feh"]) + mean_eps
        ll = _star_loglik(y, e2, mask, mu, var_eps)
        numpyro.deterministic("ll_rstar", ll)
        numpyro.factor("r_radius_obs", jnp.sum(ll))

    # ---------------- radii of binary-sample stars ----------------
    Na = rd["a_sys"].shape[0]
    if Na > 0:
        i = rd["a_sys"]
        isB = rd["a_isB"]
        mkc = jnp.where(isB > 0, out["mkB"][i], out["mkA"][i])
        zc = jnp.where(isB > 0, out["zB"][i], out["zA"][i])
        lnd = jnp.log(1000.0 / out["plx"][i])
        ya = rd["a_y"] + rd["a_theta"] * (np.log(THETA_K) + lnd)
        mu = lnR_rel(mkc, d["feh"][i]) + rho * sR * zc
        sd = jnp.sqrt(rd["a_e"] ** 2 + rd["a_theta"] * G["sC"] ** 2 + sR ** 2 * (1.0 - rho ** 2))
        numpyro.factor("r_attach_obs", jnp.sum(dist.Normal(mu, sd).log_prob(ya)))


R_GLOBAL_SITES = ["c_ref_R", "u_inc_R", "g_feh", "sigma_R", "rho_MR", "dT_std", "ln_sF_std", "s_Terr", "sigma_C"]


def init_values_radius(rd, rcfg, gbasis):
    mkg = np.linspace(4.0, 10.0, 61)
    a = np.polyfit(mkg - R.ZP, np.log10(mann15_R(mkg)), min(rcfg.g_degree, 4))[::-1]
    c_ref, dl = gbasis.from_poly(a)
    k = rcfg.g_drop / (2.0 * gbasis.nbasis)
    x = np.maximum(dl, 1e-2) / k
    v = dict(c_ref_R=c_ref, u_inc_R=np.where(x > 20, x, np.log(np.expm1(x))), sigma_R=0.03)
    if rcfg.rho_prior == "flat":
        v["rho_MR"] = 0.0
    if rcfg.dT:
        v["dT_std"] = 0.0
    if rcfg.g_feh:
        v["g_feh"] = 0.0
    if rcfg.fbol_scale:
        v["ln_sF_std"] = 0.0
    if rcfg.teff_err_scale:
        v["s_Terr"] = 1.0
    if rcfg.theta_jitter:
        v["sigma_C"] = 0.01
    Ns = len(rd["Ks"])
    if Ns:
        v.update(r_u_plx=np.zeros(Ns), r_v_mk=np.zeros(Ns))
    if len(rd["idxM"]):
        v["r_z"] = np.zeros(len(rd["idxM"]))
    return v


def fit_joint(d, rd, cfg: M.ModelConfig, rcfg: RadiusConfig, num_warmup=1000, num_samples=1000, num_chains=2,
              seed=0, progress=False, target_accept=0.95, chain_method="sequential", max_tree_depth=10):
    basis = M._basis(cfg)
    gbasis = gbasis_of(rcfg)
    dj = {k: jnp.asarray(v) for k, v in d.items()}
    rdj = None if rd is None else {k: jnp.asarray(v) for k, v in rd.items()}
    init = {k: jnp.asarray(x) for k, x in M.init_values(d, cfg, basis).items()}
    if rd is not None and rcfg.enabled:
        init.update({k: jnp.asarray(x) for k, x in init_values_radius(rd, rcfg, gbasis).items()})
    present = [s for s in M.GLOBAL_SITES + R_GLOBAL_SITES if s in init]
    kern = NUTS(partial(joint_model, cfg=cfg, rcfg=rcfg, basis=basis, gbasis=gbasis),
                init_strategy=init_to_value(values=init), target_accept_prob=target_accept,
                dense_mass=[tuple(present)], max_tree_depth=max_tree_depth)
    mcmc = MCMC(kern, num_warmup=num_warmup, num_samples=num_samples, num_chains=num_chains,
                chain_method=chain_method, progress_bar=progress)
    mcmc.run(jax.random.PRNGKey(seed), dj, rdj)
    return mcmc, basis, gbasis


# ---------------------------------------------------------------------------------------------- post-processing
MK_FINE = np.round(np.arange(4.0, 11.01, 0.05), 3)


def g_draws(samples, gbasis, mk=MK_FINE):
    return gbasis.f(mk[None, :], samples["c_ref_R"][:, None], samples["delta_R"][:, None, :], xp=np)


def density_prediction(samples, cfg, rcfg, basis, gbasis, mk=MK_FINE, feh=0.0):
    """Predicted ln(rho*/rho_sun) for a new star of known M_K (and [Fe/H]) from the relations and the scatter:
    mean over draws, relation-only spread, and the total predictive spread (relation + intrinsic scatter)."""
    f = M.relation_draws(samples, cfg, basis, mk)
    if cfg.use_feh:
        f = f + samples["f_feh"][:, None] * feh
    g = g_draws(samples, gbasis, mk)
    if rcfg.g_feh:
        g = g + samples["g_feh"][:, None] * feh
    sM = samples["sigma0"][:, None]
    sR = samples["sigma_R"][:, None]
    rho = samples["rho_MR"][:, None] if "rho_MR" in samples else rcfg.rho_value
    mean_draw = LN10 * (f - 3 * g)                              # (S, G)
    var_int = sM ** 2 + 9 * sR ** 2 - 6 * rho * sM * sR          # intrinsic density variance per draw
    out = dict(mk=mk, mean=mean_draw.mean(0), sd_rel=mean_draw.std(0),
               sd_int=np.sqrt(var_int.mean(0) * np.ones(len(mk))),
               sd_tot=np.sqrt(mean_draw.var(0) + var_int.mean(0)),
               lnR_mean=(LN10 * g).mean(0), lnR_sd_rel=(LN10 * g).std(0),
               lnM_mean=(LN10 * f).mean(0), lnM_sd_rel=(LN10 * f).std(0))
    return out, mean_draw, var_int


def summarize_joint(mcmc, cfg, rcfg, basis, gbasis):
    from numpyro.diagnostics import summary as nsum
    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    gs = mcmc.get_samples(group_by_chain=True)
    keys = [k for k in M.GLOBAL_SITES + R_GLOBAL_SITES + ["delta_R", "delta", "dT", "ln_sF"] if k in gs]
    sm = nsum({k: gs[k] for k in keys})
    out = dict(rhat_max=float(max(np.nanmax(v["r_hat"]) for v in sm.values())),
               neff_min=float(min(np.nanmin(v["n_eff"]) for v in sm.values())),
               divergences=int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
               per_site={k: dict(rhat=float(np.nanmax(v["r_hat"])), neff=float(np.nanmin(v["n_eff"])))
                         for k, v in sm.items()})
    # latents (all) convergence, for completeness
    lat = [k for k in gs if k not in keys and gs[k].ndim >= 2 and not k.startswith("ll_")]
    if lat:
        sl = nsum({k: gs[k] for k in lat})
        out["rhat_max_latent"] = float(max(np.nanmax(v["r_hat"]) for v in sl.values()))
        out["neff_min_latent"] = float(min(np.nanmin(v["n_eff"]) for v in sl.values()))

    def st(v):
        v = np.asarray(v)
        return dict(mean=float(v.mean()), sd=float(v.std()), q2_5=float(np.percentile(v, 2.5)),
                    q16=float(np.percentile(v, 16)), q50=float(np.median(v)), q84=float(np.percentile(v, 84)),
                    q97_5=float(np.percentile(v, 97.5)))
    for k in ["sigma0", "sigma_R", "rho_MR", "dT", "ln_sF", "s_Terr", "sigma_C", "g_feh", "f_feh", "tau_gaia", "c_ref_R",
              "c_ref"]:
        if k in s:
            out[k] = st(s[k])
    if "sigma0" in s and "sigma_R" in s:
        rho = s["rho_MR"] if "rho_MR" in s else rcfg.rho_value
        out["sigma_rho_int"] = st(np.sqrt(s["sigma0"] ** 2 + 9 * s["sigma_R"] ** 2
                                          - 6 * rho * s["sigma0"] * s["sigma_R"]))
    mk = MK_FINE
    f = M.relation_draws(s, cfg, basis, mk)
    g = g_draws(s, gbasis, mk)
    out["mk"] = mk.tolist()
    out["f_mean"], out["f_sd"] = f.mean(0).tolist(), f.std(0).tolist()
    out["g_mean"], out["g_sd"] = g.mean(0).tolist(), g.std(0).tolist()
    for p in (2.5, 16, 50, 84, 97.5):
        out[f"g_q{p}"] = np.percentile(g, p, axis=0).tolist()
    dp, _, _ = density_prediction(s, cfg, rcfg, basis, gbasis, mk)
    out["dens"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in dp.items()}
    return out, s


# ------------------------------------------------------------------- pointwise (integrated) log likelihood for LOO
def integrated_loglik_singles(rd, samples, rcfg, gbasis, n_mk=9, n_plx=5, chunk=500):
    """(S, Ns) matrix: log p(radius data of single star i | its Ks and parallax measurements, global draw s), with
    the star's true M_K and parallax integrated out over their measurement-only distribution (exact under the flat
    priors) by Gauss-Hermite quadrature. For stars without a mass (types B and C) the global parameters entering are
    g, g_feh, sigma_R, dT, ln_sF, s_Terr, sigma_C. Stars with a mass (type F) are returned as NaN (not scored)."""
    x1, w1 = np.polynomial.hermite_e.hermegauss(n_mk)
    x2, w2 = np.polynomial.hermite_e.hermegauss(n_plx)
    w1, w2 = w1 / w1.sum(), w2 / w2.sum()
    U, V = np.meshgrid(x2, x1, indexing="ij")
    Wq = np.log(np.outer(w2, w1).ravel())                       # (Q,)
    U, V = U.ravel(), V.ravel()
    plx = rd["plx"][:, None] + rd["eplx"][:, None] * U[None]   # (N, Q)
    mk = rd["Ks"][:, None] + 5 * np.log10(plx / 100.0) + rd["eKs"][:, None] * V[None]
    lnd = np.log(1000.0 / plx)
    S = len(samples["sigma_R"])
    N = len(rd["Ks"])
    out = np.empty((S, N))
    get = lambda k, dflt: np.asarray(samples[k]) if k in samples else np.full(S, dflt)
    dT, lnsF, sT, gfeh = get("dT", 0.0), get("ln_sF", 0.0), get("s_Terr", 1.0), get("g_feh", 0.0)
    sC = get("sigma_C", 0.0)
    sR = np.asarray(samples["sigma_R"])
    for a in range(0, S, chunk):
        b = slice(a, min(S, a + chunk))
        g = gbasis.f(mk[None], samples["c_ref_R"][b, None, None], samples["delta_R"][b, None, None, :], xp=np)
        mu = LN10 * (g + gfeh[b, None, None] * rd["feh"][None, :, None])          # (s, N, Q)
        Tt = rd["T"][None, :] + dT[b, None]
        yB = 0.5 * (rd["lnF"][None] + lnsF[b, None]) - 2 * np.log(Tt)               # (s, N)  (+ lnd, const)
        yB = yB[:, :, None] + lnd[None] + np.log(SED_K)
        eB2 = (0.5 * rd["eF"][None]) ** 2 + (2 * sT[b, None] * rd["eT"][None] / Tt) ** 2
        yC = (rd["lnth"] + np.log(THETA_K))[None, :, None] + lnd[None]
        eC2 = rd["eth"][None] ** 2 + sC[b, None] ** 2
        mB, mC = rd["hasB"][None, :, None], rd["hasC"][None, :, None]
        wB, wC = mB / eB2[..., None], mC / eC2[..., None]
        W = wB + wC
        ybar = (wB * yB + wC * yC) / W
        resid = mB * (-0.5 * (yB - ybar) ** 2 / eB2[..., None] - 0.5 * np.log(2 * np.pi * eB2[..., None])) \
            + mC * (-0.5 * (yC - ybar) ** 2 / eC2[..., None] - 0.5 * np.log(2 * np.pi * eC2[..., None])) \
            + 0.5 * np.log(2 * np.pi / W)
        tot = 1 / W + sR[b, None, None] ** 2
        ll = resid - 0.5 * (ybar - mu) ** 2 / tot - 0.5 * np.log(2 * np.pi * tot)
        out[b] = np.logaddexp.reduce(ll + Wq[None, None], axis=2)
    out[:, rd["hasM"] > 0] = np.nan
    return out
