"""Hierarchical Bayesian model for the M dwarf mass - M_K relation from binaries (NumPyro).

For each binary i (components A = brighter in K, B = fainter):
  latent:  true parallax plx_i, true M_K of A, true dK = M_K(B) - M_K(A),
           per-star scatter draws z_A, z_B ~ N(0,1)
  relation: ln M_j = ln10 * f(M_K_j [, feh]) + sigma(M_K_j) * z_j        ("per_star" scatter)
  data:
    Ks_sys   ~ N(combined apparent Ks of A+B at plx_i, e_Ks)
    plx_obs  ~ N(plx_i, e_plx)            (flat prior on plx_i -> sampled as plx_obs + e_plx * u, u~N(0,1))
    dK_obs   ~ N(dK_i * (1 + beta * kcont_i),  e_dK^2 [+ tau_gaia^2 + (gamma * 0.1"/sep)^2 for Gaia pairs]
                                                     [+ tau_ao^2 for AO pairs])
    (ln a3p2, q) ~ Gaussian mixture from orbit fit, evaluated at
          ln a3p2 = ln(M_A + M_B) + 3 ln(plx_i / 1000 mas)   and   q = M_B / M_A
  optional outlier mixture per system on the mass data.

"total" scatter mode reproduces Mann+19: no per-star scatter; instead a fractional error sigma_e
is added in quadrature to the total-mass (ln a3p2) error. q data cannot be used coherently there.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value

from . import relation as R

LN10 = np.log(10.0)


@dataclass
class ModelConfig:
    relation: str = "poly"            # "poly" (Mann quintic), "bern" (monotone polynomial) or "ispline"
    poly_degree: int = 5
    ispline_lo: float = 3.0
    ispline_hi: float = 12.5
    ispline_n_interior: int = 5
    bern_degree: int = 7              # monotone Bernstein polynomial (relation="bern")
    bern_lo: float = 3.75             # ... guaranteed decreasing on [bern_lo, bern_hi]
    bern_hi: float = 11.25
    bern_drop: float = 1.0            # expected total drop in log10 M across [lo, hi] (sets the increment scale)
    bern_u_mu: float = 1.5            # increments delta_j = (drop / 2n) * softplus(u_j),  u_j ~ N(mu, sd)
    bern_u_sd: float = 3.0            # (1.5 was too informative: it biased curves with uneven steps)
    bern_prior: str = "softplus_normal"  # "softplus_normal": delta = (drop/2n) softplus(u), u ~ N(bern_u_mu, bern_u_sd);
                                      # "halfnormal": delta_j ~ HalfNormal(bern_delta_scale), sampled as
                                      #   delta = bern_k * softplus(u) (gave many more divergences in tests)
    bern_delta_scale: float = 0.5     # HalfNormal scale (dex); nearly flat for 0 <= delta <~ 0.3
    bern_k: float = 0.02              # softplus scale: delta is ~linear in u above ~2k
    use_feh: bool = False             # add f * [Fe/H] to log10 M
    scatter_mode: str = "per_star"    # "per_star" or "total" (Mann+19 style)
    scatter_varies: bool = False      # ln sigma linear in M_K
    sigma_prior_scale: float = 0.05   # half-normal scale for sigma (fractional)
    use_q: bool = True                # global switch for mass-ratio data
    use_total: bool = True            # global switch for total-mass data
    tau_gaia: bool = True             # extra free error term for Gaia-predicted dK
    tau_gaia_scale: float = 0.05
    sep_inflation: bool = False       # extra error (gamma * 0.1"/sep) for Gaia-predicted dK
    tau_ao: bool = False              # extra free error term for AO dK
    kcont_nuisance: bool = False      # free fractional dK correction beta on flagged (Kcont) systems
    outliers: bool = False
    outlier_width: float = 0.3        # extra spread (ln mass and q) for the outlier component

    def tag(self):
        return "_".join(f"{k}={v}" for k, v in asdict(self).items())


def _basis(cfg):
    if cfg.relation == "bern":
        return R.Bernstein(cfg.bern_degree, cfg.bern_lo, cfg.bern_hi)
    if cfg.relation == "ispline":
        return R.ISplineBasis(cfg.ispline_lo, cfg.ispline_hi, cfg.ispline_n_interior)
    return None


def model(d, cfg: ModelConfig, basis=None):
    N = d["Ks"].shape[0]
    # ---------------- relation ----------------
    if cfg.relation == "poly":
        b0 = numpyro.sample("b0", dist.Normal(-0.6, 1.0))
        bh = numpyro.sample("b_hi", dist.Normal(0.0, 1.0).expand([cfg.poly_degree]).to_event(1))
        b = jnp.concatenate([b0[None], bh])
        f = lambda mk: R.poly_log10M_b(mk, b)
    elif cfg.relation == "bern":
        # value at M_K = 7.5 plus n positive increments. softplus (not exp) keeps delta linear in u wherever the
        # data hold delta well away from zero, which avoids the curved ridges a log scale creates.
        c_ref = numpyro.sample("c_ref", dist.Normal(-0.6, 0.5))
        if cfg.bern_prior == "halfnormal":
            # prior on delta itself (finite density at delta = 0, so a flat stretch of the curve is not penalised);
            # u is unconstrained, and the Jacobian of delta = k softplus(u) is k sigmoid(u)
            u = numpyro.sample("u_inc", dist.ImproperUniform(dist.constraints.real, (), (basis.nbasis,)))
            delta = numpyro.deterministic("delta", cfg.bern_k * jax.nn.softplus(u))
            numpyro.factor("delta_prior", jnp.sum(dist.HalfNormal(cfg.bern_delta_scale).log_prob(delta)
                                                  + jnp.log(cfg.bern_k) + jax.nn.log_sigmoid(u)))
        else:
            u = numpyro.sample("u_inc", dist.Normal(cfg.bern_u_mu, cfg.bern_u_sd).expand([basis.nbasis]).to_event(1))
            delta = numpyro.deterministic("delta", cfg.bern_drop / (2.0 * basis.nbasis) * jax.nn.softplus(u))
        f = lambda mk: basis.f(mk, c_ref, delta)
    else:
        c0 = numpyro.sample("c0", dist.Normal(0.0, 0.5))
        # weights sampled on a log scale (log-normal prior): a hard zero boundary on w gave
        # many divergent NUTS transitions in tests
        lw = numpyro.sample("log_w", dist.Normal(np.log(0.1), 1.5).expand([basis.nbasis]).to_event(1))
        w = numpyro.deterministic("w", jnp.exp(lw))
        f = lambda mk: R.ispline_log10M(mk, c0, w, basis)
    if cfg.use_feh:
        ffeh = numpyro.sample("f_feh", dist.Normal(0.0, 0.5))
        fz = lambda mk: f(mk) + ffeh * d["feh"]
    else:
        fz = f
    sig0 = numpyro.sample("sigma0", dist.HalfNormal(cfg.sigma_prior_scale))
    if cfg.scatter_varies:
        sig1 = numpyro.sample("sigma_slope", dist.Normal(0.0, 1.0))
        sigf = lambda mk: sig0 * jnp.exp(sig1 * (mk - R.ZP) / 3.0)
    else:
        sigf = lambda mk: sig0

    tau_g = numpyro.sample("tau_gaia", dist.HalfNormal(cfg.tau_gaia_scale)) if cfg.tau_gaia else 0.0
    gam = numpyro.sample("gamma_sep", dist.HalfNormal(0.05)) if cfg.sep_inflation else 0.0
    tau_a = numpyro.sample("tau_ao", dist.HalfNormal(0.03)) if cfg.tau_ao else 0.0
    beta = numpyro.sample("beta_kcont", dist.Normal(0.0, 0.1)) if cfg.kcont_nuisance else 0.0
    if cfg.outliers:
        p_out = numpyro.sample("p_out", dist.Beta(1.0, 19.0))

    # ---------------- per-system latents ----------------
    with numpyro.plate("sys", N):
        u = numpyro.sample("u_plx", dist.Normal(0.0, 1.0))
        mkA = numpyro.sample("MK_A", dist.Uniform(-1.0, 18.0))
        dKt = numpyro.sample("dK_true", dist.Uniform(-6.0, 10.0))
        if cfg.scatter_mode == "per_star":
            zA = numpyro.sample("z_A", dist.Normal(0.0, 1.0))
            zB = numpyro.sample("z_B", dist.Normal(0.0, 1.0))

    plx = d["plx"] + d["eplx"] * u          # flat prior x Gaussian likelihood, exactly
    mkB = mkA + dKt
    dm = 5.0 * jnp.log10(plx / 100.0)
    kA, kB = mkA - dm, mkB - dm
    Ksys = -2.5 * jnp.log10(10 ** (-0.4 * kA) + 10 ** (-0.4 * kB))
    numpyro.sample("Ks_obs", dist.Normal(Ksys, d["eKs"]), obs=d["Ks"])

    var = d["edK"] ** 2 + d["is_gaia"] * (tau_g ** 2 + (gam * 0.1 / d["sep"]) ** 2) \
        + (1 - d["is_gaia"]) * tau_a ** 2
    mean = dKt * (1.0 + beta * d["kcont"])
    lldK = dist.Normal(mean, jnp.sqrt(var)).log_prob(d["dK"])
    numpyro.factor("dK_obs", jnp.sum(d["has_dK"] * lldK))

    # ---------------- masses ----------------
    lmA = LN10 * fz(mkA)
    lmB = LN10 * fz(mkB)
    if cfg.scatter_mode == "per_star":
        lmA = lmA + sigf(mkA) * zA
        lmB = lmB + sigf(mkB) * zB
        extra1 = 0.0
    else:
        extra1 = sig0 ** 2
    lnMtot = jnp.logaddexp(lmA, lmB)
    y1 = lnMtot + 3.0 * jnp.log(plx / 1000.0)
    y2 = jnp.exp(lmB - lmA)

    h1 = d["has_lnA"] * (1.0 if cfg.use_total else 0.0)
    h2 = d["has_q"] * (1.0 if (cfg.use_q and cfg.scatter_mode == "per_star") else 0.0)

    def gmm_ll(add1, add2):
        mu, sd = d["gmm_mu"], d["gmm_sd"]
        s1 = jnp.sqrt(sd[..., 0] ** 2 + add1)
        s2 = jnp.sqrt(sd[..., 1] ** 2 + add2)
        z1 = (y1[:, None] - mu[..., 0]) / s1
        z2 = (y2[:, None] - mu[..., 1]) / s2
        H1, H2 = h1[:, None], h2[:, None]
        r = d["gmm_r"] * H1 * H2
        omr = 1.0 - r ** 2
        q = (H1 * z1 ** 2 - 2 * r * z1 * z2 + H2 * z2 ** 2) / omr
        llk = d["gmm_logw"] - 0.5 * q - H1 * jnp.log(s1) - H2 * jnp.log(s2) - 0.5 * jnp.log(omr) \
            - 0.5 * (H1 + H2) * np.log(2 * np.pi)
        return jax.nn.logsumexp(llk, axis=1)

    ll = gmm_ll(extra1, 0.0)
    if cfg.outliers:
        ow = cfg.outlier_width ** 2
        llb = gmm_ll(extra1 + ow, ow)
        ll = jnp.logaddexp(jnp.log1p(-p_out) + ll, jnp.log(p_out) + llb)
    numpyro.factor("mass_obs", jnp.sum(ll))
    # internals for extensions (hbm/radius.py attaches radius data to the binary stars); returning a value does not
    # change the model or its log density
    return dict(f=fz, f0=f, f_feh=ffeh if cfg.use_feh else 0.0, sigma_M=sig0, plx=plx, mkA=mkA, mkB=mkB,
                zA=zA if cfg.scatter_mode == "per_star" else None,
                zB=zB if cfg.scatter_mode == "per_star" else None)


def init_values(d, cfg, basis=None):
    """Start the chains at sensible values: magnitudes from the data, relation near Mann+19."""
    dK0 = np.where(d["has_dK"] > 0, d["dK"], 0.5)
    msys = d["Ks"] + 5 * np.log10(d["plx"] / 100.0)
    mkA = msys + 2.5 * np.log10(1 + 10 ** (-0.4 * dK0))
    N = len(mkA)
    v = dict(u_plx=np.zeros(N), MK_A=mkA, dK_true=dK0, sigma0=0.02)
    if cfg.scatter_mode == "per_star":
        v.update(z_A=np.zeros(N), z_B=np.zeros(N))
    if cfg.relation == "poly":
        b = R.a_to_b(np.r_[R.MANN19_A, np.zeros(max(0, cfg.poly_degree - 5))][: cfg.poly_degree + 1])
        v.update(b0=b[0], b_hi=b[1:])
    elif cfg.relation == "bern":
        c_ref, dl = basis.from_poly(R.MANN19_A)
        k = cfg.bern_k if cfg.bern_prior == "halfnormal" else cfg.bern_drop / (2.0 * basis.nbasis)
        x = np.maximum(dl, 1e-2) / k
        v.update(c_ref=c_ref, u_inc=np.where(x > 20, x, np.log(np.expm1(x))))      # inverse softplus
    else:
        # least-squares positive fit of the I-spline to the Mann curve
        from scipy.optimize import nnls
        g = np.linspace(cfg.ispline_lo, cfg.ispline_hi, 200)
        y = R.mann19_log10M(np.clip(g, 4, 11))
        I = basis(g, xp=np)
        c0 = y[0]
        w, _ = nnls(-I, y - c0)
        v.update(c0=c0, log_w=np.log(np.maximum(w, 1e-2)))
    if cfg.tau_gaia:
        v["tau_gaia"] = 0.01
    if cfg.sep_inflation:
        v["gamma_sep"] = 0.005
    if cfg.tau_ao:
        v["tau_ao"] = 0.005
    if cfg.kcont_nuisance:
        v["beta_kcont"] = 0.0
    if cfg.outliers:
        v["p_out"] = 0.03
    if cfg.scatter_varies:
        v["sigma_slope"] = 0.0
    return {k: jnp.asarray(x) for k, x in v.items()}


GLOBAL_SITES = ["b0", "b_hi", "c_ref", "u_inc", "c0", "log_w", "f_feh", "sigma0", "sigma_slope", "tau_gaia",
                "gamma_sep", "tau_ao", "beta_kcont", "p_out"]


def fit(d, cfg: ModelConfig, num_warmup=1000, num_samples=1000, num_chains=2, seed=0,
        progress=False, target_accept=None):
    """target_accept defaults to 0.9 (0.95 for relation="bern", which cuts its few divergences)."""
    if target_accept is None:
        target_accept = 0.95 if cfg.relation == "bern" else 0.9
    basis = _basis(cfg)
    dj = {k: jnp.asarray(v) for k, v in d.items()}
    init = init_values(d, cfg, basis)
    present = [s for s in GLOBAL_SITES if s in init]
    kern = NUTS(partial(model, cfg=cfg, basis=basis), init_strategy=init_to_value(values=init),
                target_accept_prob=target_accept, dense_mass=[tuple(present)], max_tree_depth=10)
    mcmc = MCMC(kern, num_warmup=num_warmup, num_samples=num_samples, num_chains=num_chains,
                chain_method="sequential", progress_bar=progress)
    mcmc.run(jax.random.PRNGKey(seed), dj)
    return mcmc, basis


# ---------------- post-processing ----------------
MK_GRID = np.arange(4.5, 11.01, 0.5)


def relation_draws(samples, cfg, basis=None, mk=MK_GRID):
    """log10 M on a grid of M_K for every posterior draw -> (S, len(mk))."""
    if cfg.relation == "poly":
        b = np.column_stack([samples["b0"][:, None], samples["b_hi"]])
        return _poly_grid(b, mk)
    if cfg.relation == "bern":
        basis = basis or _basis(cfg)
        return basis.f(mk[None, :], samples["c_ref"][:, None], samples["delta"][:, None, :], xp=np)
    I = basis(mk, xp=np)                                   # (G, nb)
    return samples["c0"][:, None] - samples["w"] @ I.T


def coefficient_draws(samples, cfg, basis=None):
    """Polynomial coefficients for every draw: (a, b) with log10 M = sum a_i (M_K-7.5)^i = sum b_i x^i,
    x = (M_K - 7.5)/3. For relation="bern" this is the exact conversion of the Bernstein form."""
    if cfg.relation == "poly":
        b = np.column_stack([samples["b0"][:, None], samples["b_hi"]])
    elif cfg.relation == "bern":
        b = (basis or _basis(cfg)).to_b(samples["c_ref"], samples["delta"])
    else:
        raise ValueError("no polynomial coefficients for relation=" + cfg.relation)
    return R.b_to_a(b), b


def _poly_grid(b, mk):
    x = (mk - R.ZP) / R.POLY_SCALE
    V = x[None, :] ** np.arange(b.shape[1])[:, None]       # (deg+1, G)
    return b @ V


def summarize(mcmc, cfg, basis=None, truth_log10M=None, mk=MK_GRID):
    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    out = {}
    # convergence
    from numpyro.diagnostics import summary as nsum
    gs = mcmc.get_samples(group_by_chain=True)
    keys = [k for k in GLOBAL_SITES if k in gs]
    sm = nsum({k: gs[k] for k in keys})
    out["rhat_max"] = float(max(np.max(v["r_hat"]) for v in sm.values()))
    out["neff_min"] = float(min(np.min(v["n_eff"]) for v in sm.values()))
    out["divergences"] = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    # relation on grid
    rel = relation_draws(s, cfg, basis, mk)
    out["mk_grid"] = mk.tolist()
    out["rel_mean"] = rel.mean(0).tolist()
    out["rel_sd"] = rel.std(0).tolist()
    for p in (2.5, 16, 50, 84, 97.5):
        out[f"rel_q{p}"] = np.percentile(rel, p, axis=0).tolist()
    if cfg.relation in ("poly", "bern"):
        a, b = coefficient_draws(s, cfg, basis)
        out["a_mean"] = a.mean(0).tolist()
        out["a_sd"] = a.std(0).tolist()
        for p in (2.5, 16, 84, 97.5):
            out[f"a_q{p}"] = np.percentile(a, p, axis=0).tolist()
        out["a_cov"] = np.cov(a.T).tolist()
        out["b_mean"] = b.mean(0).tolist()          # same polynomial in x = (M_K - 7.5)/3
        out["b_sd"] = b.std(0).tolist()
        out["b_cov"] = np.cov(b.T).tolist()
    if cfg.relation == "bern":
        out["delta_mean"] = s["delta"].mean(0).tolist()
        out["delta_sd"] = s["delta"].std(0).tolist()
    for k in ["sigma0", "sigma_slope", "tau_gaia", "gamma_sep", "tau_ao", "beta_kcont", "p_out", "f_feh"]:
        if k in s:
            v = s[k]
            out[k] = dict(mean=float(v.mean()), sd=float(v.std()),
                          q2_5=float(np.percentile(v, 2.5)), q16=float(np.percentile(v, 16)),
                          q50=float(np.median(v)), q84=float(np.percentile(v, 84)),
                          q97_5=float(np.percentile(v, 97.5)))
    return out
