"""Hierarchical model of hbm/model.py with a monotone relation plugged in (prototype; hbm/model.py is untouched).

Everything except the relation block is the same as hbm.model.model (per-star scatter, latent parallaxes,
magnitudes and dK, Gaussian-mixture orbit likelihood, optional tau_gaia, beta_kcont, outliers, [Fe/H]).

Relation parameters:
    c_ref    ~ Normal(-0.6, 0.5)                     value of log10 M at M_K = 7.5
    log_d_j  ~ Normal(ln(D/n), s)  (j = 1..n)        log increments; delta_j = exp(log_d_j) > 0
with D = 1.0 dex (the total drop in log10 M across the data) shared evenly by the n increments, s = 1.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value

from hbm import relation as R
from hbm import model as HM

LN10 = np.log(10.0)


def model(d, cfg: HM.ModelConfig, rel, prior_sd=1.0, total_drop=1.0):
    N = d["Ks"].shape[0]
    if getattr(rel, "kind", "") == "poly_trunc":
        # Mann's polynomial (same priors as hbm/model.py) with the monotone constraint added as a potential
        b0 = numpyro.sample("b0", dist.Normal(-0.6, 1.0))
        bh = numpyro.sample("b_hi", dist.Normal(0.0, 1.0).expand([5]).to_event(1))
        b = jnp.concatenate([b0[None], bh])
        f = lambda mk: R.poly_log10M_b(mk, b)
        x = (jnp.asarray(rel.grid) - R.ZP) / R.POLY_SCALE
        slope = sum(i * b[i] * x ** (i - 1) for i in range(1, 6)) / R.POLY_SCALE   # dlog10M/dM_K
        if rel.eps == 0:
            numpyro.factor("monotone", jnp.where(jnp.all(slope < 0), 0.0, -jnp.inf))
        else:
            numpyro.factor("monotone", jnp.sum(jax.nn.log_sigmoid(-slope / rel.eps)))
    else:
        c_ref = numpyro.sample("c_ref", dist.Normal(-0.6, 0.5))
        if getattr(rel, "transform", "log") == "softplus":
            # delta = k * softplus(u): linear in u where the data pin delta well away from zero (no curved
            # ridge), exponential only in the tail towards zero. k = D/(2n) and u ~ N(1.5, 1.5) give a
            # prior median delta ~ D/n.
            k = total_drop / (2.0 * rel.nbasis)
            ld = numpyro.sample("log_d", dist.Normal(1.5, 1.5).expand([rel.nbasis]).to_event(1))
            delta = numpyro.deterministic("delta", k * jax.nn.softplus(ld))
        else:
            ld = numpyro.sample("log_d", dist.Normal(np.log(total_drop / rel.nbasis), prior_sd)
                                .expand([rel.nbasis]).to_event(1))
            delta = numpyro.deterministic("delta", jnp.exp(ld))
        f = lambda mk: rel.f(mk, c_ref, delta)
    if cfg.use_feh:
        ffeh = numpyro.sample("f_feh", dist.Normal(0.0, 0.5))
        fz = lambda mk: f(mk) + ffeh * d["feh"]
    else:
        fz = f
    sig0 = numpyro.sample("sigma0", dist.HalfNormal(cfg.sigma_prior_scale))
    sigf = lambda mk: sig0
    tau_g = numpyro.sample("tau_gaia", dist.HalfNormal(cfg.tau_gaia_scale)) if cfg.tau_gaia else 0.0
    beta = numpyro.sample("beta_kcont", dist.Normal(0.0, 0.1)) if cfg.kcont_nuisance else 0.0
    if cfg.outliers:
        p_out = numpyro.sample("p_out", dist.Beta(1.0, 19.0))

    with numpyro.plate("sys", N):
        u = numpyro.sample("u_plx", dist.Normal(0.0, 1.0))
        mkA = numpyro.sample("MK_A", dist.Uniform(-1.0, 18.0))
        dKt = numpyro.sample("dK_true", dist.Uniform(-6.0, 10.0))
        zA = numpyro.sample("z_A", dist.Normal(0.0, 1.0))
        zB = numpyro.sample("z_B", dist.Normal(0.0, 1.0))

    plx = d["plx"] + d["eplx"] * u
    mkB = mkA + dKt
    dm = 5.0 * jnp.log10(plx / 100.0)
    Ksys = -2.5 * jnp.log10(10 ** (-0.4 * (mkA - dm)) + 10 ** (-0.4 * (mkB - dm)))
    numpyro.sample("Ks_obs", dist.Normal(Ksys, d["eKs"]), obs=d["Ks"])
    var = d["edK"] ** 2 + d["is_gaia"] * tau_g ** 2
    lldK = dist.Normal(dKt * (1.0 + beta * d["kcont"]), jnp.sqrt(var)).log_prob(d["dK"])
    numpyro.factor("dK_obs", jnp.sum(d["has_dK"] * lldK))

    lmA = LN10 * fz(mkA) + sigf(mkA) * zA
    lmB = LN10 * fz(mkB) + sigf(mkB) * zB
    y1 = jnp.logaddexp(lmA, lmB) + 3.0 * jnp.log(plx / 1000.0)
    y2 = jnp.exp(lmB - lmA)
    h1 = d["has_lnA"] * (1.0 if cfg.use_total else 0.0)
    h2 = d["has_q"] * (1.0 if cfg.use_q else 0.0)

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

    ll = gmm_ll(0.0, 0.0)
    if cfg.outliers:
        ow = cfg.outlier_width ** 2
        ll = jnp.logaddexp(jnp.log1p(-p_out) + ll, jnp.log(p_out) + gmm_ll(ow, ow))
    numpyro.factor("mass_obs", jnp.sum(ll))


SITES = ["b0", "b_hi", "c_ref", "log_d", "f_feh", "sigma0", "tau_gaia", "beta_kcont", "p_out"]


def fit(d, cfg, rel, num_warmup=1000, num_samples=1000, num_chains=2, seed=0, target_accept=0.9,
        dense=True, prior_sd=1.0, progress=False):
    assert cfg.scatter_mode == "per_star" and not cfg.scatter_varies and not cfg.sep_inflation and not cfg.tau_ao
    v = HM.init_values(d, HM.ModelConfig(**{**cfg.__dict__, "relation": "poly"}))
    if getattr(rel, "kind", "") != "poly_trunc":
        v.pop("b0"); v.pop("b_hi")
        c_ref, dl = rel.from_poly(R.MANN19_A)
        v["c_ref"] = jnp.asarray(c_ref)
        if getattr(rel, "transform", "log") == "softplus":
            k = 1.0 / (2.0 * rel.nbasis)
            x = np.maximum(dl, 1e-2) / k
            v["log_d"] = jnp.asarray(np.where(x > 20, x, np.log(np.expm1(x))))     # inverse softplus
        else:
            v["log_d"] = jnp.asarray(np.log(np.maximum(dl, 1e-2)))
    present = [s for s in SITES if s in v]
    kern = NUTS(partial(model, cfg=cfg, rel=rel, prior_sd=prior_sd), init_strategy=init_to_value(values=v),
                target_accept_prob=target_accept, dense_mass=[tuple(present)] if dense else False,
                max_tree_depth=10)
    mcmc = MCMC(kern, num_warmup=num_warmup, num_samples=num_samples, num_chains=num_chains,
                chain_method="sequential", progress_bar=progress)
    mcmc.run(jax.random.PRNGKey(seed), {k: jnp.asarray(x) for k, x in d.items()})
    return mcmc


def summarize(mcmc, rel, mk=HM.MK_GRID):
    from numpyro.diagnostics import summary as nsum
    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    gs = mcmc.get_samples(group_by_chain=True)
    sm = nsum({k: gs[k] for k in SITES if k in gs})
    out = dict(rhat_max=float(max(np.max(v["r_hat"]) for v in sm.values())),
               neff_min=float(min(np.min(v["n_eff"]) for v in sm.values())),
               divergences=int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()))
    rel_d = rel.f(mk[None, :], s["c_ref"][:, None], s["delta"][:, None, :], xp=np)
    out["mk_grid"] = mk.tolist()
    out["rel_mean"] = rel_d.mean(0).tolist()
    out["rel_sd"] = rel_d.std(0).tolist()
    for p in (2.5, 16, 50, 84, 97.5):
        out[f"rel_q{p}"] = np.percentile(rel_d, p, axis=0).tolist()
    out["delta_mean"] = s["delta"].mean(0).tolist()
    out["log_d_sd"] = s["log_d"].std(0).tolist()
    if hasattr(rel, "to_poly"):
        a = rel.to_poly(s["c_ref"], s["delta"])
        out["a_mean"], out["a_sd"] = a.mean(0).tolist(), a.std(0).tolist()
    for k in ["sigma0", "tau_gaia", "beta_kcont", "p_out", "f_feh"]:
        if k in s:
            v = s[k]
            out[k] = dict(mean=float(v.mean()), sd=float(v.std()), q2_5=float(np.percentile(v, 2.5)),
                          q50=float(np.median(v)), q97_5=float(np.percentile(v, 97.5)))
    return out, s


class PolyTrunc:
    """Mann's quintic with f' < 0 imposed on a grid over [lo, hi]: eps = 0 is a hard wall (exact truncation of
    the prior, as Mann+19 did), eps > 0 a smooth barrier sum log sigmoid(-slope/eps) (a soft, biased version)."""
    kind = "poly_trunc"

    def __init__(self, lo=3.75, hi=11.25, eps=0.0, ngrid=61):
        self.grid = np.linspace(lo, hi, ngrid)
        self.eps = eps
        self.name = "polytrunc_hard" if eps == 0 else f"polytrunc_soft{eps:g}"
