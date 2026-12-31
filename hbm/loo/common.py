"""Shared pieces of the leave-one-out (LOO) model comparison (plans/loo_model_selection_plan.md, Part A).

* SUITE: the models compared (polynomial degree 3-7, monotone Bernstein degree 5-9, and Mann's method = the quintic
  with non-monotone draws rejected, which reuses the quintic fits).
* datasets: the real input (70 binaries) and simulated samples built on it.
* folds: fixed 10-fold split, stratified by the M_K of each binary's fainter star.
* integrated_loglik: for every posterior draw of the global parameters and every binary, the log likelihood of
  that binary's orbit data (ln a3p2 and/or q) GIVEN its photometry and parallax, with its own latent quantities
  (true parallax, true M_K of A, true dK, scatter deviates z_A and z_B) integrated out.

How the integral is done. Under the model's flat priors on parallax, M_K(A) and dK, the distribution of a binary's
latents given only its photometry and parallax measurement is exactly:
    parallax ~ N(plx_obs, e_plx)
    dK       ~ N(dK_obs, sqrt(e_dK^2 + tau^2 [Gaia-predicted dK only]))
    M_K(A)   ~ N(Ks_sys + 5 log10(plx/100) + 2.5 log10(1 + 10^(-0.4 dK)), e_Ks)     (given parallax and dK)
    z_A, z_B ~ N(0, 1)
(the combined-light magnitude is linear in M_K(A) at fixed parallax and dK, with unit slope). The photometric
evidence p(photometry | global parameters) is then the same for every value of the global parameters, so
    p(orbit, photometry | theta) = const x E_latents[ p(orbit | latents, theta) ],
and the importance ratios PSIS-LOO needs are exactly 1 / E_latents[...]. The expectation is a 5-dimensional
average. integrated_loglik does it with scrambled Sobol (quasi-random) points, the same points for every draw of
theta, after changing variables from (z_A, z_B) to the orbit data so the narrow orbit likelihood is sampled directly.
"""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "hbm" / "results" / "loo"
INPUT = ROOT / "hbm" / "data" / "input_final_kcontfixed.csv"
FINE = np.round(np.arange(3.5, 11.751, 0.05), 3)          # grid for relation draws
REJ_RANGE = (4.0, 11.1)                                    # Mann's constraint: decreasing over the data (reject_nonmonotone.py)


def suite():
    from hbm.model import ModelConfig
    s = {f"poly{n}": ModelConfig(relation="poly", poly_degree=n) for n in range(3, 8)}
    s.update({f"bern{n}": ModelConfig(relation="bern", bern_degree=n) for n in range(5, 10)})
    return s


DERIVED = {"poly5_rej": "poly5"}                            # Mann's method: draws of poly5 that decrease on REJ_RANGE
ALL_MODELS = [f"poly{n}" for n in range(3, 8)] + ["poly5_rej"] + [f"bern{n}" for n in range(5, 10)]


# ----------------------------------------------------------------------------- data
SIM_SPECS = {   # name: faint_c of hbm.simulate.faint_end_truth (0 = Mann's quintic), seed
    "sim_quintic": (0.0, 9101),
    "sim_steep": (0.025, 9102),
    "sim_flat": (-0.0167, 9103),
}


def load_dataset(name="real"):
    """(data dict, DataFrame) for the real input or a simulated sample (same 70 binaries' magnitudes and errors,
    Gaussian orbit summaries, 2% per-star scatter)."""
    import warnings
    warnings.filterwarnings("ignore")
    from hbm.data import load_csv, prepare
    if name == "real":
        return load_csv(str(INPUT))
    from hbm.simulate import load_template, simulate, faint_end_truth
    from hbm import relation as R
    c, seed = SIM_SPECS[name]
    t = load_template(INPUT)
    truth = faint_end_truth(c) if c != 0 else (lambda m: R.mann19_log10M(m))
    s = simulate(t, seed, truth_fn=truth)
    return prepare(s)


def truth_fn(name):
    from hbm.simulate import faint_end_truth
    from hbm import relation as R
    c, _ = SIM_SPECS[name]
    return faint_end_truth(c) if c != 0 else (lambda m: R.mann19_log10M(m))


def subset(d, idx):
    idx = np.asarray(idx)
    return {k: np.asarray(v)[idx] for k, v in d.items()}


def est_mk(d):
    """Rough M_K of each star from the measurements (for stratifying and for labelling only)."""
    msys = d["Ks"] + 5 * np.log10(d["plx"] / 100.0)
    mkA = msys + 2.5 * np.log10(1 + 10 ** (-0.4 * d["dK"]))
    return mkA, mkA + d["dK"]


def folds(d, K=10, seed=20261230):
    """Fold label of each binary: sort by the M_K of the fainter star, then in each consecutive block of K binaries
    give the K fold labels in a random (fixed-seed) order, so faint and bright systems are spread across folds."""
    mkA, mkB = est_mk(d)
    order = np.argsort(-np.fmax(mkA, mkB))
    rng = np.random.default_rng(seed)
    lab = np.empty(len(order), int)
    for s in range(0, len(order), K):
        blk = order[s:s + K]
        lab[blk] = rng.permutation(K)[: len(blk)]
    return lab


# ----------------------------------------------------------------------------- relation for stacks of draws
def global_draws(samples, cfg):
    """Dict of the global parameters needed by the likelihood, one row per draw (numpy)."""
    g = {}
    if cfg.relation == "poly":
        g["b"] = np.column_stack([samples["b0"][:, None], samples["b_hi"]])
    elif cfg.relation == "bern":
        g["c_ref"] = np.asarray(samples["c_ref"])
        g["delta"] = np.asarray(samples["delta"])
    else:
        raise ValueError(cfg.relation)
    S = len(g.get("b", g.get("c_ref")))
    g["sigma0"] = np.asarray(samples["sigma0"])
    g["tau_gaia"] = np.asarray(samples["tau_gaia"]) if "tau_gaia" in samples else np.zeros(S)
    if "p_out" in samples:
        g["p_out"] = np.asarray(samples["p_out"])
    return g


def relation_on_grid(g, cfg, mk):
    from hbm.model import _basis, _poly_grid
    if cfg.relation == "poly":
        return _poly_grid(g["b"], mk)
    basis = _basis(cfg)
    return basis.f(mk[None, :], g["c_ref"][:, None], g["delta"][:, None, :], xp=np)


def monotone_mask(g, cfg, lo=REJ_RANGE[0], hi=REJ_RANGE[1]):
    mk = np.round(np.arange(lo, hi + 1e-9, 0.05), 3)
    r = relation_on_grid(g, cfg, mk)
    return (np.diff(r, axis=1) < 0).all(1)


# ----------------------------------------------------------------------------- integrated likelihood
def _normal_points(M, dim=5, seed=0):
    from scipy.stats import qmc, norm
    u = qmc.Sobol(dim, scramble=True, seed=seed).random(M)
    return norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))


def integrated_loglik_naive(d, cfg, g, M=4096, seed=0, chunk=16, return_se=False):
    """Brute-force check of integrated_loglik: all five latents drawn from their measurement-only distributions
    and the orbit likelihood averaged. Unbiased but very noisy for precise orbits; used only for validation."""
    """(S, N) matrix: log p(orbit_i | photometry_i, parallax_i, theta_s), latents integrated out by quasi-Monte
    Carlo with M points. return_se=True also returns the delta-method Monte Carlo standard error of each entry
    (the plain-MC error; quasi-random points do better, see check_mc in run_loo.py)."""
    import jax
    import jax.numpy as jnp
    from hbm.model import _basis
    from hbm import relation as R
    assert cfg.scatter_mode == "per_star" and not cfg.kcont_nuisance and not cfg.sep_inflation \
        and not cfg.tau_ao and not cfg.use_feh and not cfg.scatter_varies, "option not supported in the LOO score"
    LN10 = np.log(10.0)
    E = jnp.asarray(_normal_points(M, 5, seed), dtype=jnp.float32)          # (M, 5)
    dj = {k: jnp.asarray(v) for k, v in d.items()}
    basis = _basis(cfg)
    h1 = dj["has_lnA"] * (1.0 if cfg.use_total else 0.0)
    h2 = dj["has_q"] * (1.0 if cfg.use_q else 0.0)
    plx = dj["plx"][:, None] + dj["eplx"][:, None] * E[None, :, 0]            # (N, M)
    dm = 5.0 * jnp.log10(plx / 100.0)

    def f_of(p, mk):
        if cfg.relation == "poly":
            return R.poly_log10M_b(mk, p["b"])
        return basis.f(mk, p["c_ref"], p["delta"])

    def one(p):
        sd = jnp.sqrt(dj["edK"] ** 2 + dj["is_gaia"] * p["tau_gaia"] ** 2)
        dK = dj["dK"][:, None] + sd[:, None] * E[None, :, 1]
        mkA = dj["Ks"][:, None] + dm + 2.5 * jnp.log10(1 + 10 ** (-0.4 * dK)) + dj["eKs"][:, None] * E[None, :, 2]
        mkB = mkA + dK
        lmA = LN10 * f_of(p, mkA) + p["sigma0"] * E[None, :, 3]
        lmB = LN10 * f_of(p, mkB) + p["sigma0"] * E[None, :, 4]
        y1 = jnp.logaddexp(lmA, lmB) + 3.0 * jnp.log(plx / 1000.0)
        y2 = jnp.exp(lmB - lmA)

        def gmm(add1, add2):
            mu, sdv = dj["gmm_mu"], dj["gmm_sd"]                                 # (N, K, 2)
            s1 = jnp.sqrt(sdv[..., 0] ** 2 + add1)[:, None, :]
            s2 = jnp.sqrt(sdv[..., 1] ** 2 + add2)[:, None, :]
            z1 = (y1[:, :, None] - mu[:, None, :, 0]) / s1
            z2 = (y2[:, :, None] - mu[:, None, :, 1]) / s2
            H1, H2 = h1[:, None, None], h2[:, None, None]
            r = (dj["gmm_r"] * h1[:, None] * h2[:, None])[:, None, :]
            omr = 1.0 - r ** 2
            qf = (H1 * z1 ** 2 - 2 * r * z1 * z2 + H2 * z2 ** 2) / omr
            llk = dj["gmm_logw"][:, None, :] - 0.5 * qf - H1 * jnp.log(s1) - H2 * jnp.log(s2) \
                - 0.5 * jnp.log(omr) - 0.5 * (H1 + H2) * np.log(2 * np.pi)
            return jax.nn.logsumexp(llk, axis=2)                                   # (N, M)

        ll = gmm(0.0, 0.0)
        if cfg.outliers:
            ow = cfg.outlier_width ** 2
            ll = jnp.logaddexp(jnp.log1p(-p["p_out"]) + ll, jnp.log(p["p_out"]) + gmm(ow, ow))
        lme = jax.nn.logsumexp(ll, axis=1) - np.log(M)
        # delta-method MC error of log(mean w): sd(w) / (sqrt(M) mean(w))
        w = jnp.exp(ll - jnp.max(ll, axis=1, keepdims=True))
        se = jnp.std(w, axis=1) / (jnp.sqrt(M) * jnp.mean(w, axis=1))
        return lme, se

    fn = jax.jit(jax.vmap(one))
    S = len(g["sigma0"])
    keys = [k for k in ("b", "c_ref", "delta", "sigma0", "tau_gaia", "p_out") if k in g]
    out, ses = [], []
    for s0 in range(0, S, chunk):
        p = {k: jnp.asarray(g[k][s0:s0 + chunk], dtype=jnp.float32) for k in keys}
        n = len(p["sigma0"])
        if n < chunk:                                    # pad to keep one compiled shape
            p = {k: jnp.concatenate([v, jnp.repeat(v[-1:], chunk - n, axis=0)]) for k, v in p.items()}
        a, b = fn(p)
        out.append(np.asarray(a)[:n]); ses.append(np.asarray(b)[:n])
    ll = np.concatenate(out).astype(float)
    return (ll, np.concatenate(ses).astype(float)) if return_se else ll


def integrated_loglik(d, cfg, g, M=32768, seed=0, chunk=2, return_se=False):
    """(S, N) matrix: log p(orbit_i | photometry_i, parallax_i, theta_s), latents integrated out.

    Integration. Parallax, dK and M_K(A) are drawn from their measurement-only distributions (module docstring).
    The scatter deviates z_A, z_B are integrated by changing variables to the orbit data space, so the narrow orbit
    likelihood becomes the sampling distribution instead of a needle the samples must hit:
      * total and q measured: draw (ln a3p2, q) from the orbit mixture, solve for (ln M_A, ln M_B) at the sampled
        parallax; weight = phi(z_A) phi(z_B) / (sigma^2 q)            [|d(lnM_A, lnM_B)/d(ln a3p2, q)| = 1/q]
      * total only: draw z_A ~ N(0,1) and ln a3p2 from the mixture; M_B = M_tot - M_A (weight 0 if <= 0);
        weight = phi(z_B) M_tot / (sigma M_B)
      * q only: draw z_A ~ N(0,1) and q from the mixture; ln M_B = ln M_A + ln q (weight 0 if q <= 0);
        weight = phi(z_B) / (sigma q)
    The estimate is the mean weight over M scrambled Sobol points (6 dimensions; the same points for every draw).
    With the outlier option the mixture is extended by the broad components with weights p_out and 1 - p_out.
    return_se=True also returns the delta-method error sd(w) / (sqrt(M) mean(w)) of each entry (the plain-MC
    error; quasi-random points usually do better)."""
    import jax
    import jax.numpy as jnp
    from jax.scipy.stats import norm as jnorm
    from hbm.model import _basis
    from hbm import relation as R
    assert cfg.scatter_mode == "per_star" and not cfg.kcont_nuisance and not cfg.sep_inflation \
        and not cfg.tau_ao and not cfg.use_feh and not cfg.scatter_varies, "option not supported in the LOO score"
    from scipy.stats import qmc, norm
    LN10 = np.log(10.0)
    U = qmc.Sobol(6, scramble=True, seed=seed).random(M)
    U = np.clip(U, 1e-12, 1 - 1e-12)
    E = jnp.asarray(norm.ppf(U))                      # (M, 6) standard normals
    Ucomp = jnp.asarray(U[:, 3])                      # uniform for the mixture-component choice
    dj = {k: jnp.asarray(v) for k, v in d.items()}
    basis = _basis(cfg)
    h1 = np.asarray(d["has_lnA"]) * (1.0 if cfg.use_total else 0.0)
    h2 = np.asarray(d["has_q"]) * (1.0 if cfg.use_q else 0.0)
    if np.any(h1 + h2 == 0):
        raise ValueError("a scored binary has no orbit data")
    H1, H2 = jnp.asarray(h1)[:, None], jnp.asarray(h2)[:, None]
    plx = dj["plx"][:, None] + dj["eplx"][:, None] * E[None, :, 0]            # (N, M), mas
    lnplx3 = 3.0 * jnp.log(plx / 1000.0)
    dm = 5.0 * jnp.log10(plx / 100.0)
    K = d["gmm_logw"].shape[1]

    def f_of(p, mk):
        return R.poly_log10M_b(mk, p["b"])

    def one(p):
        sig = p["sigma0"]
        sd = jnp.sqrt(dj["edK"] ** 2 + dj["is_gaia"] * p["tau_gaia"] ** 2)
        dK = dj["dK"][:, None] + sd[:, None] * E[None, :, 1]
        mkA = dj["Ks"][:, None] + dm + 2.5 * jnp.log10(1 + 10 ** (-0.4 * dK)) + dj["eKs"][:, None] * E[None, :, 2]
        muA = LN10 * f_of(p, mkA)
        muB = LN10 * f_of(p, mkA + dK)
        # mixture components (optionally extended by the broad outlier copies)
        logw, mu, sdv, r = dj["gmm_logw"], dj["gmm_mu"], dj["gmm_sd"], dj["gmm_r"]
        if cfg.outliers:
            ow = cfg.outlier_width ** 2
            logw = jnp.concatenate([logw + jnp.log1p(-p["p_out"]), logw + jnp.log(p["p_out"])], axis=1)
            mu = jnp.concatenate([mu, mu], axis=1)
            sdv = jnp.concatenate([sdv, jnp.sqrt(sdv ** 2 + ow)], axis=1)
            r_b = r * sdv[:, :K, 0] * sdv[:, :K, 1] / (sdv[:, K:, 0] * sdv[:, K:, 1])   # same covariance + ow I
            r = jnp.concatenate([r, r_b], axis=1)
        w = jnp.exp(logw - jax.nn.logsumexp(logw, axis=1, keepdims=True))
        cw = jnp.cumsum(w, axis=1)                                              # (N, K')
        k = jnp.sum(Ucomp[None, :, None] > cw[:, None, :], axis=2)            # (N, M) component index
        k = jnp.minimum(k, w.shape[1] - 1)
        take = lambda a: jnp.take_along_axis(a, k, axis=1)
        m1, m2 = take(mu[..., 0]), take(mu[..., 1])
        s1, s2, rr = take(sdv[..., 0]), take(sdv[..., 1]), take(r) * H1 * H2
        e4, e5 = E[None, :, 4], E[None, :, 5]
        y1 = m1 + s1 * e4
        y2 = m2 + s2 * jnp.where(H1 * H2 > 0, rr * e4 + jnp.sqrt(1 - rr ** 2) * e5, e4)
        lnMtot = y1 - lnplx3
        qpos = y2 > 0
        lnq = jnp.log(jnp.where(qpos, y2, 1.0))
        # case total + q
        lA_tq = lnMtot - jnp.log1p(jnp.where(qpos, y2, 1.0))
        lw_tq = jnorm.logpdf((lA_tq - muA) / sig) + jnorm.logpdf((lA_tq + lnq - muB) / sig) - 2 * jnp.log(sig) - lnq
        lw_tq = jnp.where(qpos, lw_tq, -jnp.inf)
        # case total only (z_A = e5)
        lA = muA + sig * e5
        MBpos = lnMtot > lA
        lB_t = lnMtot + jnp.log(-jnp.expm1(jnp.where(MBpos, lA - lnMtot, -1.0)))
        lw_t = jnorm.logpdf((lB_t - muB) / sig) + lnMtot - lB_t - jnp.log(sig)
        lw_t = jnp.where(MBpos, lw_t, -jnp.inf)
        # case q only (z_A = e5)
        lw_q = jnorm.logpdf((lA + lnq - muB) / sig) - jnp.log(sig) - lnq
        lw_q = jnp.where(qpos, lw_q, -jnp.inf)
        lw = jnp.where(H1 * H2 > 0, lw_tq, jnp.where(H1 > 0, lw_t, lw_q))
        lme = jax.nn.logsumexp(lw, axis=1) - np.log(M)
        ww = jnp.exp(lw - jnp.max(lw, axis=1, keepdims=True))
        se = jnp.std(ww, axis=1) / (jnp.sqrt(M) * jnp.mean(ww, axis=1))
        return lme, se

    if cfg.relation == "bern":
        # evaluate the Bernstein form through its exact power-series coefficients (Horner): same curve, ~4x faster
        g = dict(g, b=basis.to_b(g["c_ref"], g["delta"]))
    fn = jax.jit(jax.vmap(one))
    S = len(g["sigma0"])
    keys = [k for k in ("b", "sigma0", "tau_gaia", "p_out") if k in g]
    out, ses = [], []
    for s0 in range(0, S, chunk):
        p = {k: jnp.asarray(g[k][s0:s0 + chunk]) for k in keys}
        n = len(p["sigma0"])
        if n < chunk:                                    # pad to keep one compiled shape
            p = {k: jnp.concatenate([v, jnp.repeat(v[-1:], chunk - n, axis=0)]) for k, v in p.items()}
        a, b = fn(p)
        out.append(np.asarray(a)[:n]); ses.append(np.asarray(b)[:n])
    ll = np.concatenate(out).astype(float)
    return (ll, np.concatenate(ses).astype(float)) if return_se else ll
