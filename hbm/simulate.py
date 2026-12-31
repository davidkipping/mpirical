"""Simulate binary samples that mimic the real calibration sample.

The template is the input table itself (hbm/data/input_provisional.csv by default): each simulated binary
copies one real system's magnitudes, parallax, error bars and which data types it has (AO or Gaia dK,
total mass, q, correlation). True masses follow the Mann+19 quintic with an independent fractional
scatter per STAR (default 2%).

All random numbers are drawn in a fixed order from the seed, so two calls with the same seed but
different systematic-error options (Kcont shift, mis-stated Gaia dK errors) share the same noise.
That "paired" design isolates the effect of the systematic from ordinary random scatter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import relation as R
from .data import load_csv, prepare

LN10 = np.log(10.0)


def load_template(path):
    _, df = load_csv(path)
    return df


def true_magnitudes(t):
    msys = t.Ks_sys + 5 * np.log10(t.plx / 100.0)
    dK = t.dK.fillna(0.5).clip(lower=0.0)
    mkA = msys + 2.5 * np.log10(1 + 10 ** (-0.4 * dK))
    return mkA.to_numpy(), (mkA + dK).to_numpy()


def simulate(t: pd.DataFrame, seed: int, sigma=0.02, a_true=R.MANN19_A,
             kcont_shift=None, gaia_err_factor=1.0, gaia_offset=0.0, truth_fn=None):
    """Return a DataFrame in the input schema plus truth columns (prefixed true_).

    kcont_shift : None, or callable dK -> shift added to the observed dK of flagged (dK_kcont=1) systems.
    gaia_err_factor : true error of Gaia-predicted dK = factor x stated error.
    gaia_offset : constant offset added to Gaia-predicted dK (a biased G-to-K model).
    truth_fn : None (Mann+19 polynomial with coefficients a_true), or a callable M_K -> true log10 M.
    """
    rng = np.random.default_rng(seed)
    N = len(t)
    n = {k: rng.standard_normal(N) for k in
         ["zA", "zB", "plx", "Ks", "dK", "lnA", "q"]}
    mkA, mkB = true_magnitudes(t)
    tf = truth_fn or (lambda m: R.mann19_log10M(m, a_true))
    lmA = LN10 * tf(mkA) + sigma * n["zA"]
    lmB = LN10 * tf(mkB) + sigma * n["zB"]
    MA, MB = np.exp(lmA), np.exp(lmB)
    plx_t = t.plx.to_numpy()
    dm = 5 * np.log10(plx_t / 100.0)
    Ks_t = -2.5 * np.log10(10 ** (-0.4 * (mkA - dm)) + 10 ** (-0.4 * (mkB - dm)))
    dK_t = mkB - mkA

    s = t.copy()
    s["plx"] = plx_t + t.e_plx.to_numpy() * n["plx"]
    s["Ks_sys"] = Ks_t + t.e_Ks_sys.to_numpy() * n["Ks"]
    is_g = (t.dK_type == "gaia").to_numpy()
    fac = np.where(is_g, gaia_err_factor, 1.0)
    dKo = dK_t + fac * t.e_dK.fillna(0.05).to_numpy() * n["dK"] + np.where(is_g, gaia_offset, 0.0)
    if kcont_shift is not None:
        dKo = dKo + np.where(t.dK_kcont.to_numpy() > 0, kcont_shift(dK_t), 0.0)
    s["dK"] = dKo

    lnA_t = np.log(MA + MB) + 3 * np.log(plx_t / 1000.0)
    q_t = MB / MA
    fe = (t.e_a3p2 / t.a3p2).to_numpy()
    rho = t.rho_lna3p2_q.fillna(0).to_numpy()
    n_q = rho * n["lnA"] + np.sqrt(1 - rho ** 2) * n["q"]
    lnA_o = lnA_t + fe * n["lnA"]
    s["a3p2"] = np.where(t.a3p2.notna(), np.exp(lnA_o), np.nan)
    s["e_a3p2"] = np.where(t.a3p2.notna(), fe * s["a3p2"], np.nan)
    s["q"] = np.where(t.q.notna(), q_t + t.e_q.to_numpy() * n_q, np.nan)
    s["Mtot"] = np.nan
    s["e_Mtot"] = np.nan
    s["plx_orbit"] = np.nan
    s["samples_file"] = ""
    s["true_MK_A"], s["true_MK_B"], s["true_M_A"], s["true_M_B"] = mkA, mkB, MA, MB
    s["true_plx"] = plx_t
    return s


def kcont_linear(c=-0.03, c0=0.0):
    """Shift of published minus true dK, e.g. -0.03*dK (user's estimate) or -(0.01 + 0.062 dK) (full flip)."""
    return lambda dK: c0 + c * dK


def faint_end_truth(c, m0=9.5):
    """Mann+19 quintic plus -c (M_K - m0)^2 for M_K > m0: c > 0 steepens the faint end, c < 0 flattens it.
    c = 0.025 makes the slope at M_K = 11 -0.136 dex/mag instead of -0.060 (mass 13% lower at 11);
    c = -0.0167 makes it -0.011 (mass 9% higher at 11; still decreasing up to M_K = 11.25)."""
    return lambda m: R.mann19_log10M(m) - c * np.clip(np.asarray(m) - m0, 0.0, None) ** 2


# ----------------------------------------------------------------------------------------------------------------
# Joint mass-radius simulations (hbm/radius.py)
# ----------------------------------------------------------------------------------------------------------------
def mann15_log10R(mk):
    from .radius import mann15_R
    return np.log10(mann15_R(mk))


def simulate_joint(t: pd.DataFrame, singles: pd.DataFrame, attach: pd.DataFrame, seed: int, sigma_M=0.03,
                   sigma_R=0.025, rho=0.0, dT=-15.0, n_extra_F=0, extra_eM=0.02, extra_eR=0.04,
                   singles_masses=True, f_truth=None, g_truth=None):
    """Simulated binaries + radius stars with correlated mass and radius deviates.

    t       : binary template (hbm.data.load_csv DataFrame); simulated with hbm.simulate.simulate (sigma = sigma_M).
    singles : the radius stars actually used (radius.select_singles output: useB, useC, useM columns).
              Each keeps its measured M_K, parallax, Teff and error bars; true values are re-drawn from the model.
    attach  : radius rows attached to binary components (radius.prepare_radius output, kind theta or R).
    n_extra_F: synthetic extra stars with mass (error extra_eM) and radius (theta, error extra_eR), M_K ~ U(5, 10).
    singles_masses: False -> the type F singles lose their masses (then only the binary GJ 65 pair has M and R).
    Truth: f = Mann+19 quintic, g = log10 of the Mann+15 quadratic R(M_K), shared Teff zero-point dT
    (T_true = Teff_obs + dT). Returns (binary DataFrame, singles DataFrame, attach DataFrame, truth dict)."""
    from .radius import THETA_K, SED_K
    f_truth = f_truth or (lambda m: R.mann19_log10M(m))
    g_truth = g_truth or mann15_log10R
    s = simulate(t, seed, sigma=sigma_M, truth_fn=f_truth)
    rng = np.random.default_rng(seed + 7919)
    c = np.sqrt(1 - rho ** 2)

    # binary-attached radii
    A = attach.copy()
    sysidx = {n: i for i, n in enumerate(s.system)}
    for j, r in A.iterrows():
        i = sysidx[r.system]
        mk = s.true_MK_B.iloc[i] if r.comp == "B" else s.true_MK_A.iloc[i]
        Mt = s.true_M_B.iloc[i] if r.comp == "B" else s.true_M_A.iloc[i]
        z = (np.log(Mt) - LN10 * f_truth(mk)) / sigma_M
        lnR = LN10 * g_truth(mk) + sigma_R * (rho * z + c * rng.standard_normal())
        e = r.error / r.value
        if r.kind == "theta":
            th = np.exp(lnR) / (THETA_K * 1000.0 / s.true_plx.iloc[i])
            A.loc[j, "value"] = th * np.exp(e * rng.standard_normal())
            A.loc[j, "error"] = e * A.loc[j, "value"]
        else:
            A.loc[j, "value"] = np.exp(lnR + e * rng.standard_normal())
            A.loc[j, "error"] = e * A.loc[j, "value"]

    S = singles.copy().reset_index(drop=True)
    if not singles_masses:
        S["useM"] = False
    if n_extra_F:
        mk = rng.uniform(5.0, 10.0, n_extra_F)
        ex = pd.DataFrame(dict(star=[f"sim F{k}" for k in range(n_extra_F)], plx=100.0, e_plx=0.02,
                               Ks=mk, e_Ks=0.02, MK_obs=mk, feh=0.0, useB=False, useC=True, useM=True,
                               theta=1.0, e_theta=extra_eR, M_obs=1.0, e_M_obs=extra_eM, Teff=np.nan,
                               e_Teff=np.nan, Fbol=np.nan, e_Fbol=np.nan))
        S = pd.concat([S, ex], ignore_index=True)
    N = len(S)
    mk_t = S.MK_obs.to_numpy(float)
    plx_t = S.plx.to_numpy(float)
    n = {k: rng.standard_normal(N) for k in ("z", "w", "plx", "Ks", "T", "F", "th", "M")}
    lnM = LN10 * f_truth(mk_t) + sigma_M * n["z"]
    lnR = LN10 * g_truth(mk_t) + sigma_R * (rho * n["z"] + c * n["w"])
    d_t = 1000.0 / plx_t
    S["plx"] = plx_t + S.e_plx.to_numpy() * n["plx"]
    S["Ks"] = mk_t - 5 * np.log10(plx_t / 100.0) + S.e_Ks.to_numpy() * n["Ks"]
    eth = (S.e_theta / S.theta).to_numpy(float)
    th_t = np.exp(lnR) / (THETA_K * d_t)
    S["theta"] = np.where(S.useC, th_t * np.exp(eth * n["th"]), np.nan)
    S["e_theta"] = eth * S.theta
    T_t = S.Teff.to_numpy(float) + dT                          # template Teff_obs + dT = true T
    F_t = (np.exp(lnR) / (SED_K * d_t)) ** 2 * T_t ** 4
    eF = (S.e_Fbol / S.Fbol).to_numpy(float)
    S["Teff"] = np.where(S.useB, T_t - dT + S.e_Teff.to_numpy(float) * n["T"], np.nan)
    S["Fbol"] = np.where(S.useB, F_t * np.exp(eF * n["F"]), np.nan)
    S["e_Fbol"] = eF * S.Fbol
    eM = (S.e_M_obs / S.M_obs).to_numpy(float)
    S["M_obs"] = np.where(S.useM, np.exp(lnM + eM * n["M"]), np.nan)
    S["e_M_obs"] = eM * S.M_obs
    S["true_MK"], S["true_lnM"], S["true_lnR"] = mk_t, lnM, lnR
    truth = dict(sigma_M=sigma_M, sigma_R=sigma_R, rho=rho, dT=dT, seed=seed, n_extra_F=n_extra_F,
                 singles_masses=singles_masses)
    return s, S, A, truth
