"""Read the single input CSV (one row per binary) and turn it into arrays for the model.

See hbm/README.md for the column definitions. Summary:

  required : system, Ks_sys, e_Ks_sys, plx, e_plx
  dK       : dK, e_dK, dK_type ('ao' | 'gaia' | 'none'), [sep_arcsec], [dK_kcont]
  metals   : [feh]
  total    : a3p2, e_a3p2           (arcsec^3 / yr^2)    -- or Mtot, e_Mtot, plx_orbit
  q        : q, e_q, [rho_lna3p2_q]
  samples  : [samples_file]  CSV of orbit posterior draws with column a3p2 and optionally q
  switches : [use_total], [use_q]  (1/0; default 1 where the data exist)

Every system's mass information ends up as a small Gaussian mixture in the two numbers
    y1 = ln(a3p2)   and   y2 = q = M_B / M_A
with per-dimension "present" flags. A plain Gaussian summary is a one-component mixture.
"""
from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd

REQUIRED = ["system", "Ks_sys", "e_Ks_sys", "plx", "e_plx"]
OPTIONAL_DEFAULTS = {
    "dK": np.nan, "e_dK": np.nan, "dK_type": "none", "sep_arcsec": np.nan, "dK_kcont": 0,
    "feh": np.nan, "a3p2": np.nan, "e_a3p2": np.nan, "Mtot": np.nan, "e_Mtot": np.nan,
    "plx_orbit": np.nan, "q": np.nan, "e_q": np.nan, "rho_lna3p2_q": 0.0, "samples_file": "",
    "use_total": 1, "use_q": 1,
}
KMAX = 4  # max mixture components per system


def _fit_gmm(Y, kmax=KMAX, seed=0):
    """Fit a Gaussian mixture (1..kmax components, chosen by BIC) to samples Y (n, d)."""
    from sklearn.mixture import GaussianMixture
    best, best_bic = None, np.inf
    for k in range(1, kmax + 1):
        g = GaussianMixture(k, covariance_type="full", random_state=seed, reg_covar=1e-10).fit(Y)
        b = g.bic(Y)
        if b < best_bic - 10:          # demand a clear improvement before adding components
            best, best_bic = g, b
    return best.weights_, best.means_, best.covariances_


def load_csv(path, use_samples=True):
    df = pd.read_csv(path, comment="#")
    return prepare(df, base_dir=os.path.dirname(os.path.abspath(path)), use_samples=use_samples)


def prepare(df: pd.DataFrame, base_dir=".", use_samples=True):
    """Validate a table and return (data dict of numpy arrays, cleaned DataFrame)."""
    df = df.copy()
    miss = [c for c in REQUIRED if c not in df]
    if miss:
        raise ValueError(f"missing required columns: {miss}")
    for c, v in OPTIONAL_DEFAULTS.items():
        if c not in df:
            df[c] = v
    df["dK_type"] = df["dK_type"].fillna("none").str.lower().str.strip()
    bad = set(df.dK_type) - {"ao", "gaia", "none"}
    if bad:
        raise ValueError(f"dK_type must be ao/gaia/none, got {bad}")
    df["samples_file"] = df["samples_file"].fillna("").astype(str)

    # Total mass given as Mtot at a reference parallax -> convert to a3p2
    conv = df.a3p2.isna() & df.Mtot.notna()
    if conv.any():
        if df.loc[conv, "plx_orbit"].isna().any():
            raise ValueError("rows with Mtot but no a3p2 need plx_orbit (mas) to convert")
        p = df.loc[conv, "plx_orbit"] / 1000.0
        df.loc[conv, "a3p2"] = df.loc[conv, "Mtot"] * p ** 3
        # Mtot error already contains the orbit's own parallax error; keep it (conservative)
        df.loc[conv, "e_a3p2"] = df.loc[conv, "e_Mtot"] * p ** 3

    N = len(df)
    has_dK = (df.dK_type != "none") & df.dK.notna() & df.e_dK.notna()
    is_gaia = (df.dK_type == "gaia") & has_dK
    out = dict(
        Ks=df.Ks_sys.to_numpy(float), eKs=df.e_Ks_sys.to_numpy(float),
        plx=df.plx.to_numpy(float), eplx=df.e_plx.to_numpy(float),
        dK=np.where(has_dK, df.dK, 0.0).astype(float),
        edK=np.where(has_dK, df.e_dK, 1.0).astype(float),
        has_dK=has_dK.to_numpy(float), is_gaia=is_gaia.to_numpy(float),
        sep=np.where(df.sep_arcsec.notna(), df.sep_arcsec, 1.0).astype(float),
        kcont=df.dK_kcont.fillna(0).to_numpy(float),
        feh=df.feh.fillna(0.0).to_numpy(float),
    )
    if df.feh.isna().any():
        warnings.warn(f"{df.feh.isna().sum()} systems have no [Fe/H]; set to 0 for the metallicity term")

    # ---- mass data as Gaussian mixtures in (ln a3p2, q) ----
    logw = np.full((N, KMAX), -1e10)
    mu = np.zeros((N, KMAX, 2))
    sd = np.ones((N, KMAX, 2))
    rr = np.zeros((N, KMAX))
    h1 = np.zeros(N)
    h2 = np.zeros(N)
    for i, row in enumerate(df.itertuples(index=False)):
        want_tot = bool(row.use_total)
        want_q = bool(row.use_q)
        sf = row.samples_file
        if use_samples and sf:
            S = pd.read_csv(os.path.join(base_dir, sf))
            cols, Y = [], []
            if want_tot and "a3p2" in S:
                Y.append(np.log(S["a3p2"].to_numpy())); cols.append(0)
            if want_q and "q" in S:
                Y.append(S["q"].to_numpy()); cols.append(1)
            # q measured separately (e.g. literature) for a system whose draws carry only the total:
            # an independent Gaussian factor in q, the same for every mixture component.
            ext_q = (want_q and "q" not in S and np.isfinite(row.q) and np.isfinite(row.e_q))
            if Y:
                Y = np.column_stack(Y)
                w, m, C = _fit_gmm(Y)
                for k in range(len(w)):
                    logw[i, k] = np.log(w[k])
                    for jj, c in enumerate(cols):
                        mu[i, k, c] = m[k, jj]
                        sd[i, k, c] = np.sqrt(C[k, jj, jj])
                    if len(cols) == 2:
                        rr[i, k] = C[k, 0, 1] / np.sqrt(C[k, 0, 0] * C[k, 1, 1])
                if ext_q:
                    mu[i, :, 1] = row.q
                    sd[i, :, 1] = row.e_q
                    rr[i, :] = 0.0
                h1[i] = 0 in cols
                h2[i] = (1 in cols) or ext_q
                continue
        logw[i, 0] = 0.0
        if want_tot and np.isfinite(row.a3p2) and np.isfinite(row.e_a3p2):
            h1[i] = 1
            mu[i, 0, 0] = np.log(row.a3p2)
            sd[i, 0, 0] = row.e_a3p2 / row.a3p2
        if want_q and np.isfinite(row.q) and np.isfinite(row.e_q):
            h2[i] = 1
            mu[i, 0, 1] = row.q
            sd[i, 0, 1] = row.e_q
        if h1[i] and h2[i]:
            r = row.rho_lna3p2_q
            rr[i, 0] = 0.0 if not np.isfinite(r) else float(np.clip(r, -0.99, 0.99))
    out.update(gmm_logw=logw, gmm_mu=mu, gmm_sd=sd, gmm_r=rr, has_lnA=h1, has_q=h2)
    if (h1 + h2 == 0).any():
        warnings.warn(f"{int((h1 + h2 == 0).sum())} systems have no mass information "
                      "(they only inform nothing but their own latent magnitudes)")
    return out, df
