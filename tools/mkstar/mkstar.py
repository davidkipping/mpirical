#!/usr/bin/env python3
"""Mass, radius, mean density and surface gravity of an M dwarf from its parallax and 2MASS Ks magnitude.

It uses the joint mass-radius-M_K relations of this work (paper/mass_mk_dr4.tex). They come from a single
hierarchical fit to the visual binaries (masses), interferometric angular diameters and bolometric-flux radii.

For each Monte Carlo sample the tool draws:
  1. a parallax and a Ks from their (Gaussian) measurement errors, which gives an absolute magnitude M_K;
  2. one posterior draw of the two relations, log10 M = f(M_K) and log10 R = g(M_K), and of the scatter;
  3. the star's own deviation from the relations, (eps_M, eps_R) ~ bivariate normal(0; sigma_M, sigma_R, rho_MR),
     in ln M and ln R.
     rho_MR, the correlation between a star's mass and radius deviations, is poorly constrained by present data.
     Its posterior is close to the flat prior on [-1, 1], and every draw keeps its own value. The density errors
     therefore include our ignorance of rho_MR. The option --rho fixes it, for a sensitivity test.

Then M = 10^f e^eps_M, R = 10^g e^eps_R, rho* = M/R^3 (in solar units and g/cm^3), log g = 4.438 + log10 M - 2 log10 R.

Usage, command line:
    python mkstar.py PLX E_PLX KS E_KS                    # parallax in mas, Ks in mag
    python mkstar.py 100.0 0.05 6.50 0.02 --samples out.csv
    python mkstar.py 100.0 0.05 6.50 0.02 --rho 0.9       # fix the mass-radius scatter correlation
Usage, Python:
    from mkstar import star_posterior
    r = star_posterior(100.0, 0.05, 6.50, 0.02)
    r["mass"]["mean"], r["radius"]["std"], r["density_cgs"]["median"], r["corr"], r["samples"]

Needs only numpy. The posterior draws are read from mkstar_draws.csv next to this file.

Notes
- Use the 2MASS Ks of the star alone. Unresolved binaries give wrong values, because their light is combined.
- Recommended range: 3.75 <= M_K <= 10.5. Outside it a warning is issued. Beyond 3.75-11.25, where the relations are
  constrained to decrease, nothing is returned.
- The radius data reach M_K ~ 9.3. Fainter than that, the radius relation is set by its monotone shape and its
  prior, and its uncertainty grows to about 7% by M_K = 10.5. The quoted errors include this.
- The parallax is treated as a Gaussian measurement with no distance prior. This is fine when parallax/error > ~10;
  a warning is issued otherwise.
- The [Fe/H] dependence is not included: the fitted terms are consistent with zero for mass and weak for radius.
"""
from __future__ import annotations

import argparse
import os
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ZP = 7.5
MK_FIT = (3.75, 11.25)      # range over which both relations are constrained to decrease
MK_REC = (3.75, 10.5)       # recommended range
RHO_SUN_CGS = 1.4097        # mean solar density, g/cm^3 (IAU nominal values)
LOGG_SUN = 4.4380           # log10 of solar surface gravity, cgs
_DRAWS = None


def _load_draws(path=None):
    global _DRAWS
    if _DRAWS is None or path is not None:
        path = path or os.path.join(HERE, "mkstar_draws.csv")
        with open(path) as fh:
            lines = [ln for ln in fh if not ln.startswith("#")]
        cols = lines[0].strip().split(",")
        x = np.loadtxt(lines[1:], delimiter=",")
        a = x[:, [i for i, c in enumerate(cols) if c.startswith("a")]]
        r = x[:, [i for i, c in enumerate(cols) if c.startswith("r") and c[1:].isdigit()]]
        _DRAWS = dict(a=a, r=r, sM=x[:, cols.index("sigma_M")], sR=x[:, cols.index("sigma_R")],
                      rho=x[:, cols.index("rho_MR")])
    return _DRAWS


def _poly(mk, c):
    """sum c_i (mk - 7.5)^i, with c of shape (..., n+1) broadcast against mk."""
    x = np.asarray(mk) - ZP
    return sum(c[..., i] * x ** i for i in range(c.shape[-1]))


def log10_mass_relation(mk, a):
    return _poly(mk, a)


def log10_radius_relation(mk, r):
    return _poly(mk, r)


def _summary(x):
    q = np.percentile(x, [2.5, 16, 50, 84, 97.5])
    m, s = float(np.mean(x)), float(np.std(x))
    return dict(mean=m, std=s, frac=s / m if m else np.nan, median=float(q[2]), lo68=float(q[1]),
                hi68=float(q[3]), lo95=float(q[0]), hi95=float(q[4]),
                skew=float(np.mean(((x - m) / s) ** 3)) if s > 0 else 0.0)


def star_posterior(plx, e_plx, ks, e_ks, n=100_000, seed=None, scatter=True, rho=None, draws_file=None):
    """Monte Carlo posterior of mass, radius, density and log g.

    plx, e_plx : parallax and its error (mas);  ks, e_ks : 2MASS Ks and its error (mag)
    scatter    : include the intrinsic scatter about the relations (True for a real star)
    rho        : None (default) marginalises the mass-radius scatter correlation over its posterior;
                 a number in [-1, 1] fixes it (sensitivity tests only)
    Returns a dict with summaries for 'mass' (Msun), 'radius' (Rsun), 'density' (solar units), 'density_cgs'
    (g/cm^3), 'logg' (cgs) and 'mk', the correlation matrix 'corr' of (ln M, ln R, ln rho), and 'samples'.
    """
    if plx <= 0:
        raise ValueError("parallax must be positive")
    if e_plx > 0 and plx / e_plx < 10:
        warnings.warn(f"parallax S/N = {plx / e_plx:.1f} < 10: without a distance prior the result may be biased")
    if rho is not None and not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")
    D = _load_draws(draws_file)
    rng = np.random.default_rng(seed)
    p = plx + e_plx * rng.standard_normal(n)
    if np.any(p <= 0):
        raise ValueError("parallax draws reach zero; the parallax is too uncertain for this tool")
    mk = ks + e_ks * rng.standard_normal(n) + 5.0 * np.log10(p / 100.0)
    mk_med = float(np.median(mk))
    if not MK_REC[0] <= mk_med <= MK_REC[1]:
        warnings.warn(f"M_K = {mk_med:.2f} lies outside the recommended range {MK_REC[0]}-{MK_REC[1]}")
    out = np.mean((mk < MK_FIT[0]) | (mk > MK_FIT[1]))
    if out > 0.025:
        raise ValueError(f"{100 * out:.1f}% of M_K samples fall outside {MK_FIT[0]}-{MK_FIT[1]}, where the "
                         "relations are not constrained; no result is returned")
    j = rng.integers(0, len(D["a"]), n)
    lnM = np.log(10.0) * log10_mass_relation(mk, D["a"][j])
    lnR = np.log(10.0) * log10_radius_relation(mk, D["r"][j])
    if scatter:
        rh = D["rho"][j] if rho is None else np.full(n, float(rho))
        z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
        lnM = lnM + D["sM"][j] * z1
        lnR = lnR + D["sR"][j] * (rh * z1 + np.sqrt(1.0 - rh ** 2) * z2)
    lnrho = lnM - 3.0 * lnR
    M, R, rho_sun = np.exp(lnM), np.exp(lnR), np.exp(lnrho)
    logg = LOGG_SUN + (lnM - 2.0 * lnR) / np.log(10.0)
    return dict(mass=_summary(M), radius=_summary(R), density=_summary(rho_sun),
                density_cgs=_summary(RHO_SUN_CGS * rho_sun), logg=_summary(logg), mk=_summary(mk),
                corr=np.corrcoef(np.vstack([lnM, lnR, lnrho])),
                samples=dict(mk=mk, mass=M, radius=R, density=rho_sun, logg=logg))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("plx", type=float, help="parallax (mas)")
    ap.add_argument("e_plx", type=float, help="parallax error (mas)")
    ap.add_argument("ks", type=float, help="2MASS Ks (mag)")
    ap.add_argument("e_ks", type=float, help="Ks error (mag)")
    ap.add_argument("-n", type=int, default=100_000, help="Monte Carlo samples (default 1e5)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-scatter", action="store_true", help="relation uncertainty only (no intrinsic scatter)")
    ap.add_argument("--rho", type=float, default=None, help="fix the mass-radius scatter correlation")
    ap.add_argument("--samples", metavar="FILE", help="write the samples (M_K, M, R, rho, log g) to a CSV file")
    a = ap.parse_args(argv)
    r = star_posterior(a.plx, a.e_plx, a.ks, a.e_ks, n=a.n, seed=a.seed, scatter=not a.no_scatter, rho=a.rho)
    print(f"M_K     = {r['mk']['median']:.3f} +/- {r['mk']['std']:.3f}")
    for k, lab, unit, fmt in [("mass", "Mass", "Msun", ".4f"), ("radius", "Radius", "Rsun", ".4f"),
                              ("density", "Density", "rho_sun", ".3f"), ("density_cgs", "Density", "g/cm^3", ".3f"),
                              ("logg", "log g", "cgs", ".4f")]:
        s = r[k]
        frac = f"; {100 * s['frac']:.2f}%" if k != "logg" else ""
        print(f"{lab:8s}= {s['mean']:{fmt}} +/- {s['std']:{fmt}} {unit:8s}(median {s['median']:{fmt}}, "
              f"68% [{s['lo68']:{fmt}}, {s['hi68']:{fmt}}]{frac}; skew {s['skew']:+.2f})")
    c = r["corr"]
    print(f"correlations: (ln M, ln R) {c[0, 1]:+.2f}   (ln M, ln rho) {c[0, 2]:+.2f}   (ln R, ln rho) {c[1, 2]:+.2f}")
    if max(abs(r[k]["skew"]) for k in ("mass", "radius", "density")) > 0.3:
        print("note: |skewness| > 0.3; use the percentiles or the samples rather than mean +/- std")
    if a.samples:
        S = r["samples"]
        np.savetxt(a.samples, np.column_stack([S["mk"], S["mass"], S["radius"], S["density"], S["logg"]]),
                   delimiter=",", header="M_K,mass_Msun,radius_Rsun,density_solar,logg_cgs", comments="")


if __name__ == "__main__":
    main()
