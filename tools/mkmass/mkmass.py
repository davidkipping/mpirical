#!/usr/bin/env python3
"""Mass of an M dwarf from its parallax and 2MASS Ks magnitude, using the revised mass-M_K relation
(degree-7 monotone polynomial, Gaia DR4 recalibration; paper/mass_mk_dr4.tex).

The mass posterior combines three sources of uncertainty, by Monte Carlo:
  1. the measurement errors on the parallax and on Ks (taken as Gaussian);
  2. the uncertainty of the relation itself (posterior draws of its coefficients);
  3. the intrinsic scatter of real stars about the relation (sigma ~ 2.8% per star, in ln M).

Usage, command line:
    python mkmass.py PLX E_PLX KS E_KS            # parallax in mas, Ks in mag
    python mkmass.py 100.0 0.05 6.50 0.02 --samples out.csv
Usage, Python:
    from mkmass import mass_posterior
    r = mass_posterior(100.0, 0.05, 6.50, 0.02)
    r["mean"], r["std"], r["median"], r["lo68"], r["hi68"], r["samples"]

Needs only numpy. The coefficient draws are read from mkmass_draws.csv next to this file.

Notes
- Use the 2MASS Ks of the star alone. Unresolved binaries give a wrong mass, because their light is combined.
- Recommended range: 3.75 <= M_K <= 10.5. Outside it a warning is issued, and beyond the fitted range
  (3.75-11.25) no mass is returned.
- The parallax is treated as a Gaussian measurement with no distance prior. This is fine when
  parallax/error > ~10 (a warning is issued otherwise).
- The posterior is close to log-normal, not Gaussian. With precise inputs its scatter (about 2.8%) dominates,
  and mean +/- std describes it well; the output reports the skewness so you can check.
"""
from __future__ import annotations

import argparse
import os
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ZP = 7.5
MK_FIT = (3.75, 11.25)      # range over which the polynomial is constrained to decrease
MK_REC = (3.75, 10.5)       # recommended range
_DRAWS = None


def _load_draws():
    global _DRAWS
    if _DRAWS is None:
        path = os.path.join(HERE, "mkmass_draws.csv")
        with open(path) as fh:
            lines = [ln for ln in fh if not ln.startswith("#")]
        cols = lines[0].strip().split(",")
        x = np.loadtxt(lines[1:], delimiter=",")
        a = x[:, [cols.index(f"a{i}") for i in range(8)]]
        _DRAWS = (a, x[:, cols.index("sigma0")])
    return _DRAWS


def log10_mass_relation(mk, a):
    """log10(M/Msun) for absolute magnitude(s) mk and coefficient row(s) a (shape (..., 8))."""
    x = np.asarray(mk) - ZP
    return sum(a[..., i] * x ** i for i in range(a.shape[-1]))


def mass_posterior(plx, e_plx, ks, e_ks, n=100_000, seed=None, scatter=True):
    """Mass posterior (Msun) for parallax plx +/- e_plx (mas) and apparent Ks magnitude ks +/- e_ks.

    Returns a dict: mean, std, median, lo68, hi68, lo95, hi95, skewness, MK (median, std), samples.
    scatter=False omits the intrinsic scatter (gives the uncertainty of the relation's mean mass only).
    """
    if plx <= 0 or e_plx < 0 or e_ks < 0:
        raise ValueError("need plx > 0 and non-negative errors")
    if e_plx > 0 and plx / e_plx < 10:
        warnings.warn(f"parallax S/N = {plx / e_plx:.1f} < 10: with no distance prior the result may be biased")
    rng = np.random.default_rng(seed)
    a, sig = _load_draws()
    k = rng.integers(0, len(a), n)
    p = plx + e_plx * rng.standard_normal(n)
    p = p[p > 0] if np.any(p <= 0) else p
    k = k[: len(p)]
    mk = ks + e_ks * rng.standard_normal(len(p)) + 5.0 * np.log10(p / 100.0)
    mk_med = float(np.median(mk))
    if not (MK_REC[0] <= mk_med <= MK_REC[1]):
        warnings.warn(f"M_K = {mk_med:.2f} is outside the recommended range {MK_REC[0]}-{MK_REC[1]}")
    inside = (mk >= MK_FIT[0]) & (mk <= MK_FIT[1])
    if inside.mean() < 0.975:
        # dropping a sizeable tail would truncate (and bias) the posterior, so refuse instead
        raise ValueError(f"{100 * (1 - inside.mean()):.1f}% of M_K draws (median {mk_med:.2f}) fall outside the fitted "
                         f"range {MK_FIT[0]}-{MK_FIT[1]}; the relation cannot be applied")
    if inside.mean() < 1:
        warnings.warn(f"{100 * (1 - inside.mean()):.2f}% of M_K draws fall just outside {MK_FIT}; they are dropped")
    mk, k = mk[inside], k[inside]
    lnM = np.log(10.0) * log10_mass_relation(mk, a[k])
    if scatter:
        lnM = lnM + sig[k] * rng.standard_normal(len(mk))
    m = np.exp(lnM)
    q = np.percentile(m, [2.5, 16, 50, 84, 97.5])
    mu, sd = float(m.mean()), float(m.std())
    return dict(mean=mu, std=sd, median=float(q[2]), lo68=float(q[1]), hi68=float(q[3]),
                lo95=float(q[0]), hi95=float(q[4]), skewness=float(np.mean(((m - mu) / sd) ** 3)),
                MK=mk_med, e_MK=float(mk.std()), n=len(m), samples=m)


def main():
    ap = argparse.ArgumentParser(description="M dwarf mass from parallax and 2MASS Ks (revised mass-M_K relation).")
    ap.add_argument("plx", type=float, help="parallax (mas)")
    ap.add_argument("e_plx", type=float, help="parallax error (mas)")
    ap.add_argument("ks", type=float, help="2MASS Ks apparent magnitude")
    ap.add_argument("e_ks", type=float, help="Ks error (mag)")
    ap.add_argument("-n", type=int, default=100_000, help="Monte Carlo samples (default 1e5)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-scatter", action="store_true", help="omit the intrinsic scatter (relation uncertainty only)")
    ap.add_argument("--samples", help="write the mass samples to this file")
    args = ap.parse_args()
    r = mass_posterior(args.plx, args.e_plx, args.ks, args.e_ks, n=args.n, seed=args.seed, scatter=not args.no_scatter)
    print(f"M_K   = {r['MK']:.3f} +/- {r['e_MK']:.3f}")
    print(f"Mass  = {r['mean']:.4f} +/- {r['std']:.4f} Msun   (mean +/- std; {100 * r['std'] / r['mean']:.2f}%)")
    print(f"median {r['median']:.4f}, 68% [{r['lo68']:.4f}, {r['hi68']:.4f}], 95% [{r['lo95']:.4f}, {r['hi95']:.4f}]")
    print(f"skewness {r['skewness']:+.3f}  (|skew| < ~0.2: mean +/- std is a fair summary)")
    if args.samples:
        np.savetxt(args.samples, r["samples"], fmt="%.6g", header="mass_Msun")


if __name__ == "__main__":
    main()
