"""Command line: mpirical PLX PLX_ERR KS KS_ERR   or   mpirical --table in.csv out.csv"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from . import __version__
from .core import LIMITS, OutOfRangeError, estimate
from .table import estimate_table


def _n_samples(x):
    try:
        n = int(x)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {x!r}") from None
    if n < 100:
        raise argparse.ArgumentTypeError(f"must be at least 100 (got {n})")
    return n


def _seed(x):
    try:
        n = int(x)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {x!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more (got {n})")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="mpirical",
        description="Mass, radius, mean density and log g of an M dwarf from its parallax and 2MASS Ks.",
        epilog=LIMITS, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("values", nargs="*", type=float, metavar="X",
                    help="PARALLAX PARALLAX_ERR (mas) KS KS_ERR (mag)")
    ap.add_argument("--table", nargs=2, metavar=("IN.csv", "OUT.csv"),
                    help="many stars: columns parallax, parallax_err, ks, ks_err")
    ap.add_argument("-n", "--samples", type=_n_samples, default=100_000, help="Monte Carlo samples (default 100000)")
    ap.add_argument("--seed", type=_seed, default=None, help="random seed")
    ap.add_argument("--save-samples", metavar="FILE", help="write the samples of one star to a CSV file")
    ap.add_argument("--rhodist", action="store_true",
                    help="also give the three parameters (loc, scale, shape) of a skew-normal fitted to "
                         "log10(density / kg m^-3), for use as a prior; with --table, as extra columns")
    ap.add_argument("--limits", action="store_true", help="print the permitted range and exit")
    ap.add_argument("--version", action="version", version=f"mpirical {__version__}")
    a = ap.parse_args(argv)
    if a.limits:
        print(LIMITS)
        return 0
    if a.table:
        try:
            n_bad = estimate_table(*a.table, n_samples=a.samples, seed=0 if a.seed is None else a.seed,
                                   rhodist=a.rhodist)
        except (OSError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"wrote {a.table[1]}; {n_bad} star(s) refused (see the 'status' column)")
        return 0
    if len(a.values) != 4:
        ap.error("give four numbers: PARALLAX PARALLAX_ERR KS KS_ERR (or use --table)")
    try:
        r = estimate(*a.values, n_samples=a.samples, seed=a.seed, rhodist=a.rhodist)
    except OutOfRangeError as e:
        print(f"refused: {e}\n\n{LIMITS}", file=sys.stderr)
        return 2
    print(r)
    if a.save_samples:
        S = r.samples
        try:
            np.savetxt(a.save_samples, np.column_stack([S[k] for k in ("mk", "mass", "radius", "density", "logg",
                                                                  "log10_density_si")]), delimiter=",",
                       header="M_K,mass_Msun,radius_Rsun,density_solar,logg_cgs,log10_density_kgm3", comments="")
        except OSError as e:
            print(f"error: could not write samples: {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
