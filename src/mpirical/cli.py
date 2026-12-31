"""Command line: mpirical PLX PLX_ERR KS KS_ERR   or   mpirical --table in.csv out.csv"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from . import __version__
from .core import LIMITS, OutOfRangeError, estimate
from .table import estimate_table


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="mpirical",
        description="Mass, radius, mean density and log g of an M dwarf from its parallax and 2MASS Ks.",
        epilog=LIMITS, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("values", nargs="*", type=float, metavar="X",
                    help="PARALLAX PARALLAX_ERR (mas) KS KS_ERR (mag)")
    ap.add_argument("--table", nargs=2, metavar=("IN.csv", "OUT.csv"),
                    help="many stars: columns parallax, parallax_err, ks, ks_err")
    ap.add_argument("-n", "--samples", type=int, default=100_000, help="Monte Carlo samples (default 100000)")
    ap.add_argument("--seed", type=int, default=None, help="random seed")
    ap.add_argument("--save-samples", metavar="FILE", help="write the samples of one star to a CSV file")
    ap.add_argument("--limits", action="store_true", help="print the permitted range and exit")
    ap.add_argument("--version", action="version", version=f"M-pirical {__version__}")
    a = ap.parse_args(argv)
    if a.limits:
        print(LIMITS)
        return 0
    if a.table:
        n_bad = estimate_table(*a.table, n_samples=a.samples, seed=0 if a.seed is None else a.seed)
        print(f"wrote {a.table[1]}; {n_bad} star(s) refused (see the 'status' column)")
        return 0
    if len(a.values) != 4:
        ap.error("give four numbers: PARALLAX PARALLAX_ERR KS KS_ERR (or use --table)")
    try:
        r = estimate(*a.values, n_samples=a.samples, seed=a.seed)
    except OutOfRangeError as e:
        print(f"refused: {e}\n\n{LIMITS}", file=sys.stderr)
        return 2
    print(r)
    if a.save_samples:
        S = r.samples
        np.savetxt(a.save_samples, np.column_stack([S[k] for k in ("mk", "mass", "radius", "density", "logg")]),
                   delimiter=",", header="M_K,mass_Msun,radius_Rsun,density_solar,logg_cgs", comments="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
