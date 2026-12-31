"""Many stars at once, from a CSV table."""
from __future__ import annotations

import csv

from .core import OutOfRangeError, estimate

INPUT_COLUMNS = ("parallax", "parallax_err", "ks", "ks_err")
QUANTITIES = ("mass", "radius", "density", "density_cgs", "logg")


def estimate_table(infile, outfile, n_samples=100_000, seed=0):
    """Read a CSV with columns parallax, parallax_err, ks, ks_err (any other columns, e.g. a name, are copied
    through) and write one output row per star: for mass, radius, density, density_cgs and logg the median and the
    central 68% interval (<q>, <q>_lo68, <q>_hi68). The column 'status' is 'ok', or the reason the star was
    refused, in which case its results are left empty. Returns the number of stars that were refused."""
    with open(infile, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{infile} has no rows")
    missing = [c for c in INPUT_COLUMNS if c not in rows[0]]
    if missing:
        raise ValueError(f"{infile} is missing column(s) {missing}; need {list(INPUT_COLUMNS)}")
    extra = [c for c in rows[0] if c not in INPUT_COLUMNS]
    out_cols = extra + list(INPUT_COLUMNS) + ["mk", "status"] + \
        [f"{q}{s}" for q in QUANTITIES for s in ("", "_lo68", "_hi68")]
    n_bad = 0
    with open(outfile, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out_cols)
        w.writeheader()
        for i, row in enumerate(rows):
            o = {c: row[c] for c in extra + list(INPUT_COLUMNS)}
            try:
                vals = [float(row[c]) for c in INPUT_COLUMNS]
                r = estimate(*vals, n_samples=n_samples, seed=None if seed is None else seed + i)
            except (OutOfRangeError, ValueError) as e:
                n_bad += 1
                o["status"] = f"refused: {e}"
            else:
                o["status"] = "ok"
                o["mk"] = f"{r.mk.median:.4f}"
                for q in QUANTITIES:
                    s = getattr(r, q)
                    o[q], o[f"{q}_lo68"], o[f"{q}_hi68"] = (f"{v:.6g}" for v in (s.median, s.lo68, s.hi68))
            w.writerow(o)
    return n_bad
