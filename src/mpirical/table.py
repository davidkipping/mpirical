"""Many stars at once, from a CSV table."""
from __future__ import annotations

import csv

from .core import OutOfRangeError, _load_draws, check_seed, estimate

INPUT_COLUMNS = ("parallax", "parallax_err", "ks", "ks_err")
QUANTITIES = ("mass", "radius", "density", "density_cgs", "logg")


OUTPUT_COLUMNS = ["mk", "status"] + [f"{q}{s}" for q in QUANTITIES for s in ("", "_lo68", "_hi68")]
# with rhodist=True: skew-normal in log10(density / kg m^-3) (see mpirical.Result.rhodist)
RHODIST_COLUMNS = ["log10rho_si_loc", "log10rho_si_scale", "log10rho_si_shape", "log10rho_si_fit_error"]


def estimate_table(infile, outfile, n_samples=100_000, seed=0, rhodist=False):
    """Read a CSV with columns parallax, parallax_err, ks, ks_err (any other columns, e.g. a name, are copied
    through) and write one output row per star: for mass, radius, density, density_cgs and logg the median and the
    central 68% interval (<q>, <q>_lo68, <q>_hi68). The column 'status' is 'ok', or the reason the star was
    refused, in which case its results are left empty. Returns the number of stars that were refused.
    rhodist=True adds the skew-normal in log10(density / kg m^-3): columns log10rho_si_loc, _scale, _shape and
    _fit_error (dex).
    An input column whose name clashes with an output column (e.g. a literature 'mass') is kept, renamed
    'input_<name>'. A row with a missing or non-numeric input value is refused, not fatal."""
    if isinstance(n_samples, bool) or int(n_samples) != n_samples or n_samples < 100:
        raise ValueError(f"n_samples must be a whole number of at least 100 (got {n_samples!r})")
    seed = check_seed(seed)
    # utf-8-sig: accepts files saved by Excel as "CSV UTF-8" (byte-order mark); skipinitialspace: "a, b, c" headers
    with open(infile, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, skipinitialspace=True)
        reader.fieldnames = [f.strip() for f in (reader.fieldnames or [])]
        fields = list(reader.fieldnames)
        rows = list(reader)
    if not rows:
        raise ValueError(f"{infile} has no rows")
    dup = sorted({c for c in fields if fields.count(c) > 1})
    if dup:
        raise ValueError(f"{infile} repeats column name(s) {dup}; every column needs a distinct name")
    missing = [c for c in INPUT_COLUMNS if c not in fields]
    if missing:
        raise ValueError(f"{infile} is missing column(s) {missing}; need {list(INPUT_COLUMNS)}")
    extra = [c for c in fields if c not in INPUT_COLUMNS]
    outputs = OUTPUT_COLUMNS + (RHODIST_COLUMNS if rhodist else [])
    rename = {c: (f"input_{c}" if c in outputs else c) for c in extra}
    taken = set(INPUT_COLUMNS) | set(outputs)
    for c, new in rename.items():
        if new in taken or list(rename.values()).count(new) > 1:
            raise ValueError(f"cannot copy input column {c!r}: its name clashes with another column")
    out_cols = [rename[c] for c in extra] + list(INPUT_COLUMNS) + outputs
    _load_draws()                            # a broken installation fails here, before the output is written
    n_bad = 0
    with open(outfile, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=out_cols)
        w.writeheader()
        for i, row in enumerate(rows):
            o = {rename[c]: row.get(c) for c in extra}
            o.update({c: row.get(c) for c in INPUT_COLUMNS})
            try:
                vals = []
                for c in INPUT_COLUMNS:
                    v = row.get(c)
                    if v is None or not str(v).strip():
                        raise OutOfRangeError(f"missing value for {c}")
                    try:
                        vals.append(float(v))
                    except ValueError:
                        raise OutOfRangeError(f"{c} = {v!r} is not a number") from None
                r = estimate(*vals, n_samples=n_samples, seed=None if seed is None else seed + i,
                             rhodist=rhodist)
            except OutOfRangeError as e:            # only a refused star; any other error is a real failure
                n_bad += 1
                o["status"] = f"refused: {e}"
            else:
                o["status"] = "ok"
                o["mk"] = f"{r.mk.median:.4f}"
                for q in QUANTITIES:
                    s = getattr(r, q)
                    o[q], o[f"{q}_lo68"], o[f"{q}_hi68"] = (f"{v:.6g}" for v in (s.median, s.lo68, s.hi68))
                if rhodist:
                    sn = r.rhodist
                    for c, v in zip(RHODIST_COLUMNS, (sn.loc, sn.scale, sn.shape, sn.fit_error)):
                        o[c] = f"{v:.6g}"
            w.writerow(o)
    return n_bad
