"""Dartmouth (DSEP; Dotter et al. 2008, 2012 isochrone release) grid in the form used by the `isochrones` package (v2).

isochrones 2.x ships only MIST; its Dartmouth support (v1.x) was removed upstream. This module rebuilds a DSEP
grid that plugs into the same machinery: a pandas DataFrame indexed by (log10 age [yr], [Fe/H], eep) and the
package's own interpolator, isochrones.interp.DFInterpolator, the class the MIST grid uses.

Source files: rcweb.dartmouth.edu/stellar/isochrones/UBVRIJHKsKp.tgz (Bessell UBVRI + 2MASS JHKs, Vega), the
[alpha/Fe] = 0, standard-helium files, ages 1-15 Gyr. Photometry is DSEP's own (PHOENIX-based colours for cool
dwarfs), so the Ks magnitude is read from the grid; no MIST bolometric corrections are used.

Choices (documented in iso/README.md):
  * The "EEP" column of the DSEP isochrone files is a point index that is NOT aligned across ages on the lower
    main sequence (the lowest-mass point at 1 Gyr is EEP 2, at 5 Gyr EEP 8, both ~0.1 Msun), so interpolating at
    fixed file-EEP between ages would mix different masses. Each isochrone is therefore re-sampled on a uniform
    mass axis (0.0800-0.8500 Msun, step 0.0025, linear in log mass), and "eep" here is the index of that axis.
    This is how isochrones v1 treated DSEP (interpolation in mass). It is valid on the main sequence, which is all
    that M and late-K dwarfs occupy for ages 1-13 Gyr. Points beyond each isochrone's mass range are left empty
    (NaN), so the fit cannot leave the grid.
  * [Fe/H] of each file: the header value (initial [Fe/H] on the GS98 scale; 0.07, 0.21, 0.36, 0.56 for the
    files named p00, p02, p03, p05), not the nominal label. M dwarfs do not change their surface composition, so
    the initial value is the one to compare with a spectroscopic [Fe/H].
  * radius from mass and log g; log g_sun = 4.438.
"""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

GRID_DIR = Path(os.environ.get("ISOCHRONES", Path(__file__).resolve().parent / "grids")) / "dsep"
RAW = GRID_DIR / "isochrones" / "UBVRIJHKsKp"
H5 = GRID_DIR / "dsep_masssampled.h5"
MASS_AXIS = np.round(np.arange(0.08, 0.85001, 0.0025), 4)
DM = 0.0025
LOGG_SUN = 4.438
COLS = ["EEP", "M", "logTeff", "logg", "logL", "U", "B", "V", "R", "I", "J", "H", "Ks", "Kp", "D51"]


def parse_file(path):
    txt = open(path).read().splitlines()
    feh = float(txt[3].split()[5])
    out, age = [], None
    for ln in txt:
        if ln.startswith("#AGE"):
            age = float(re.search(r"AGE=\s*([\d.]+)", ln).group(1))
            continue
        if ln.startswith("#") or not ln.strip():
            continue
        v = [float(x) for x in ln.split()]
        out.append([age, feh] + v)
    return pd.DataFrame(out, columns=["age_gyr", "feh"] + COLS)


def build():
    files = sorted(f for f in glob.glob(str(RAW / "feh*afep0.UBVRIJHKsKp")))
    rows = []
    for f in files:
        D = parse_file(f)
        for (age, feh), g in D.groupby(["age_gyr", "feh"]):
            g = g.sort_values("M")
            # lower main sequence only: stop at the first point where luminosity stops rising with mass, and at 0.9
            ok = g.M.to_numpy() <= 0.9
            L = g.logL.to_numpy()
            stop = np.where(np.diff(L) <= 0)[0]
            if len(stop):
                ok[stop[0] + 1:] = False
            g = g[ok]
            lm = np.log(g.M.to_numpy())
            lmg = np.log(MASS_AXIS)
            inside = (lmg >= lm.min()) & (lmg <= lm.max())
            interp = lambda c: np.where(inside, np.interp(lmg, lm, g[c].to_numpy()), np.nan)
            logTeff, logg, logL, Ks = interp("logTeff"), interp("logg"), interp("logL"), interp("Ks")
            M = np.where(inside, MASS_AXIS, np.nan)
            R = np.sqrt(M / 10 ** (logg - LOGG_SUN))
            for i in range(len(MASS_AXIS)):
                rows.append((np.log10(age * 1e9), feh, float(i), M[i], M[i], R[i], 10 ** logTeff[i], logg[i],
                             logL[i], feh, Ks[i], DM))
    df = pd.DataFrame(rows, columns=["age", "feh_grid", "eep", "mass", "initial_mass", "radius", "Teff", "logg",
                                     "logL", "feh", "Ks_abs", "dm_deep"])
    df["density"] = df.mass * 1.98847e33 / (4 / 3 * np.pi * (df.radius * 6.957e10) ** 3)
    df = df.set_index(["age", "feh_grid", "eep"]).sort_index()
    df.to_hdf(H5, "df")
    return df


def load():
    return pd.read_hdf(H5, "df") if H5.exists() else build()


def interpolator():
    from isochrones.interp import DFInterpolator
    return DFInterpolator(load())




# ------------------------------------------------------------------------------------------------------- MIST
MIST_H5 = Path(os.environ.get("ISOCHRONES", Path(__file__).resolve().parent / "grids")) / "mist" / "mist_masssampled.h5"


def build_mist():
    """MIST v1.2 (vvcrit 0.4) isochrones, as loaded by the isochrones package (its EEP grid), re-sampled on the same
    mass axis as DSEP. Why: in the package's native EEP grid, cells near the low-mass edge are empty whenever any
    of their 8 corners is, which leaves holes for M < 0.26 Msun at log age > 9.4 and [Fe/H] >= 0 (the lowest EEP of
    an isochrone shifts with age and [Fe/H]); a fit is then pushed to young ages. On a mass axis the edge is the
    true lower mass limit of the grid (0.1 Msun). Ks comes from the package's MIST bolometric-correction table
    (UBVRIplus, 2MASS Ks), evaluated at each point's Teff, log g and surface [Fe/H] with A_V = 0, exactly as the
    package does: M_Ks = Mbol - BC_Ks. Pre-main-sequence points (phase -1) are kept, so very young/low-mass
    configurations remain available within the 1 Gyr age floor."""
    from isochrones import get_ichrone
    ic = get_ichrone("mist", bands=["K"])
    df = ic.model_grid.df
    bc = ic.bc_grid.interp
    ages = [a for a in df.index.levels[0] if 8.94 < a < 10.16]
    fehs = [f for f in df.index.levels[1] if -2.01 < f < 0.51]
    lmg = np.log(MASS_AXIS)
    rows = []
    for a in ages:
        for f in fehs:
            try:
                g = df.xs((a, f), level=(0, 1))
            except KeyError:
                continue
            g = g[(g.mass <= 0.9) & (g.phase <= 0)].sort_values("initial_mass")
            # keep the monotone (in initial mass) lower main sequence
            g = g[np.r_[True, np.diff(g.initial_mass.to_numpy()) > 0]]
            if len(g) < 5:
                continue
            lm = np.log(g.initial_mass.to_numpy())
            inside = (lmg >= lm.min()) & (lmg <= lm.max())
            ip = lambda c, log=False: np.where(inside, np.exp(np.interp(lmg, lm, np.log(g[c].to_numpy()))) if log
                                               else np.interp(lmg, lm, g[c].to_numpy()), np.nan)
            mass, radius, Teff = ip("mass", True), ip("radius", True), ip("Teff", True)
            logg, logL, fs, Mbol = ip("logg"), ip("logL"), ip("feh"), ip("Mbol")
            n = len(MASS_AXIS)
            BC = bc([Teff, logg, fs, np.zeros(n)], ["K"])[:, 0]
            for i in range(n):
                rows.append((a, f, float(i), mass[i], np.where(inside, MASS_AXIS, np.nan)[i], radius[i], Teff[i],
                             logg[i], logL[i], fs[i], Mbol[i] - BC[i], DM))
    out = pd.DataFrame(rows, columns=["age", "feh_grid", "eep", "mass", "initial_mass", "radius", "Teff", "logg",
                                      "logL", "feh", "Ks_abs", "dm_deep"])
    out["density"] = out.mass * 1.98847e33 / (4 / 3 * np.pi * (out.radius * 6.957e10) ** 3)
    out = out.set_index(["age", "feh_grid", "eep"]).sort_index()
    out.to_hdf(MIST_H5, "df")
    return out


def load_grid(name):
    if name == "dsep":
        return load()
    return pd.read_hdf(MIST_H5, "df") if MIST_H5.exists() else build_mist()


if __name__ == "__main__":
    for nm, fn in (("dsep", build), ("mist", build_mist)):
        df = fn()
        print(nm, df.shape, list(df.index.levels[1]))
        print(df.dropna().groupby(level=1).Ks_abs.max().round(2).to_dict())
