"""Extra single stars for the relation-versus-isochrone comparison (no truths needed).

Usage: .venv-hbm/bin/python -m iso.build_extra_stars
Writes iso/results/extra_stars.csv: up to 35 stars per 0.5-mag bin of M_K (4.0-10.5) from the vetted DR4 single
M dwarfs (data/curated/gold_singles.csv, tier "gold") that have a spectroscopic [Fe/H] (mostly Cifuentes et al.
2025) and are not already in the test table. They have no spectroscopic Teff in our files, so they are fitted in
iso-MK only (parallax, Ks, [Fe/H]). Selection is random within each bin with a fixed seed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PER_BIN = 35


def main():
    g = pd.read_csv(ROOT / "data" / "curated" / "gold_singles.csv", comment="#", low_memory=False)
    S = pd.read_csv(ROOT / "hbm" / "data" / "radius_singles.csv", comment="#")
    g = g[(g.tier == "gold") & g.feh.notna() & g.e_feh.notna() & ~g.source_id.isin(S.source_id)]
    g = g[(g.MKs >= 4.0) & (g.MKs <= 10.5) & (g.parallax / g.parallax_error > 20)]
    rng = np.random.default_rng(7)
    bins = np.arange(4.0, 10.51, 0.5)
    pick = []
    for lo in bins[:-1]:
        b = g[(g.MKs >= lo) & (g.MKs < lo + 0.5)]
        pick.append(b.iloc[rng.permutation(len(b))[:PER_BIN]])
    X = pd.concat(pick)
    out = pd.DataFrame(dict(star_id="DR4 " + X.source_id.astype(str), plx=X.parallax, e_plx=X.parallax_error,
                            Ks=X.ks_m, e_Ks=X.ks_msigcom, feh=X.feh, e_feh=X.e_feh, feh_source=X.feh_src,
                            Teff=np.nan, e_Teff=np.nan, MK_obs=X.MKs, kind="gold_single"))
    out.to_csv(ROOT / "iso" / "results" / "extra_stars.csv", index=False)
    print(len(out), "stars;", np.histogram(out.MK_obs, bins)[0])


if __name__ == "__main__":
    main()
