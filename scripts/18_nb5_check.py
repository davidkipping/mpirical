"""Supplementary 5-arcsec neighbour check (DR4 itself, via HEALPix source_id ranges; scripts/gaia_neighbours.py) for
the stars that matter most: gold singles and members of clean wide pairs. Slow on the current archive (~1 s per sky
pixel), so it is a separate, resumable step. Output: data/curated/nb5_check.csv (one row per star: number of DR4
sources within 5" brighter than G_star + 5, closest separation)."""
import subprocess, numpy as np, pandas as pd
R = "./"; C = R + "data/raw/gaia_pool/"
G = pd.read_csv(R + "data/curated/gold_singles.csv"); W = pd.read_csv(R + "data/curated/wide_pairs_gk.csv")
V = pd.read_csv(R + "data/curated/star_vetting.csv", usecols=["source_id", "ra", "dec", "phot_g_mean_mag"])
ids = set(G.loc[G.tier == "gold", "source_id"]) | set(W.loc[W.clean, "source_id_1"]) | set(W.loc[W.clean, "source_id_2"])
P = V[V.source_id.isin(ids)]
P[["source_id", "ra", "dec"]].to_csv(C + "nb5_positions.csv", index=False)
subprocess.run(["./.venv-analysis/bin/python", R + "scripts/gaia_neighbours.py",
                C + "nb5_positions.csv", C + "nb5_neighbours.csv", "5"], check=True)
nb = pd.read_csv(C + "nb5_neighbours.csv").merge(P[["source_id", "phot_g_mean_mag"]], on="source_id")
br = nb[nb.nb_g < nb.phot_g_mean_mag + 5]
s = br.groupby("source_id").agg(n_nb5=("nb_source_id", "size"), nb5_min_sep=("nb_sep", "min"), nb5_brightest=("nb_g", "min"))
out = P[["source_id"]].merge(s, left_on="source_id", right_index=True, how="left"); out["n_nb5"] = out.n_nb5.fillna(0).astype(int)
out.to_csv(R + "data/curated/nb5_check.csv", index=False)
print("searched", len(out), "with neighbour(s) within 5\" and dG<5:", (out.n_nb5 > 0).sum())
