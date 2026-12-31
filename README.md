# M-dwarf mass, radius and density from M_K (Gaia DR4 recalibration)

A joint hierarchical Bayesian recalibration of the Mann et al. (2019) mass–M_K relation
using Gaia DR4 parallaxes, orbits and mass ratios, extended to radius and mean density.

| Folder | Contents |
|---|---|
| `scripts/` | Numbered data-assembly steps (cross-matches, vetting, ΔK, orbit inputs, radius samples) |
| `hbm/` | The hierarchical model (NumPyro): mass relation, joint mass–radius model, LOO; see `hbm/README.md` |
| `iso/` | Comparison against MIST and Dartmouth isochrone fits; see `iso/README.md` |
| `tools/mkmass/`, `tools/mkstar/` | Stand-alone tools: parallax + Ks → mass (mkmass), or mass, radius, density, log g (mkstar) |
| `paper/` | Draft paper (`mass_mk_dr4.tex`) and figure scripts |
| `plans/` | Scope documents and reports for each stage |
| `data/curated/` | Curated tables built by the scripts |
| `env/` | Pinned package versions |

Not in the repository (too large, or third-party and re-downloadable): `data/raw/`, the
isochrone grids in `iso/grids/`, the virtual environments, and the full posterior draw files
(`*_draws.npz`, per-fit cross-validation and isochrone samples, orbit posteriors). The run
scripts regenerate them.

Run model scripts as modules from the repository root, e.g. `python -m hbm.run_radius`.
