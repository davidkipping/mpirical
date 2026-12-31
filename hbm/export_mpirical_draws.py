"""Export the posterior draws of a joint mass-radius fit (hbm/run_radius.py) for the M-pirical package.

Usage: .venv-hbm/bin/python -m hbm.export_mpirical_draws [run]   (default: the adopted run, ADOPTED below)
Writes src/mpirical/data/mpirical_draws.csv: one row per posterior draw with
  a0..a7     log10(M/Msun) = sum a_i (M_K - 7.5)^i        (degree-7 monotone relation f)
  r0..rN     log10(R/Rsun) = sum r_i (M_K - 7.5)^i        (monotone relation g, degree N from the run)
  sigma_M, sigma_R, rho_MR   per-star intrinsic scatter in ln M and ln R and their correlation
The power-series coefficients reproduce the Bernstein-form relations to < 1e-9 dex on 3.75-11.25 (checked here).
"""
import sys
import json
from pathlib import Path
import numpy as np

from hbm import relation as R

ROOT = Path(__file__).resolve().parents[1]


ADOPTED = "rec_teff_free_jitter_production_long"


def main(run=ADOPTED):
    z = np.load(ROOT / "hbm" / "results" / "radius" / f"{run}_draws.npz")
    o = json.load(open(ROOT / "hbm" / "results" / "radius" / f"{run}.json"))
    nf, ng = z["delta"].shape[1], z["delta_R"].shape[1]
    fb, gb = R.Bernstein(nf), R.Bernstein(ng)
    a = fb.to_a(z["c_ref"], z["delta"])
    r = gb.to_a(z["c_ref_R"], z["delta_R"])
    # check against the Bernstein form and against the stored relation grids
    mk = np.linspace(3.75, 11.25, 301)
    V = lambda n: (mk - R.ZP)[:, None] ** np.arange(n + 1)
    errf = np.abs(a @ V(nf).T - fb.f(mk[None, :], z["c_ref"][:, None], z["delta"][:, None, :], xp=np)).max()
    errg = np.abs(r @ V(ng).T - gb.f(mk[None, :], z["c_ref_R"][:, None], z["delta_R"][:, None, :], xp=np)).max()
    grid = z["mk"]
    errs = max(np.abs(a @ ((grid - R.ZP)[:, None] ** np.arange(nf + 1)).T - z["log10M"]).max(),
               np.abs(r @ ((grid - R.ZP)[:, None] ** np.arange(ng + 1)).T - z["log10R"]).max())
    assert max(errf, errg) < 1e-9 and errs < 1e-5, (errf, errg, errs)
    cols = [f"a{i}" for i in range(nf + 1)] + [f"r{i}" for i in range(ng + 1)] + ["sigma_M", "sigma_R", "rho_MR"]
    X = np.column_stack([a, r, z["sigma0"], z["sigma_R"], z["rho_MR"]])
    out = ROOT / "src" / "mpirical" / "data" / "mpirical_draws.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        fh.write(f"# Posterior draws of the joint mass-radius-M_K relations (run {run}; {len(X)} draws;"
                 f" R-hat max {o['rhat_max']:.3f}, divergences {o['divergences']}).\n"
                 "# log10(M/Msun) = sum a_i (M_K - 7.5)^i ; log10(R/Rsun) = sum r_i (M_K - 7.5)^i.\n"
                 "# sigma_M, sigma_R: per-star intrinsic scatter in ln M and ln R at fixed M_K; rho_MR their correlation.\n"
                 "# M-pirical accepts only 4.0 <= M_K <= 10.5 (src/mpirical/core.py). Built by hbm/export_mpirical_draws.py.\n")
        fh.write(",".join(cols) + "\n")
        np.savetxt(fh, X, delimiter=",", fmt="%.10g")
    print(out, X.shape, "max conversion error (dex):", errf, errg, errs)


if __name__ == "__main__":
    main(*sys.argv[1:])
