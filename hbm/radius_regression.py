"""Regression check: with the radius data switched off, the joint model (hbm/radius.py) has exactly the log density of
the mass-only model (hbm/model.py), at identical parameter values. Also checks that the radius terms only ADD to it.

Usage: .venv-hbm/bin/python -m hbm.radius_regression        (writes hbm/results/radius/regression.json)
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import json, warnings
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from numpyro.infer.util import log_density

warnings.filterwarnings("ignore")
jax.config.update("jax_enable_x64", True)
from hbm.data import load_csv
from hbm import model as M
from hbm import radius as RM

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hbm" / "results" / "radius"
OUT.mkdir(parents=True, exist_ok=True)


def main(n_points=20, seed=0):
    d, df = load_csv(str(ROOT / "hbm" / "data" / "input_final_kcontfixed.csv"))
    cfg = M.ModelConfig(relation="bern", bern_degree=7)
    basis = M._basis(cfg)
    rcfg = RM.RadiusConfig()
    gbasis = RM.gbasis_of(rcfg)
    rd, S, A = RM.prepare_radius(df, rcfg)
    dj = {k: jnp.asarray(v) for k, v in d.items()}
    rdj = {k: jnp.asarray(v) for k, v in rd.items()}
    init = M.init_values(d, cfg, basis)
    rinit = RM.init_values_radius(rd, rcfg, gbasis)
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_points):
        # random parameter values around the starting point (plus u_plx, z_A, ... drawn from N(0,1))
        p = {}
        for k, v in init.items():
            v = np.asarray(v, float)
            scale = {"MK_A": 0.02, "dK_true": 0.02, "sigma0": 0.005, "tau_gaia": 0.005, "c_ref": 0.01,
                     "u_inc": 0.3}.get(k, 1.0)
            if k == "sigma0":
                p[k] = jnp.asarray(np.abs(v + scale * rng.standard_normal(v.shape)))
            elif k == "tau_gaia":
                p[k] = jnp.asarray(np.abs(v + scale * rng.standard_normal(v.shape)))
            elif k in ("u_plx", "z_A", "z_B"):
                p[k] = jnp.asarray(rng.standard_normal(v.shape))
            else:
                p[k] = jnp.asarray(v + scale * rng.standard_normal(v.shape))
        lp_mass, _ = log_density(M.model, (dj, cfg, basis), {}, p)
        lp_off, _ = log_density(RM.joint_model, (dj, rdj, cfg, RM.RadiusConfig(enabled=False), basis, gbasis), {}, p)
        lp_none, _ = log_density(RM.joint_model, (dj, None, cfg, rcfg, basis, gbasis), {}, p)
        pr = dict(p)
        pr.update({k: jnp.asarray(v) for k, v in rinit.items()})
        lp_on, tr = log_density(RM.joint_model, (dj, rdj, cfg, rcfg, basis, gbasis), {}, pr)
        # the mass-model sites inside the joint trace (radius on) must carry exactly the mass-only log probability
        _, trm = log_density(M.model, (dj, cfg, basis), {}, p)
        site_lp = lambda site: float(jnp.sum(site["fn"].log_prob(site["value"])))
        lp_on_masspart = sum(site_lp(tr[k]) for k in trm if trm[k]["type"] == "sample")
        lp_on_radiuspart = sum(site_lp(tr[k]) for k in tr if tr[k]["type"] == "sample" and k not in trm)
        rows.append(dict(lp_mass=float(lp_mass), lp_joint_disabled=float(lp_off), lp_joint_no_data=float(lp_none),
                         lp_joint_radius_on=float(lp_on), lp_joint_on_mass_sites=lp_on_masspart,
                         lp_joint_on_radius_sites=lp_on_radiuspart))
    diffs = np.array([[r["lp_joint_disabled"] - r["lp_mass"], r["lp_joint_no_data"] - r["lp_mass"],
                       r["lp_joint_on_mass_sites"] - r["lp_mass"],
                       r["lp_joint_radius_on"] - r["lp_joint_on_mass_sites"] - r["lp_joint_on_radius_sites"]]
                      for r in rows])
    res = dict(n_points=n_points, max_abs_diff_disabled=float(np.abs(diffs[:, 0]).max()),
               max_abs_diff_no_data=float(np.abs(diffs[:, 1]).max()),
               max_abs_diff_mass_sites_with_radius_on=float(np.abs(diffs[:, 2]).max()),
               max_abs_closure_radius_on=float(np.abs(diffs[:, 3]).max()),
               lp_mass_range=[float(min(r["lp_mass"] for r in rows)), float(max(r["lp_mass"] for r in rows))],
               rows=rows, precision="float64")
    json.dump(res, open(OUT / "regression.json", "w"), indent=1)
    print("max |lp_joint(radius off) - lp_mass| =", res["max_abs_diff_disabled"],
          "; max |lp_joint(no radius data) - lp_mass| =", res["max_abs_diff_no_data"],
          "; mass sites with radius on:", res["max_abs_diff_mass_sites_with_radius_on"],
          "; closure:", res["max_abs_closure_radius_on"], "; lp_mass range", res["lp_mass_range"])


if __name__ == "__main__":
    main()
