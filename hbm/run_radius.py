"""Real-data fits of the joint mass-radius-density model (hbm/radius.py).

Usage:  .venv-hbm/bin/python -m hbm.run_radius <run> [<run> ...] [--chains 4 --warmup 1500 --samples 1500]
        .venv-hbm/bin/python -m hbm.run_radius --list
Writes hbm/results/radius/<run>.json (summary) and <run>_draws.npz (global parameters, f and g on a grid, predicted
ln density mean per draw, pointwise integrated log likelihood of the type B/C stars for PSIS-LOO).

Mass side: the production configuration (relation="bern", degree 7, per-star scatter, target_accept 0.95) on
hbm/data/input_final_kcontfixed.csv. Radius side: see RUNS.
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import argparse, json, time, warnings
from dataclasses import replace, asdict
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
from hbm.data import load_csv
from hbm import model as M
from hbm import radius as RM

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hbm" / "results" / "radius"
OUT.mkdir(parents=True, exist_ok=True)
INPUT = ROOT / "hbm" / "data" / "input_final_kcontfixed.csv"

BASE = RM.RadiusConfig()
RUNS = {
    "baseline": BASE,
    "C_clean": replace(BASE, C_clean_only=True),
    "model_radii": replace(BASE, attach_model=True),
    "no_40EriC": replace(BASE, F_exclude=("40 Eri C",)),
    "40EriC_DR4mass": replace(BASE, F_mass_alt=("40 Eri C",)),
    "feh_g": replace(BASE, g_feh=True),
    "fbol_free": replace(BASE, fbol_scale=True),
    "no_F_masses": replace(BASE, F_masses=False),        # type F stars enter with their radii only (f-shift check)
    "no_EQPeg": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B")),
    "no_EQPeg_no_40EriC": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B", "40 Eri C")),
    "no_EQPeg_model_radii": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B"), attach_model=True),
    "no_EQPeg_40EriC_DR4mass": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B"), F_mass_alt=("40 Eri C",)),
    "teff_err_free": replace(BASE, teff_err_scale=True),
    "mass_only": replace(BASE, enabled=False),
    # adopted composition (user, 2026-12-31): no EQ Peg A/B, 40 Eri C at its Gaia DR4 mass, quoted Teff errors
    # (the default singles file, rebuilt 2026-12-31, has no Berger+06 diameters and no GJ 725B diameter)
    "rec": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B"), F_mass_alt=("40 Eri C",)),
    "rec_teff_err_free": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B"), F_mass_alt=("40 Eri C",),
                                 teff_err_scale=True),
    "rec_feh_g": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B"), F_mass_alt=("40 Eri C",), g_feh=True),
    "rec_model_radii": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B"), F_mass_alt=("40 Eri C",), attach_model=True),
    "rec_no725Btheta": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B"), F_mass_alt=("40 Eri C",),
                               singles_csv="hbm/data/radius_singles_no725Btheta.csv"),
    # both error-inflation terms free (user, 2026-12-31): Teff-error scale and interferometric jitter sigma_C
    "rec_jitter": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B"), F_mass_alt=("40 Eri C",), theta_jitter=True),
    "rec_teff_free_jitter": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B"), F_mass_alt=("40 Eri C",),
                                    teff_err_scale=True, theta_jitter=True),
    "rec_C_clean": replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B"), F_mass_alt=("40 Eri C",), C_clean_only=True),           # the mass model through this code path (same settings)
}
for n in (3, 4, 6, 7):
    RUNS[f"gdeg{n}"] = replace(BASE, g_degree=n)
for n in (3, 4, 6):
    RUNS[f"no_EQPeg_gdeg{n}"] = replace(BASE, F_exclude=("EQ Peg A", "EQ Peg B"), g_degree=n)

CFG = M.ModelConfig(relation="bern", bern_degree=7, scatter_mode="per_star")


def run(name, chains=4, warmup=1500, samples=1500, seed=1, out=OUT, target_accept=0.95, suffix="",
        drop_systems=(), drop_stars=()):
    """drop_systems: binary systems removed from the input; drop_stars: single stars removed (exact leave-one-out
    refits, iso/README.md). Both empty by default (the input as used in production)."""
    rcfg = RUNS[name]
    if drop_stars:
        rcfg = replace(rcfg, exclude_stars=tuple(rcfg.exclude_stars) + tuple(drop_stars))
    if drop_systems:
        import pandas as pd
        from hbm.data import prepare
        raw = pd.read_csv(INPUT, comment="#")
        missing = set(drop_systems) - set(raw.system)
        assert not missing, f"unknown systems {missing}"
        d, df = prepare(raw[~raw.system.isin(drop_systems)].reset_index(drop=True), base_dir=str(INPUT.parent))
    else:
        d, df = load_csv(str(INPUT))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rd, S, A = RM.prepare_radius(df, rcfg)
    t0 = time.time()
    mcmc, basis, gbasis = RM.fit_joint(d, rd if rcfg.enabled else None, CFG, rcfg, num_warmup=warmup,
                                       num_samples=samples, num_chains=chains, seed=seed,
                                       target_accept=target_accept)
    name = name + suffix
    mins = (time.time() - t0) / 60
    if not rcfg.enabled:
        s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
        o = M.summarize(mcmc, CFG, basis)
        o.update(run=name, minutes=mins, config=CFG.tag(), rconfig=rcfg.tag())
        f = M.relation_draws(s, CFG, basis, RM.MK_FINE)
        o["mk"] = RM.MK_FINE.tolist()
        o["f_mean"], o["f_sd"] = f.mean(0).tolist(), f.std(0).tolist()
        json.dump(o, open(out / f"{name}.json", "w"), indent=1)
        np.savez_compressed(out / f"{name}_draws.npz", mk=RM.MK_FINE, log10M=f.astype(np.float32),
                            **{k: v for k, v in s.items() if v.ndim == 1})
        print(name, "done", round(mins, 1), "min")
        return o
    o, s = RM.summarize_joint(mcmc, CFG, rcfg, basis, gbasis)
    o.update(run=name, minutes=mins, config=CFG.tag(), rconfig=rcfg.tag(), n_singles=len(S),
             drop_systems=list(drop_systems), drop_stars=list(drop_stars), systems=df.system.tolist(),
             n_B=int(S.useB.sum()), n_C=int(S.useC.sum()), n_massF=int(S.useM.sum()), n_attach=len(A),
             n_B_and_C=int((S.useB & S.useC).sum()), stars=S.star.tolist(), attach=A.system.tolist())
    # per-star diagnostics: posterior mean of the radius deviate implied by the data (y - mu) is not sampled;
    # report the standardised residual of each single star's measured ln R at posterior-mean parameters instead
    f = M.relation_draws(s, CFG, basis, RM.MK_FINE)
    g = RM.g_draws(s, gbasis, RM.MK_FINE)
    _, dens_draw, var_int = RM.density_prediction(s, CFG, rcfg, basis, gbasis, RM.MK_FINE)
    ll = RM.integrated_loglik_singles(rd, s, rcfg, gbasis)
    o["loo_scored"] = int(np.isfinite(ll[0]).sum())
    json.dump(o, open(out / f"{name}.json", "w"), indent=1)
    scal = {k: v for k, v in s.items() if v.ndim == 1}
    np.savez_compressed(out / f"{name}_draws.npz", mk=RM.MK_FINE, log10M=f.astype(np.float32),
                        log10R=g.astype(np.float32), lnrho_rel=dens_draw.astype(np.float32),
                        var_int=var_int.astype(np.float32), delta=s["delta"], delta_R=s["delta_R"],
                        ll_singles=ll.astype(np.float32), r_v_mk=s["r_v_mk"].astype(np.float32),
                        r_u_plx=s["r_u_plx"].astype(np.float32),
                        r_z=s["r_z"].astype(np.float32) if "r_z" in s else np.zeros(1),
                        z_A=s["z_A"].astype(np.float32), z_B=s["z_B"].astype(np.float32),
                        MK_A=s["MK_A"].astype(np.float32), dK_true=s["dK_true"].astype(np.float32), **scal)
    print(name, "done in", round(mins, 1), "min; sigma_R", round(o["sigma_R"]["mean"], 4), "rho",
          round(o["rho_MR"]["mean"], 3), "+-", round(o["rho_MR"]["sd"], 3), "dT", round(o.get("dT", {}).get("mean", 0), 1),
          "rhat", round(o["rhat_max"], 3), "neff", round(o["neff_min"]), "div", o["divergences"])
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--samples", type=int, default=1500)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--target-accept", type=float, default=0.95)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--drop-system", action="append", default=[], help="remove this binary system (repeatable)")
    ap.add_argument("--drop-star", action="append", default=[], help="remove this single star (repeatable)")
    ap.add_argument("--out", default=str(OUT), help="output directory (default hbm/results/radius)")
    a = ap.parse_args()
    if a.list:
        for k, v in RUNS.items():
            print(k, v.tag())
    for r in a.runs:
        run(r, a.chains, a.warmup, a.samples, target_accept=a.target_accept, suffix=a.suffix, out=a.out,
            drop_systems=tuple(a.drop_system), drop_stars=tuple(a.drop_star))
