"""orbitize! v4.1 cross-check on Gl 54 (ground relative astrometry only).

Same data as the Octofitter fit (inputs/Gl_54/ground.csv), plain Gaussian errors on
separation and position angle, no extra noise, parallax prior N(DR4 value, error),
total-mass prior log-uniform on [0.05, 3] Msun. Sampler: parallel-tempered MCMC (ptemcee).
Run: .venv-orbit/bin/python -I plans/orbit_refits/orbitize_gl54.py
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from astropy.table import Table
import orbitize, orbitize.system, orbitize.priors, orbitize.sampler

HERE = Path(__file__).resolve().parent

def main():
    g = pd.read_csv(HERE / "inputs/Gl_54/ground.csv")
    meta = json.load(open(HERE / "inputs/Gl_54/meta.json"))
    t = Table(dict(epoch=g.epoch.values, object=np.ones(len(g), int), quant1=g.sep.values, quant1_err=g.e_sep.values,
                   quant2=g.pa.values, quant2_err=g.e_pa.values, quant12_corr=np.full(len(g), np.nan),
                   quant_type=np.array(["seppa"] * len(g)), instrument=np.array(["defsp"] * len(g))))
    sysm = orbitize.system.System(1, t, stellar_or_system_mass=meta["mann"]["Mtot"], plx=meta["plx_new"],
                                  mass_err=0.1, plx_err=meta["e_plx_new"], tau_ref_epoch=58849)
    lab = sysm.param_idx
    sysm.sys_priors[lab["mtot"]] = orbitize.priors.LogUniformPrior(0.05, 3.0)
    sysm.sys_priors[lab["sma1"]] = orbitize.priors.LogUniformPrior(0.05, 50.0)
    print("parameters:", sysm.labels)
    s = orbitize.sampler.MCMC(sysm, num_temps=20, num_walkers=100, num_threads=int(sys.argv[1]) if len(sys.argv) > 1 else 2)
    t0 = time.time()
    s.run_sampler(total_orbits=1_000_000, burn_steps=5000, thin=10)
    post = s.results.post
    df = pd.DataFrame(post, columns=sysm.labels)
    P = np.sqrt(df.sma1 ** 3 / df.mtot)
    df["P_yr"] = P
    df["a_mas"] = df.sma1 * df.plx
    df.to_csv(HERE / "posteriors/Gl_54_orbitize.csv", index=False)
    q = lambda v: np.percentile(v, [16, 50, 84]).round(5).tolist()
    out = {k: q(df[k]) for k in ["mtot", "P_yr", "ecc1", "a_mas", "plx", "inc1"]}
    out["seconds"] = time.time() - t0
    # simple convergence check: compare first and second half of the (thinned) chain of the T=1 walkers
    ch = s.chain[:, :, lab["mtot"]] if s.chain.ndim == 3 else None
    out["mtot_half_means"] = [float(np.mean(post[: len(post) // 2, lab["mtot"]])), float(np.mean(post[len(post) // 2:, lab["mtot"]]))]
    json.dump(out, open(HERE / "diagnostics/Gl_54_orbitize.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
