"""Simulation study of the joint mass-radius model: recovery of g, sigma_R, rho_MR, dT; bias and coverage of the
predicted ln(density) of a new star; posterior width of rho_MR against the number of stars with mass AND radius.

Usage: .venv-hbm/bin/python -m hbm.run_radius_sims <set> [--procs 8]
  set = recovery  : true rho in {-0.5, 0, 0.5, 0.9}, 4 seeds each, real data layout (8 stars with M and R)
        nscan     : true rho in {0, 0.9}; N(M and R) in {2, 8, 20, 56}; 3 seeds each
Writes hbm/results/radius/sims_<set>.jsonl (one line per simulated data set).

Each simulated data set copies the real layout: the 70 binaries (hbm.simulate.simulate) and the radius stars of the
baseline configuration with their own error bars; truth f = Mann+19 quintic, g = Mann+15 quadratic R(M_K),
sigma_M = 3%, sigma_R = 2.5%, dT = -15 K. Fits: 1 chain, 1000 warmup + 1000 draws (cheap; the posterior summaries,
not the chains, are what is compared).
"""
import os
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import argparse, json, time, warnings
from pathlib import Path
from multiprocessing import Pool
import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hbm" / "results" / "radius"
MK_EVAL = np.array([5.0, 6.0, 7.0, 8.0, 9.0])


def jobs(name):
    J = []
    if name == "recovery":
        for rho in (-0.5, 0.0, 0.5, 0.9):
            for k in range(4):
                J.append(dict(rho=rho, seed=1000 + 10 * k + int(10 * (rho + 1)), n_extra_F=0, singles_masses=True,
                              NMR=8))
    elif name == "nscan":
        for rho in (0.0, 0.9):
            for NMR, extra, sm in ((2, 0, False), (8, 0, True), (20, 12, True), (56, 48, True)):
                for k in range(3):
                    J.append(dict(rho=rho, seed=5000 + 100 * NMR + 10 * k + int(10 * rho), n_extra_F=extra,
                                  singles_masses=sm, NMR=NMR))
    return J


def one(job):
    import warnings
    warnings.filterwarnings("ignore")
    from scipy.stats import norm
    from hbm.data import load_csv, prepare
    from hbm import model as M, radius as RM
    from hbm.simulate import simulate_joint, mann15_log10R
    from hbm import relation as R
    t0 = time.time()
    _, df = load_csv(str(ROOT / "hbm" / "data" / "input_final_kcontfixed.csv"))
    rcfg = RM.RadiusConfig()
    _, S, A = RM.prepare_radius(df, rcfg)
    tb = df.copy()
    sb, Ss, As, truth = simulate_joint(tb, S, A, job["seed"], rho=job["rho"], n_extra_F=job["n_extra_F"],
                                       singles_masses=job["singles_masses"])
    d, dfs = prepare(sb.drop(columns=[c for c in sb if c.startswith("true_")]))
    rd, _, _ = RM.prepare_radius(dfs, rcfg, singles=Ss, attach=As, preselected=True)
    cfg = M.ModelConfig(relation="bern", bern_degree=7)
    mcmc, basis, gbasis = RM.fit_joint(d, rd, cfg, rcfg, num_warmup=1000, num_samples=1000, num_chains=1,
                                       seed=job["seed"])
    o, s = RM.summarize_joint(mcmc, cfg, rcfg, basis, gbasis)
    res = dict(job=job, truth=truth, minutes=(time.time() - t0) / 60, divergences=o["divergences"],
               rhat_max=o["rhat_max"], neff_min=o["neff_min"])
    for k in ("sigma0", "sigma_R", "rho_MR", "dT", "sigma_rho_int"):
        res[k] = o[k]
    # g recovery on a grid
    mk = MK_EVAL
    g = RM.g_draws(s, gbasis, mk)
    gt = mann15_log10R(mk)
    res["g_err_over_sd"] = ((g.mean(0) - gt) / g.std(0)).tolist()
    res["g_err_pct"] = (100 * LN10 * (g.mean(0) - gt)).tolist()
    res["g_in68"] = ((np.percentile(g, 16, 0) <= gt) & (gt <= np.percentile(g, 84, 0))).tolist()
    # density of a new star at known M_K: predictive = mixture over draws of N(mean_s, var_s)
    _, mean_draw, var_int = RM.density_prediction(s, cfg, rcfg, basis, gbasis, mk)
    rng = np.random.default_rng(0)
    pred = mean_draw + np.sqrt(var_int) * rng.standard_normal(mean_draw.shape)
    tm = LN10 * (R.mann19_log10M(mk) - 3 * gt)
    ts = np.sqrt(truth["sigma_M"] ** 2 + 9 * truth["sigma_R"] ** 2
                 - 6 * truth["rho"] * truth["sigma_M"] * truth["sigma_R"])
    cov = {}
    for lev in (68, 95):
        lo, hi = np.percentile(pred, 50 - lev / 2, 0), np.percentile(pred, 50 + lev / 2, 0)
        cov[lev] = (norm.cdf((hi - tm) / ts) - norm.cdf((lo - tm) / ts)).tolist()   # true mass inside interval
    res["dens_true_mean"], res["dens_true_sd"] = tm.tolist(), float(ts)
    res["dens_pred_mean"], res["dens_pred_sd"] = pred.mean(0).tolist(), pred.std(0).tolist()
    res["dens_bias_over_truesd"] = ((pred.mean(0) - tm) / ts).tolist()
    res["dens_cov68"], res["dens_cov95"] = cov[68], cov[95]
    return res


LN10 = np.log(10.0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    J = jobs(a.set)
    fn = OUT / f"sims_{a.set}.jsonl"
    with Pool(a.procs) as p, open(fn, "w") as fh:
        for r in p.imap_unordered(one, J):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(r["job"], "rho %.2f+-%.2f sR %.4f dT %.1f (%.1f min)" % (
                r["rho_MR"]["mean"], r["rho_MR"]["sd"], r["sigma_R"]["mean"], r["dT"]["mean"], r["minutes"]),
                flush=True)
