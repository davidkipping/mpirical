"""One fit for the LOO study, plus the integrated log likelihood of the binaries it is scored on.

Usage: PYTHONPATH=. .venv-hbm/bin/python -m hbm.loo.fit_job <dataset> <model> <split> [--warmup 2000 --samples 2000]
  dataset: real | sim_quintic | sim_steep | sim_flat
  model:   poly3..poly7 | bern5..bern9   (Mann's method, poly5_rej, is derived from the poly5 fits)
  split:   full   (fit all binaries; score all of them -> input for PSIS-LOO)
           foldK  (fit without fold K of hbm.loo.common.folds; score the left-out binaries)
           dropJ  (fit without binary J; score it: the exact LOO refit for a high-k binary)
Writes hbm/results/loo/fits/<dataset>/<model>__<split>.npz and .json.
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import argparse, json, time
import numpy as np

from hbm.loo.common import (OUT, FINE, suite, load_dataset, subset, folds, global_draws, relation_on_grid,
                            monotone_mask, integrated_loglik)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("model"); ap.add_argument("split")
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--nmc", type=int, default=32768)
    a = ap.parse_args()
    from hbm.model import fit
    from numpyro.diagnostics import summary as nsum
    cfg = suite()[a.model]
    d, df = load_dataset(a.dataset)
    N = len(df)
    if a.split == "full":
        train, test = np.arange(N), np.arange(N)
    elif a.split.startswith("fold"):
        lab = folds(d)
        k = int(a.split[4:])
        train, test = np.where(lab != k)[0], np.where(lab == k)[0]
    elif a.split.startswith("drop"):
        j = int(a.split[4:])
        train, test = np.setdiff1d(np.arange(N), [j]), np.array([j])
    else:
        raise ValueError(a.split)
    od = OUT / "fits" / a.dataset
    od.mkdir(parents=True, exist_ok=True)
    pre = od / f"{a.model}__{a.split}_draws.npz"          # draws saved first, so a failed likelihood step needs no refit
    if pre.exists():
        z = dict(np.load(pre, allow_pickle=True))
        g = {k[2:]: v for k, v in z.items() if k.startswith("g_")}
        stats = json.loads(str(z["stats"]))
    else:
        t0 = time.time()
        mcmc, basis = fit(subset(d, train), cfg, num_warmup=a.warmup, num_samples=a.samples, num_chains=a.chains,
                          seed=1)
        mins = (time.time() - t0) / 60
        smp = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
        gs = mcmc.get_samples(group_by_chain=True)
        keys = [k for k in ("b0", "b_hi", "c_ref", "u_inc", "sigma0", "tau_gaia", "p_out") if k in gs]
        sm = nsum({k: gs[k] for k in keys})
        stats = dict(dataset=a.dataset, model=a.model, split=a.split, n_train=int(len(train)),
                     test=test.tolist(), minutes=mins,
                     rhat_max=float(max(np.max(v["r_hat"]) for v in sm.values())),
                     neff_min=float(min(np.min(v["n_eff"]) for v in sm.values())),
                     divergences=int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
                     warmup=a.warmup, samples=a.samples, chains=a.chains, nmc=a.nmc)
        g = global_draws(smp, cfg)
        np.savez_compressed(pre, stats=json.dumps(stats), **{f"g_{k}": v for k, v in g.items()})
    t1 = time.time()
    # chunk = 2 draws keeps memory near 0.5 GB with 32768 points x 70 binaries (16 swapped the machine)
    ll, se = integrated_loglik(subset(d, test), cfg, g, M=a.nmc, return_se=True, chunk=2 if len(test) > 20 else 8)
    stats["loglik_minutes"] = (time.time() - t1) / 60
    stats["mc_se_max"] = float(se.max())
    stats["mc_se_q99"] = float(np.quantile(se, 0.99))
    mono = monotone_mask(g, cfg)
    stats["frac_monotone_4_11.1"] = float(mono.mean())
    extra = {}
    if a.split == "full":
        extra["log10M"] = relation_on_grid(g, cfg, FINE).astype(np.float32)
        extra["mk"] = FINE
    np.savez_compressed(od / f"{a.model}__{a.split}.npz", loglik=ll, mc_se=se.astype(np.float32), test=test,
                        monotone=mono, chain=np.repeat(np.arange(stats["chains"]), stats["samples"]),
                        **{f"g_{k}": v for k, v in g.items()}, **extra)
    json.dump(stats, open(od / f"{a.model}__{a.split}.json", "w"), indent=1)
    pre.unlink()
    print(a.dataset, a.model, a.split, f"fit {stats['minutes']:.1f} min, rhat {stats['rhat_max']:.3f}, "
          f"div {stats['divergences']}, loglik {stats['loglik_minutes']:.1f} min, MC se max {stats['mc_se_max']:.3f}",
          flush=True)

if __name__ == "__main__":
    main()
