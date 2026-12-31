"""Small simulation study of monotone relations vs Mann's polynomial (prototype).

Usage: PYTHONPATH=. .venv-hbm/bin/python hbm/monotone/run_sim.py --models poly,bern5,bern7,isp3 --nseed 12 --workers 2
Simulated samples: hbm/simulate.py on the template hbm/data/input_final_kcontfixed.csv (71 systems), truth =
Mann+19 quintic with 2% per-star scatter. Fits: 2 chains x 600 warm-up + 600 draws, full model (totals + q,
tau_gaia). Output: hbm/monotone/results/sim_<model>.jsonl
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import argparse, json, time, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "hbm" / "monotone" / "results"
TEMPLATE = ROOT / "hbm" / "data" / "input_final_kcontfixed.csv"
GRID = np.round(np.arange(3.75, 11.26, 0.25), 3)
FINE = np.round(np.arange(3.75, 11.251, 0.05), 3)


def make_rel(name):
    from hbm.monotone.relations import Bernstein, ISplinePP
    return {"bern5": lambda: Bernstein(5, 4.0, 11.0),
            "bern7": lambda: Bernstein(7, 3.75, 11.25),
            "isp3": lambda: ISplinePP(3.5, 11.5, (5.5, 7.5, 9.5)),
            "isp2": lambda: ISplinePP(3.5, 11.5, (6.0, 8.5))}[name[:-2] if name.endswith("sp") else name]()


def monotone_stats(rel_fine):
    sl = np.diff(rel_fine, axis=1)
    ok = lambda a, b: (sl[:, (FINE[:-1] >= a - 1e-9) & (FINE[1:] <= b + 1e-9)] < 0).all(1)
    return {"mono_4_11": float(ok(4, 11).mean()), "mono_3.75_11.25": float(ok(3.75, 11.25).mean()),
            "mono_4.5_10.5": float(ok(4.5, 10.5).mean())}


def one(name, seed, nw, ns):
    warnings.filterwarnings("ignore")
    from hbm.simulate import load_template, simulate
    from hbm.data import prepare
    from hbm import model as HM, relation as R
    from hbm.monotone import model as MM
    t = load_template(TEMPLATE)
    s = simulate(t, seed)
    d, _ = prepare(s)
    cfg = HM.ModelConfig()
    t0 = time.time()
    if name in ("poly", "isp_orig"):
        c = HM.ModelConfig(relation="poly" if name == "poly" else "ispline")
        m, basis = HM.fit(d, c, num_warmup=nw, num_samples=ns, num_chains=2, seed=seed)
        o = HM.summarize(m, c, basis, mk=GRID)
        smp = {k: np.asarray(v) for k, v in m.get_samples().items()}
        rf = HM.relation_draws(smp, c, basis, FINE)
        rg = HM.relation_draws(smp, c, basis, GRID)
    elif name.startswith("polytrunc"):
        eps = 0.0 if name == "polytrunc_hard" else float(name.split("soft")[1])
        rel = MM.PolyTrunc(3.75, 11.25, eps)
        m = MM.fit(d, cfg, rel, num_warmup=nw, num_samples=ns, num_chains=2, seed=seed)
        c = HM.ModelConfig()
        o = HM.summarize(m, c, None, mk=GRID)
        o["divergences"] = int(np.asarray(m.get_extra_fields()["diverging"]).sum())
        smp = {k: np.asarray(v) for k, v in m.get_samples().items()}
        rf = HM.relation_draws(smp, c, None, FINE)
        rg = HM.relation_draws(smp, c, None, GRID)
    else:
        rel = make_rel(name)
        if name.endswith("sp"):
            rel.transform = "softplus"
        m = MM.fit(d, cfg, rel, num_warmup=nw, num_samples=ns, num_chains=2, seed=seed)
        o, smp = MM.summarize(m, rel, mk=GRID)
        rf = rel.f(FINE[None, :], smp["c_ref"][:, None], smp["delta"][:, None, :], xp=np)
        rg = rel.f(GRID[None, :], smp["c_ref"][:, None], smp["delta"][:, None, :], xp=np)
    o.update(monotone_stats(rf))
    if name == "poly":   # option (c) by rejection: keep only draws monotone on 3.75-11.25
        sl = np.diff(rf, axis=1)
        keep = (sl < 0).all(1)
        o["trunc_n_kept"] = int(keep.sum())
        if keep.sum() > 20:
            o["trunc_rel_mean"] = rg[keep].mean(0).tolist()
            o["trunc_rel_sd"] = rg[keep].std(0).tolist()
            o["trunc_rel_q2.5"] = np.percentile(rg[keep], 2.5, 0).tolist()
            o["trunc_rel_q97.5"] = np.percentile(rg[keep], 97.5, 0).tolist()
            o["trunc_rel_q16"] = np.percentile(rg[keep], 16, 0).tolist()
            o["trunc_rel_q84"] = np.percentile(rg[keep], 84, 0).tolist()
    o["min_slope_med"] = float(np.median(np.diff(rf, axis=1).max(1) / 0.05))
    o.update(name=name, seed=seed, secs=time.time() - t0, rel_true=R.mann19_log10M(GRID).tolist())
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="poly,bern5,bern7,isp3")
    ap.add_argument("--nseed", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--nw", type=int, default=600)
    ap.add_argument("--ns", type=int, default=600)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in range(a.seed0, a.seed0 + a.nseed):      # interleave models so partial results are balanced
        for n in a.models.split(","):
            f = OUT / f"sim_{n}.jsonl"
            done = {json.loads(l)["seed"] for l in open(f)} if f.exists() else set()
            if s not in done:
                jobs.append((n, s))
    print(len(jobs), "fits", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, n, s, a.nw, a.ns): (n, s) for n, s in jobs}
        for fu in as_completed(futs):
            n, s = futs[fu]
            try:
                o = fu.result()
            except Exception as e:
                print("FAILED", n, s, repr(e), flush=True); continue
            with open(OUT / f"sim_{n}.jsonl", "a") as fh:
                fh.write(json.dumps(o) + "\n")
            print(f"{n} seed {s}: div {o['divergences']} rhat {o['rhat_max']:.3f} {o['secs']:.0f}s "
                  f"t={time.time()-t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
