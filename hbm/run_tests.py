"""Run the simulation tests. Results go to hbm/results/runs/<scenario>.jsonl (one line per fit).

Usage:  .venv-hbm/bin/python -m hbm.run_tests [--workers 9] [--only name1,name2] [--nrep 50]

Scenarios (see plans/hbm_simulation_report.md):
  full        per-star scatter, total + q data, free extra error on Gaia dK          (test 1, 2)
  totonly     per-star scatter, total masses only                                     (test 2)
  mann        Mann+19 style: scatter on total mass, total masses only                 (test 2)
  mann62_q    as full, but only the 62 Mann systems (19 with q)                       (test 2)
  ispline     as full, monotone I-spline relation                                     (alt. form)
  kc03_*      dK of the 8 Kcont systems shifted by -0.03 dK                          (test 3)
  kcflip_*    shifted by -(0.01 + 0.062 dK): the full sign-flip amplitude             (test 3)
  g3_*        Gaia dK true errors 3x the stated ones                                  (test 4)
  goff_*      Gaia dK biased by +0.05 mag                                             (test 4)
  bern, poly_final            monotone degree-7 Bernstein vs Mann quintic, template input_final_kcontfixed.csv
  {bern,poly}_steep/_flat     same, with a non-quintic truth: faint end steeper / flatter than Mann's
                              (hbm.simulate.faint_end_truth, c = +0.025 / -0.0167)
  These "final" scenarios report the relation on M_K = 3.75..11.25 and, for poly, also the posterior after
  rejecting draws that are not decreasing on 3.75-11.25 (Mann+19's constraint): keys trunc_rel_*.
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "hbm" / "results" / "runs"
TEMPLATE = ROOT / "hbm" / "data" / "input_provisional.csv"
TEMPLATE_FINAL = ROOT / "hbm" / "data" / "input_final_kcontfixed.csv"
GRID_WIDE = np.round(np.arange(3.75, 11.26, 0.25), 3)
BERN = dict(relation="bern")
BERNSN = dict(relation="bern", bern_prior="softplus_normal", bern_u_sd=1.5)   # first version: u ~ N(1.5, 1.5), too informative
BERNHN = dict(relation="bern", bern_prior="halfnormal")        # second: delta ~ HalfNormal(0.5); many divergences
BERNW = dict(relation="bern", bern_prior="softplus_normal", bern_u_sd=3.0)   # third: wider u prior = the default

FULL = dict()
TOT = dict(use_q=False)
MANN = dict(scatter_mode="total", use_q=False)
NOTAU = dict(tau_gaia=False)
BETA = dict(kcont_nuisance=True)
KC03 = dict(kcont=(-0.03, 0.0))
KCFL = dict(kcont=(-0.062, -0.01))

SCEN = {
    # name: (sim kwargs, cfg kwargs, n seeds (None = nrep), subset)
    "full": ({}, FULL, None, None),
    "totonly": ({}, TOT, None, None),
    "mann": ({}, MANN, None, None),
    "mann62_q": ({}, FULL, 25, "mann19"),
    "mann62_tot": ({}, TOT, 25, "mann19"),
    "ispline": ({}, dict(relation="ispline"), 20, None),
    "full_beta": ({}, BETA, 25, None),
    "kc03_full": (KC03, FULL, 25, None),
    "kc03_totonly": (KC03, TOT, 25, None),
    "kc03_mann": (KC03, MANN, 25, None),
    "kc03_full_beta": (KC03, BETA, 25, None),
    "kcflip_full": (KCFL, FULL, 25, None),
    "kcflip_totonly": (KCFL, TOT, 25, None),
    "kcflip_full_beta": (KCFL, BETA, 25, None),
    "g1_notau": ({}, NOTAU, 25, None),
    "g3_notau": (dict(gaia_err_factor=3.0), NOTAU, 25, None),
    "g3_tau": (dict(gaia_err_factor=3.0), FULL, 25, None),
    "goff_tau": (dict(gaia_offset=0.05), FULL, 25, None),
    "goff_notau": (dict(gaia_offset=0.05), NOTAU, 25, None),
    "bern": ({}, BERN, None, "final"),
    "bernsn": ({}, BERNSN, 25, "final"),
    "bernsn_steep": (dict(faint_c=0.025), BERNSN, 25, "final"),
    "bernsn_flat": (dict(faint_c=-0.0167), BERNSN, 25, "final"),
    "bernhn": ({}, BERNHN, 50, "final"),
    "bernhn_steep": (dict(faint_c=0.025), BERNHN, 25, "final"),
    "bernhn_flat": (dict(faint_c=-0.0167), BERNHN, 25, "final"),
    "bernw": ({}, BERNW, 12, "final"),
    "bernw_steep": (dict(faint_c=0.025), BERNW, 12, "final"),
    "bernw_flat": (dict(faint_c=-0.0167), BERNW, 12, "final"),
    "poly_final": ({}, FULL, None, "final"),
    "bern_steep": (dict(faint_c=0.025), BERN, 25, "final"),
    "poly_steep": (dict(faint_c=0.025), FULL, 25, "final"),
    "bern_flat": (dict(faint_c=-0.0167), BERN, 25, "final"),
    "poly_flat": (dict(faint_c=-0.0167), FULL, 25, "final"),
}


def one(name, seed):
    warnings.filterwarnings("ignore")
    from hbm.simulate import load_template, simulate, kcont_linear, faint_end_truth
    from hbm.data import prepare
    from hbm.model import ModelConfig, fit, summarize, relation_draws
    from hbm import relation as R
    simkw, cfgkw, _, subset = SCEN[name]
    simkw = dict(simkw)
    final = subset == "final"
    t = load_template(TEMPLATE_FINAL if final else TEMPLATE)
    truth = lambda m: R.mann19_log10M(m)
    if "faint_c" in simkw:
        truth = faint_end_truth(simkw.pop("faint_c"))
        simkw["truth_fn"] = truth
    if subset and not final:
        t = t[t.source == subset].reset_index(drop=True)
    if "kcont" in simkw:
        c, c0 = simkw.pop("kcont")
        simkw["kcont_shift"] = kcont_linear(c, c0)
    s = simulate(t, seed, **simkw)
    d, _ = prepare(s)
    cfg = ModelConfig(**cfgkw)
    t0 = time.time()
    m, basis = fit(d, cfg, seed=seed)
    o = summarize(m, cfg, basis, mk=GRID_WIDE) if final else summarize(m, cfg, basis)
    if final:
        smp = {k: np.asarray(v) for k, v in m.get_samples().items()}
        fine = np.round(np.arange(3.75, 11.2501, 0.05), 3)
        rf = relation_draws(smp, cfg, basis, fine)
        keep = (np.diff(rf, axis=1) < 0).all(1)
        o["frac_monotone_3.75_11.25"] = float(keep.mean())
        if cfg.relation == "poly" and keep.sum() > 20:
            rg = relation_draws(smp, cfg, basis, GRID_WIDE)[keep]
            o["trunc_rel_mean"], o["trunc_rel_sd"] = rg.mean(0).tolist(), rg.std(0).tolist()
            for p in (2.5, 16, 50, 84, 97.5):
                o[f"trunc_rel_q{p}"] = np.percentile(rg, p, axis=0).tolist()
    o.update(name=name, seed=seed, secs=time.time() - t0,
             rel_true=truth(np.array(o["mk_grid"])).tolist(),
             a_true=R.MANN19_A.tolist(), sigma_true=0.02)
    # effective scatter of the TOTAL mass implied by 2% per star, for comparison with Mann-style sigma_e
    MA, MB = s.true_M_A.to_numpy(), s.true_M_B.to_numpy()
    o["sigma_tot_equiv"] = float(np.median(0.02 * np.sqrt(MA ** 2 + MB ** 2) / (MA + MB)))
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--nrep", type=int, default=50)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    names = a.only.split(",") if a.only else list(SCEN)
    jobs = []
    for n in names:
        nseed = SCEN[n][2] or a.nrep
        f = RUNS / f"{n}.jsonl"
        done = set()
        if f.exists():
            done = {json.loads(l)["seed"] for l in open(f)}
        jobs += [(n, s) for s in range(nseed) if s not in done]
    print(f"{len(jobs)} fits to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, n, s): (n, s) for n, s in jobs}
        for i, fu in enumerate(as_completed(futs)):
            n, s = futs[fu]
            try:
                o = fu.result()
            except Exception as e:  # keep going
                print("FAILED", n, s, repr(e), flush=True)
                continue
            with open(RUNS / f"{n}.jsonl", "a") as fh:
                fh.write(json.dumps(o) + "\n")
            if i % 20 == 0:
                print(f"{i+1}/{len(jobs)} done, {time.time()-t0:.0f}s", flush=True)
    print("all done", time.time() - t0)


if __name__ == "__main__":
    main()
