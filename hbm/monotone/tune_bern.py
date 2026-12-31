"""Try settings that reduce NUTS divergences for relation="bern" (hbm/model.py). 10 simulated samples per variant.
Usage: PYTHONPATH=. .venv-hbm/bin/python hbm/monotone/tune_bern.py   -> hbm/monotone/results/tune_bern.jsonl"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import json, time, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from hbm.monotone.run_sim import TEMPLATE, OUT

VARIANTS = {   # name: (ModelConfig kwargs, target_accept)
    "proto_ta090": (dict(), 0.90),
    "proto_ta095": (dict(), 0.95),
    "proto_ta099": (dict(), 0.99),
    "tightprior_ta095": (dict(bern_u_sd=1.0), 0.95),
    "linear_ta095": (dict(bern_drop=0.5, bern_u_mu=3.0, bern_u_sd=3.0), 0.95),
}


def one(v, seed):
    warnings.filterwarnings("ignore")
    from hbm.simulate import load_template, simulate
    from hbm.data import prepare
    from hbm import model as HM, relation as R
    d, _ = prepare(simulate(load_template(TEMPLATE), seed))
    kw, ta = VARIANTS[v]
    cfg = HM.ModelConfig(relation="bern", **kw)
    t0 = time.time()
    m, basis = HM.fit(d, cfg, seed=seed, target_accept=ta)
    o = HM.summarize(m, cfg, basis)
    s = {k: np.asarray(x) for k, x in m.get_samples().items()}
    div = np.asarray(m.get_extra_fields()["diverging"]).astype(bool)
    o["div_u_shift_in_sd"] = ((s["u_inc"][div].mean(0) - s["u_inc"].mean(0)) / s["u_inc"].std(0)).tolist() if div.any() else None
    o["div_sigma_shift_in_sd"] = float((s["sigma0"][div].mean() - s["sigma0"].mean()) / s["sigma0"].std()) if div.any() else None
    o["div_tau_shift_in_sd"] = float((s["tau_gaia"][div].mean() - s["tau_gaia"].mean()) / s["tau_gaia"].std()) if div.any() else None
    o["delta_cv"] = (s["delta"].std(0) / s["delta"].mean(0)).tolist()
    o.update(variant=v, seed=seed, secs=time.time() - t0, rel_true=R.mann19_log10M(np.array(o["mk_grid"])).tolist())
    return o


if __name__ == "__main__":
    jobs = [(v, s) for s in range(100, 110) for v in VARIANTS]
    with ProcessPoolExecutor(8) as ex:
        futs = {ex.submit(one, v, s): (v, s) for v, s in jobs}
        for fu in as_completed(futs):
            try:
                o = fu.result()
            except Exception as e:
                print("FAILED", futs[fu], repr(e), flush=True); continue
            open(OUT / "tune_bern.jsonl", "a").write(json.dumps(o) + "\n")
            print(o["variant"], o["seed"], o["divergences"], round(o["rhat_max"], 3), round(o["secs"]), flush=True)
