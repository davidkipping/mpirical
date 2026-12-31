"""Diagnose the original I-spline (hbm/relation.py ISplineBasis, hbm/model.py relation='ispline') on one simulated
sample: where do the divergences sit, and how are c0 and the log-weights correlated?
Usage: PYTHONPATH=. .venv-hbm/bin/python hbm/monotone/diag_ispline.py [seed]
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import sys, json, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
from hbm.simulate import load_template, simulate
from hbm.data import prepare
from hbm import model as HM
from hbm.monotone.run_sim import TEMPLATE, OUT

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 100
d, _ = prepare(simulate(load_template(TEMPLATE), seed))
cfg = HM.ModelConfig(relation="ispline")
t0 = time.time()
m, basis = HM.fit(d, cfg, num_warmup=1000, num_samples=1000, num_chains=2, seed=seed)
secs = time.time() - t0
s = {k: np.asarray(v) for k, v in m.get_samples().items()}
div = np.asarray(m.get_extra_fields()["diverging"]).astype(bool)
from numpyro.diagnostics import summary as nsum
gs = m.get_samples(group_by_chain=True)
sm = nsum({k: gs[k] for k in ["c0", "log_w", "sigma0", "tau_gaia"]})
X = np.column_stack([s["c0"], s["log_w"]])
C = np.corrcoef(X.T)
# value of the curve at the faintest/brightest data and the knots
print("knots", basis.knots.round(2), "nbasis", basis.nbasis, "secs", round(secs))
print("divergences", div.sum(), "rhat c0", sm["c0"]["r_hat"], "rhat log_w", np.round(sm["log_w"]["r_hat"], 3))
print("n_eff log_w", np.round(sm["log_w"]["n_eff"]), "c0", sm["c0"]["n_eff"])
print("posterior sd of log_w", s["log_w"].std(0).round(2), "mean", s["log_w"].mean(0).round(2))
print("prior sd of log_w = 1.5; ratio post/prior", (s["log_w"].std(0) / 1.5).round(2))
print("corr(c0, log_w_k)", C[0, 1:].round(2))
print("mean log_w at divergent minus all:", (s["log_w"][div].mean(0) - s["log_w"].mean(0)).round(2) if div.any() else None)
print("c0 at divergent minus all:", (s["c0"][div].mean() - s["c0"].mean()).round(3) if div.any() else None)
print("weights at the 'flat' bases: min w by basis", s["w"].min(0).round(4))
ss = np.asarray(m.get_extra_fields()["num_steps"]) if "num_steps" in m.get_extra_fields() else None
json.dump(dict(seed=seed, secs=secs, div=int(div.sum()), corr=C[0, 1:].tolist(),
               lw_sd=s["log_w"].std(0).tolist(), lw_mean=s["log_w"].mean(0).tolist(),
               rhat_lw=np.asarray(sm["log_w"]["r_hat"]).tolist(), rhat_c0=float(sm["c0"]["r_hat"]),
               div_lw_shift=(s["log_w"][div].mean(0) - s["log_w"].mean(0)).tolist() if div.any() else None),
          open(OUT / f"diag_ispline_seed{seed}.json", "w"))
np.savez_compressed(OUT / f"diag_ispline_seed{seed}.npz", div=div, **{k: v for k, v in s.items() if v.ndim == 1 or v.shape[1] < 20})
