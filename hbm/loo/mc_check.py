"""Monte Carlo check at the level that matters: recompute the pointwise log likelihood matrix of a full fit with an
independent Sobol scramble (seed 1) and compare PSIS-LOO pointwise elpd and the total.
Usage: PYTHONPATH=. .venv-hbm/bin/python -m hbm.loo.mc_check <model> -> hbm/results/loo/mc_check_<model>.json"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import sys, json, warnings; warnings.filterwarnings("ignore")
import numpy as np
from hbm.loo.common import OUT, suite, load_dataset, integrated_loglik
from hbm.loo.analyze import psis
m = sys.argv[1]
cfg = suite()[m]
d, df = load_dataset("real")
z = dict(np.load(OUT / "fits" / "real" / f"{m}__full.npz"))
g = {k[2:]: v for k, v in z.items() if k.startswith("g_")}
ll2 = integrated_loglik(d, cfg, g, M=32768, seed=1)
np.save(OUT / "fits" / "real" / f"{m}__full_seed1_loglik.npy", ll2)
a, ka, _ = psis(z["loglik"], z["chain"]); b, kb, _ = psis(ll2, z["chain"])
o = dict(model=m, entry_rms=float(np.sqrt(np.mean((ll2 - z["loglik"]) ** 2))), entry_max=float(np.abs(ll2 - z["loglik"]).max()),
         elpd_seed0=float(a.sum()), elpd_seed1=float(b.sum()), pointwise_max_diff=float(np.abs(a - b).max()),
         worst=str(df.system[int(np.argmax(np.abs(a - b)))]), k_max_diff=float(np.abs(ka - kb).max()))
json.dump(o, open(OUT / f"mc_check_{m}.json", "w"), indent=1); print(o)
