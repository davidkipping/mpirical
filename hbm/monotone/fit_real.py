"""One fit of a monotone relation on the real input, compared with the production polynomial fit (baseline).
Usage: PYTHONPATH=. .venv-hbm/bin/python hbm/monotone/fit_real.py bern7sp
Writes hbm/monotone/results/real_<model>.json and _draws.npz
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import sys, json, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
from hbm.data import load_csv
from hbm import model as HM
from hbm.monotone import model as MM
from hbm.monotone.run_sim import make_rel, OUT, ROOT

name = sys.argv[1] if len(sys.argv) > 1 else "bern7sp"
rel = make_rel(name)
if name.endswith("sp"):
    rel.transform = "softplus"
d, df = load_csv(str(ROOT / "hbm" / "data" / "input_final_kcontfixed.csv"))
t0 = time.time()
m = MM.fit(d, HM.ModelConfig(), rel, num_warmup=1500, num_samples=1500, num_chains=4, seed=1)
FINE = np.round(np.arange(4.0, 11.51, 0.05), 3)
o, s = MM.summarize(m, rel, mk=FINE)
o["minutes"] = (time.time() - t0) / 60
rf = rel.f(FINE[None, :], s["c_ref"][:, None], s["delta"][:, None, :], xp=np)
o["a_draws_cov"] = np.cov(rel.to_poly(s["c_ref"], s["delta"]).T).tolist() if hasattr(rel, "to_poly") else None
json.dump(o, open(OUT / f"real_{name}.json", "w"), indent=1)
np.savez_compressed(OUT / f"real_{name}_draws.npz", mk=FINE, log10M=rf.astype(np.float32), c_ref=s["c_ref"],
                    delta=s["delta"], sigma0=s["sigma0"])
print(name, "minutes", round(o["minutes"], 1), "div", o["divergences"], "rhat", round(o["rhat_max"], 4),
      "neff", round(o["neff_min"]), "sigma0", o["sigma0"])
print("a_mean", np.round(o.get("a_mean", []), 6))
