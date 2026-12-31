"""List binaries with Pareto k > 0.7 in the full fits of the real data and write the exact-refit job list.
Usage: PYTHONPATH=. .venv-hbm/bin/python -m hbm.loo.high_k  -> hbm/loo/jobs_exact.txt"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from hbm.loo.analyze import load_full, psis
from hbm.loo.common import ALL_MODELS, DERIVED, load_dataset, ROOT
d, df = load_dataset("real")
jobs = set()
for m in ALL_MODELS:
    f = load_full("real", m)
    if f is None:
        print(m, "not done"); continue
    li, k, lo = psis(f["ll"], f["chain"])
    bad = np.where(k > 0.7)[0]
    print(f"{m:10s} elpd {li.sum():8.2f}  k>0.5: {(k>0.5).sum():2d}  k>0.7: {len(bad)}",
          [(df.system[j], round(float(k[j]), 2)) for j in bad])
    for j in bad:
        jobs.add(f"real {DERIVED.get(m, m)} drop{j}")
open(ROOT / "hbm/loo/jobs_exact.txt", "w").write("\n".join(sorted(jobs)) + "\n")
print(len(jobs), "exact refits")
