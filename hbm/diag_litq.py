"""Diagnostic fits (2026-12-31): how much do individual literature mass ratios drive the rise in scatter?
Usage: python -m hbm.diag_litq <variant>, variant in no748, no748_1005, no_benedict_q"""
import sys, json, time, warnings
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
from hbm.data import load_csv
from hbm.model import ModelConfig, fit, summarize
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hbm" / "results" / "diag_litq"
DROP = {"no748": ["Gl 748 AB"], "no748_1005": ["Gl 748 AB", "GJ 1005 AB"], "no_benedict_q": None}
v = sys.argv[1]
t = pd.read_csv(ROOT / "hbm/data/input_final_kcontfixed.csv", comment="#")
m = t.orbit_source.str.contains("Benedict") if DROP[v] is None else t.system.isin(DROP[v])
t.loc[m, ["q", "e_q"]] = np.nan
p = ROOT / f"hbm/data/diag_litq_{v}.csv"; t.to_csv(p, index=False)
d, df = load_csv(str(p))
cfg = ModelConfig(relation="bern")
t0 = time.time()
mcmc, basis = fit(d, cfg, num_warmup=2000, num_samples=2000, num_chains=4, seed=1)
s = summarize(mcmc, cfg, basis); s.update(run=v, minutes=(time.time() - t0) / 60, n_q=int(df.q.notna().sum()))
json.dump(s, open(OUT / f"{v}.json", "w"), indent=1)
print(v, "sigma0", s["sigma0"]["mean"], s["sigma0"]["sd"], "rhat", s["rhat_max"])
