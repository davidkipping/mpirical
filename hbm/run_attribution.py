"""Attribution runs: which data change moves the relation relative to Mann+19's own data?

Every run uses Mann's systems WITHOUT Gl 301 (a hierarchical triple, excluded from the final sample), the scatter
on the total mass and no q, and changes one ingredient at a time. Systems are matched by name.
  mann_total_no301 : the reference. Mann's parallaxes, his orbits, and the dK he actually fitted (his Table 1 dK
                     with the colour-correction sign fixed), 61 systems. Run it with hbm/run_production.py.
  attr_plx         : + DR4 parallaxes
  attr_plx_orb     : + refitted orbits (orbit samples; for Gaia-resolved systems the refit's own parallax)
                     (the next steps are production runs: new_total = + 9 new pairs; baseline = + q, per-star scatter)
Append "_bern" to a run name to fit the monotone degree-7 Bernstein relation instead of Mann's quintic.
Usage: PYTHONPATH=. .venv-hbm/bin/python hbm/run_attribution.py <run>[_bern]
Writes hbm/results/production/<run>.json and <run>_draws.npz.
"""
import json, sys, warnings
import numpy as np, pandas as pd
from pathlib import Path
from hbm.data import load_csv
from hbm.model import ModelConfig, fit, summarize, relation_draws
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "hbm" / "data"
EXCLUDE = ["Gl 301 AB"]

name = sys.argv[1]
bern = name.endswith("_bern")
base = name[:-5] if bern else name
assert base in ("attr_plx", "attr_plx_orb"), base

prov = pd.read_csv(D / "input_provisional.csv", comment="#")      # Mann rows: DR4 parallaxes, Mann's orbits
fin = pd.read_csv(D / "input_final_kcontfixed.csv", comment="#")  # final: corrected dK (all filters), refitted orbits
t = prov[(prov.source == "mann19") & ~prov.system.isin(EXCLUDE)].copy().reset_index(drop=True)
fm = fin[fin.source == "mann19"].set_index("system")
missing = set(t.system) - set(fm.index)
assert not missing, f"systems not in the final table: {missing}"
t["dK"] = fm.loc[t.system, "dK"].values            # corrected dK in every run (it is what Mann fitted)
t["e_dK"] = fm.loc[t.system, "e_dK"].values
if base == "attr_plx_orb":
    t = fm.loc[t.system].reset_index()
t[["q", "e_q"]] = np.nan
assert len(t) == 61, len(t)
p = D / f"input_{name}.csv"
with open(p, "w") as fh:
    fh.write("# attribution test input, hbm/run_attribution.py (Mann systems without Gl 301)\n")
    t.to_csv(fh, index=False)
d, df = load_csv(str(p))
cfg = ModelConfig(scatter_mode="total", use_q=False, relation="bern" if bern else "poly")
mcmc, basis = fit(d, cfg, num_warmup=2000, num_samples=2000, num_chains=4, seed=1)
s = summarize(mcmc, cfg, basis); s.update(run=name, n_systems=len(df))
json.dump(s, open(ROOT / "hbm/results/production" / f"{name}.json", "w"), indent=1)
FINE = np.round(np.arange(4.0, 11.51, 0.05), 3)
smp = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
np.savez_compressed(ROOT / "hbm/results/production" / f"{name}_draws.npz", mk=FINE,
                    log10M=relation_draws(smp, cfg, basis, FINE).astype(np.float32),
                    **{k: v for k, v in smp.items() if v.ndim == 1})
print(name, "sigma", s["sigma0"]["q50"], "rhat", s["rhat_max"], "div", s["divergences"])
