"""Production fits of the mass-M_K relation on the real data (4 chains x 2000 draws after 2000 warmup).

Usage:  PYTHONPATH=. .venv-hbm/bin/python hbm/run_production.py <run_name>
Runs (see RUNS): baseline, published_dK, outliers, feh, new_total, mann_total, mann_perstar, mann_total_no301
(Mann's data use his corrected dK; mann_total_tableK_bern uses his published Table 1 dK), and the same eight
with the monotone degree-7 Bernstein relation: <run>_bern (e.g. baseline_bern).
Writes hbm/results/production/<run>.json (summary; for poly/bern also a_mean, a_sd, a_cov in (M_K - 7.5) and
b_* in x = (M_K - 7.5)/3) and <run>_draws.npz (relation on a fine grid, scalars, coefficient draws a and b).
baseline_bern also writes the release file <run>_coefficient_draws.csv.
"""
import json, sys, time, warnings
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd

from hbm.data import load_csv
from hbm.model import ModelConfig, fit, summarize, relation_draws, coefficient_draws

warnings.filterwarnings("ignore", category=UserWarning)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hbm" / "results" / "production"
OUT.mkdir(parents=True, exist_ok=True)
FINE = np.round(np.arange(4.0, 11.51, 0.05), 3)


def mann_only_input(exclude=(), table_dK=False):
    """Mann+19's own data: 62 systems, his parallaxes, his orbits, no q, no new pairs, and the dK he actually fitted:
    his published Table 1 dK have the colour-correction sign flipped (A. Mann, priv. comm., 30 Dec 2026), so by
    default we use the corrected values (data/curated/mann19_dK_corrected_v2.csv, columns dK_kcont_fixed and
    e_dK_kcont_fixed, matched by name). table_dK=True uses the published Table 1 values instead (the error a user
    makes by refitting from his table). exclude: system names to drop (Gl 301, a hierarchical triple)."""
    fn = "input_mann19_tableK.csv" if table_dK else "input_mann19_no301.csv" if exclude else "input_mann19_only.csv"
    p = ROOT / "hbm" / "data" / fn
    m = pd.read_csv(ROOT / "data" / "curated" / "mann19_revised_dr4.csv")
    c = pd.read_csv(ROOT / "data" / "curated" / "mann19_dK_corrected_v2.csv").set_index("Name")
    assert np.allclose(c.loc[m.Name, "dK_published"].values, m.DeltaK.values)
    prov = pd.read_csv(ROOT / "hbm" / "data" / "input_provisional.csv", comment="#")
    t = prov[prov.source == "mann19"].copy().reset_index(drop=True)
    assert (t.system.values == (m.Name + " " + m.Comp.fillna("")).values).all()
    t["plx"], t["e_plx"] = m.plx.values, m.e_plx.values
    if table_dK:
        t["dK"], t["e_dK"] = m.DeltaK.values, m.e_DeltaK.values
    else:
        t["dK"] = c.loc[m.Name, "dK_kcont_fixed"].values
        t["e_dK"] = c.loc[m.Name, "e_dK_kcont_fixed"].values
    t[["q", "e_q"]] = np.nan
    t = t[~t.system.isin(list(exclude))]
    import os, tempfile
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")      # atomic: runs may build this file in parallel
    with os.fdopen(fd, "w") as fh:
        fh.write("# Mann+19 data only (his parallaxes and orbits; dK %s); built by hbm/run_production.py\n"
                 % ("as published in his Table 1" if table_dK else "with the colour-correction sign fixed"))
        t.to_csv(fh, index=False)
    os.replace(tmp, p)
    return p


RUNS = {
    "baseline":     ("input_final_kcontfixed.csv", ModelConfig()),
    "published_dK": ("input_final_published.csv", ModelConfig()),
    "outliers":     ("input_final_kcontfixed.csv", ModelConfig(outliers=True)),
    "feh":          ("input_final_kcontfixed.csv", ModelConfig(use_feh=True)),
    "new_total":    ("input_final_kcontfixed.csv", ModelConfig(scatter_mode="total")),
    "mann_total":   ("MANN", ModelConfig(scatter_mode="total")),
    "mann_perstar": ("MANN", ModelConfig()),
    "mann_total_no301": ("MANN_NO301", ModelConfig(scatter_mode="total")),   # reference for the attribution runs
}
# Mann's data with his published (sign-flipped) Table 1 dK; bern only (added below by hand)
RUNS.update({f"{k}_bern": (fn, replace(c, relation="bern")) for k, (fn, c) in list(RUNS.items())})
RUNS["mann_total_tableK_bern"] = ("MANN_TABLEK", ModelConfig(scatter_mode="total", relation="bern"))

if __name__ == "__main__":
    name = sys.argv[1]
    nsamp = int(sys.argv[2]) if len(sys.argv) > 2 else 2000   # optional: longer chains, output name gets a suffix
    fn, cfg = RUNS[name]
    path = {"MANN": lambda: mann_only_input(), "MANN_NO301": lambda: mann_only_input(("Gl 301 AB",)),
            "MANN_TABLEK": lambda: mann_only_input(table_dK=True)}.get(fn, lambda: ROOT / "hbm" / "data" / fn)()
    d, df = load_csv(str(path))
    t0 = time.time()
    mcmc, basis = fit(d, cfg, num_warmup=2000, num_samples=nsamp, num_chains=4, seed=1)
    if nsamp != 2000:
        name = f"{name}_n{nsamp}"
    s = summarize(mcmc, cfg, basis)
    s.update(run=name, input=str(path.relative_to(ROOT)), config=cfg.tag(), n_systems=len(df),
             minutes=(time.time() - t0) / 60)
    smp = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    rel = relation_draws(smp, cfg, basis, FINE)
    slope = np.diff(rel, axis=1)
    def mono(lo, hi):
        m = (FINE[:-1] >= lo - 1e-9) & (FINE[1:] <= hi + 1e-9)
        return float(np.mean((slope[:, m] < 0).all(axis=1)))
    s["frac_draws_monotone_4_11"] = mono(4, 11)
    s["frac_draws_monotone_4_11.5"] = mono(4, 11.5)
    s["frac_draws_monotone_4.5_11"] = mono(4.5, 11)
    json.dump(s, open(OUT / f"{name}.json", "w"), indent=1)
    scal = {k: v for k, v in smp.items() if v.ndim == 1}
    if cfg.relation in ("poly", "bern"):
        a, b = coefficient_draws(smp, cfg, basis)
        scal.update(a=a, b=b)
    if cfg.relation == "bern":
        scal.update(delta=smp["delta"])
    np.savez_compressed(OUT / f"{name}_draws.npz", mk=FINE, log10M=rel.astype(np.float32), **scal)
    if name.startswith("baseline_bern"):
        cols = {"c_ref": smp["c_ref"]}
        cols.update({f"delta_{j+1}": smp["delta"][:, j] for j in range(smp["delta"].shape[1])})
        cols.update({f"a{i}": a[:, i] for i in range(a.shape[1])})
        cols.update({f"b{i}": b[:, i] for i in range(b.shape[1])})
        cols.update({k: smp[k] for k in ("sigma0", "tau_gaia") if k in smp})
        hdr = (f"# Posterior draws, mass-M_K relation (monotone degree-7 Bernstein polynomial), run {name}.\n"
               "# log10(M/Msun) = sum_i a_i (M_K - 7.5)^i = sum_i b_i x^i, x = (M_K - 7.5)/3; valid 3.75 <= M_K <= 11.25.\n"
               "# Same curve: c_ref - sum_j delta_j [S_j(M_K) - S_j(7.5)], S_j = Bernstein tail sums on [3.75, 11.25].\n"
               "# sigma0: per-star fractional scatter (natural-log units) about the relation. One row per draw.\n")
        with open(OUT / f"{name}_coefficient_draws.csv", "w") as fh:
            fh.write(hdr)
            pd.DataFrame(cols).to_csv(fh, index=False, float_format="%.9g")
    print(name, "done in", round(s["minutes"], 1), "min; sigma0:", s.get("sigma0"), "rhat", s["rhat_max"])
