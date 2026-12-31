"""Pool first-pass runs (posteriors/pass1/<n>.csv, runs 1-2) with extra runs
(posteriors/<n>_extra.csv, runs 3+) into posteriors/<n>.csv, recompute convergence
across all runs, and rewrite diagnostics/<n>.json (same format as fit_system.jl).

Convergence uses ArviZ's rank-normalised split R-hat and bulk/tail ESS (Vehtari et al.
2021), the same method as MCMCDiagnosticTools in the Julia driver.
Run: .venv-orbit/bin/python -I plans/orbit_refits/merge_runs.py [names...]
"""
import json, sys, shutil
from pathlib import Path
import numpy as np, pandas as pd
import arviz as az

HERE = Path(__file__).resolve().parent

def merge(n):
    p1 = HERE / "posteriors/pass1" / f"{n}.csv"
    px = HERE / "posteriors" / f"{n}_extra.csv"
    if not (p1.exists() and px.exists()):
        return None
    a, b = pd.read_csv(p1), pd.read_csv(px)
    post = pd.concat([a, b], ignore_index=True)
    d1 = json.load(open(HERE / "diagnostics/pass1" / f"{n}.json"))
    dx = json.load(open(HERE / "diagnostics" / f"{n}_extra.json"))
    isR = d1["group"] == "R"
    keyp = ["Mtot", "q", "M_A", "M_B", "P_yr", "e", "plx", "a_mas"] if isR else ["Mtot", "P_yr", "e", "a_mas", "plx"]
    runs = sorted(post.run.unique())
    nmin = min((post.run == r).sum() for r in runs)
    conv = {}
    for k in keyp:
        arr = np.stack([post.loc[post.run == r, k].values[:nmin] for r in runs])  # (chains, draws)
        conv[k] = {"rhat": float(az.rhat(arr)), "ess_bulk": float(az.ess(arr, method="bulk")),
                   "ess_tail": float(az.ess(arr, method="tail"))}
    summ = {c: np.percentile(post[c], [16, 50, 84]).tolist() for c in post.columns
            if c != "run" and np.all(np.isfinite(post[c]))}
    out = dict(d1)
    out.update(n_seeds=len(runs), n_samples=len(post), runs=d1["runs"] + dx["runs"], convergence=conv,
               summary_16_50_84=summ, corr_Mtot_q=float(np.corrcoef(post.Mtot, post.q)[0, 1]) if isR else None,
               wall_seconds=d1["wall_seconds"] + dx["wall_seconds"], merged_from=["pass1 (runs 1-2)", f"extra (runs {runs[2:]})"])
    post.to_csv(HERE / "posteriors" / f"{n}.csv", index=False)
    json.dump(out, open(HERE / "diagnostics" / f"{n}.json", "w"), indent=1)
    src = HERE / "plots" / f"{n}_extra_resid.png"
    if src.exists():
        shutil.copy(src, HERE / "plots" / f"{n}_resid.png")
    w = max(conv, key=lambda k: conv[k]["rhat"]); e = min(conv, key=lambda k: conv[k]["ess_bulk"])
    print(f"{n:11s} runs={len(runs)} worst R-hat {conv[w]['rhat']:.3f} ({w}); min bulk ESS {conv[e]['ess_bulk']:.0f} ({e})")
    return conv

if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.stem.replace("_extra", "") for p in (HERE / "posteriors").glob("*_extra.csv"))
    for n in names:
        merge(n)
