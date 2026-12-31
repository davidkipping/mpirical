"""Mann+19's method applied after the fact: keep only posterior draws of a polynomial production run whose relation
decreases over the M_K range of the input stars (Mann: "a negative derivative over the full range of input objects").
Because that constraint involves only the relation coefficients, whose prior is fixed, rejecting draws gives exactly
the posterior under the truncated prior.

Usage: PYTHONPATH=. .venv-hbm/bin/python hbm/reject_nonmonotone.py mann_total [lo hi]
Default range: 4.0-11.1 (the production grid starts at 4.0; calibrators span 3.78-11.06).
Writes hbm/results/production/<run>_rejected.json
"""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "hbm" / "results" / "production"
GRID = np.arange(4.5, 11.01, 0.5)

if __name__ == "__main__":
    run = sys.argv[1]
    lo, hi = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (4.0, 11.1)
    z = np.load(OUT / f"{run}_draws.npz")
    mk, r = z["mk"], z["log10M"].astype(float)
    m = (mk[:-1] >= lo - 1e-9) & (mk[1:] <= hi + 1e-9)
    keep = (np.diff(r, axis=1)[:, m] < 0).all(1)
    idx = [int(np.argmin(abs(mk - g))) for g in GRID]
    R = r[keep][:, idx]
    o = dict(run=run, range=[lo, hi], frac_kept=float(keep.mean()), n_kept=int(keep.sum()), mk_grid=GRID.tolist(),
             rel_mean=R.mean(0).tolist(), rel_sd=R.std(0).tolist(),
             rel_q16=np.percentile(R, 16, 0).tolist(), rel_q84=np.percentile(R, 84, 0).tolist())
    for k in ("sigma0", "tau_gaia"):
        if k in z:
            v = z[k][keep]
            o[k] = dict(mean=float(v.mean()), sd=float(v.std()), q50=float(np.median(v)))
    if "a" in z:
        a = z["a"][keep]
        o.update(a_mean=a.mean(0).tolist(), a_sd=a.std(0).tolist())
    json.dump(o, open(OUT / f"{run}_rejected.json", "w"), indent=1)
    print(run, "kept", round(o["frac_kept"], 3), "sigma0", o.get("sigma0"))
