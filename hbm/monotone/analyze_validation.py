"""Summarise the bern validation scenarios of hbm/run_tests.py (hbm/results/runs/<scenario>.jsonl).
Usage: PYTHONPATH=. .venv-hbm/bin/python hbm/monotone/analyze_validation.py"""
import json
from pathlib import Path
import numpy as np

RUNS = Path(__file__).resolve().parents[1] / "results" / "runs"
PCT = 100 * np.log(10)
REGIONS = {"3.75–4.5": (3.75, 4.5), "5–10": (5.0, 10.0), "10.5–11.25": (10.5, 11.25)}


def load(n):
    f = RUNS / f"{n}.jsonl"
    return [json.loads(l) for l in open(f)] if f.exists() else []


def block(rows, pre):
    rows = [r for r in rows if f"{pre}mean" in r]
    g = np.array(rows[0]["mk_grid"])
    T = np.array([r["rel_true"] for r in rows]); M = np.array([r[f"{pre}mean"] for r in rows])
    S = np.array([r[f"{pre}sd"] for r in rows])
    lo68, hi68 = np.array([r[f"{pre}q16"] for r in rows]), np.array([r[f"{pre}q84"] for r in rows])
    lo95, hi95 = np.array([r[f"{pre}q2.5"] for r in rows]), np.array([r[f"{pre}q97.5"] for r in rows])
    c68, c95 = (lo68 <= T) & (T <= hi68), (lo95 <= T) & (T <= hi95)
    out = []
    for k, (a, b) in REGIONS.items():
        m = (g >= a - 1e-9) & (g <= b + 1e-9)
        bias = PCT * (M - T)[:, m].mean(0)
        out.append(f"{k}: bias max {np.abs(bias).max():.2f}% (= {np.abs((M-T)[:, m].mean(0)/S[:, m].mean(0)).max():.2f} sd),"
                   f" sd {PCT*np.median(S[:, m]):.2f}%, rmse {PCT*np.sqrt(((M-T)[:, m]**2).mean()):.2f}%,"
                   f" cov68 {c68[:, m].mean():.2f}, cov95 {c95[:, m].mean():.2f}")
    # bias at single points of interest
    pts = {m: PCT * (M - T)[:, int(np.argmin(abs(g - m)))].mean() for m in (10.0, 10.5, 11.0, 11.25)}
    return len(rows), out, pts


if __name__ == "__main__":
    for n in ["bern", "poly_final", "bern_steep", "poly_steep", "bern_flat", "poly_flat"]:
        rows = load(n)
        if not rows:
            continue
        div = np.array([r["divergences"] for r in rows]); rh = np.array([r["rhat_max"] for r in rows])
        print(f"\n== {n}: {len(rows)} fits; fits with divergences {np.sum(div>0)}, total {div.sum()}, max {div.max()};"
              f" R-hat max {rh.max():.3f}; n_eff min (median) {np.median([r['neff_min'] for r in rows]):.0f};"
              f" sigma {100*np.mean([r['sigma0']['mean'] for r in rows]):.2f}% (true 2%),"
              f" sigma cov68 {np.mean([r['sigma0']['q16'] <= 0.02 <= r['sigma0']['q84'] for r in rows]):.2f};"
              f" monotone draws on 3.75–11.25 {np.mean([r['frac_monotone_3.75_11.25'] for r in rows]):.3f}")
        for pre, lab in [("rel_", "fit"), ("trunc_rel_", "after rejecting non-monotone draws (Mann's method)")]:
            if f"{pre}mean" in rows[0]:
                k, out, pts = block(rows, pre)
                print(f"  [{lab}, n={k}]")
                for o in out:
                    print("    " + o)
                print("    mean bias at M_K 10, 10.5, 11, 11.25: " + ", ".join(f"{v:+.2f}%" for v in pts.values()))
