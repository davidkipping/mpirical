"""Summarise hbm/monotone/results/sim_*.jsonl. Usage: PYTHONPATH=. .venv-hbm/bin/python hbm/monotone/analyze.py"""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "results"
LN10 = np.log(10)
REGIONS = {"3.75-4.5": (3.75, 4.5), "5-10": (5.0, 10.0), "10.5-11.25": (10.5, 11.25)}


def load(name):
    f = OUT / f"sim_{name}.jsonl"
    return [json.loads(l) for l in open(f)] if f.exists() else []


def stats(rows, pre="rel_"):
    rows = [r for r in rows if f"{pre}mean" in r]
    if not rows:
        return None
    g = np.array(rows[0]["mk_grid"])
    T = np.array([r["rel_true"] for r in rows])
    M = np.array([r[f"{pre}mean"] for r in rows])
    S = np.array([r[f"{pre}sd"] for r in rows])
    c68 = (np.array([r[f"{pre}q16"] for r in rows]) <= T) & (T <= np.array([r[f"{pre}q84"] for r in rows]))
    c95 = (np.array([r[f"{pre}q2.5"] for r in rows]) <= T) & (T <= np.array([r[f"{pre}q97.5"] for r in rows]))
    out = {"n": len(rows)}
    for k, (a, b) in REGIONS.items():
        m = (g >= a - 1e-9) & (g <= b + 1e-9)
        bias = 100 * LN10 * (M - T)[:, m].mean(0)                    # mean over fits, per grid point (%)
        out[k] = dict(maxabs_bias_pct=float(np.abs(bias).max()),
                      bias_over_sd=float(np.abs((M - T)[:, m].mean(0) / S[:, m].mean(0)).max()),
                      sd_pct=float(100 * LN10 * np.median(S[:, m])),
                      rmse_pct=float(100 * LN10 * np.sqrt(((M - T)[:, m] ** 2).mean())),
                      cov68=float(c68[:, m].mean()), cov95=float(c95[:, m].mean()))
    return out


def main(names):
    for n in names:
        rows = load(n)
        if not rows:
            continue
        div = np.array([r["divergences"] for r in rows])
        rh = np.array([r["rhat_max"] for r in rows])
        ne = np.array([r["neff_min"] for r in rows])
        print(f"\n== {n}: {len(rows)} fits; divergent fits {np.sum(div > 0)}, divergences median {np.median(div):.0f}"
              f" max {div.max()}; R-hat max {rh.max():.3f} median {np.median(rh):.3f}; n_eff min median {np.median(ne):.0f};"
              f" secs median {np.median([r['secs'] for r in rows]):.0f}")
        print("   monotone fraction of draws: 4-11 %.3f, 3.75-11.25 %.3f" % (
            np.mean([r["mono_4_11"] for r in rows]), np.mean([r["mono_3.75_11.25"] for r in rows])))
        print("   sigma0 mean %.4f (true 0.02)" % np.mean([r["sigma0"]["mean"] for r in rows]))
        for pre, lab in [("rel_", "fit"), ("trunc_rel_", "truncated by rejection")]:
            s = stats(rows, pre)
            if s:
                print(f"   [{lab}, n={s['n']}]")
                for k in REGIONS:
                    v = s[k]
                    print(f"     M_K {k:>10}: max|bias| {v['maxabs_bias_pct']:.2f}% ({v['bias_over_sd']:.2f} sd), "
                          f"post sd {v['sd_pct']:.2f}%, rmse {v['rmse_pct']:.2f}%, cov68 {v['cov68']:.2f} cov95 {v['cov95']:.2f}")
        if "trunc_n_kept" in rows[0]:
            k = np.array([r["trunc_n_kept"] for r in rows])
            print(f"   draws kept by truncation: median {np.median(k):.0f} of 2000 (min {k.min()})")


if __name__ == "__main__":
    main(sys.argv[1:] or ["poly", "bern5", "bern7", "isp3", "bern5sp", "bern7sp", "isp3sp",
                          "polytrunc_hard", "polytrunc_soft0.005", "isp_orig"])
