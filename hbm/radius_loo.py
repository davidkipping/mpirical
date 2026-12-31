"""PSIS-LOO (Pareto-smoothed importance-sampling leave-one-out) over the type B/C radius stars, as a model check of the
degree of g(M_K) (and of the [Fe/H] term).

The pointwise quantity is each single star's radius data given its own Ks and parallax measurements, with its true
M_K and parallax integrated out (hbm.radius.integrated_loglik_singles); it is saved by hbm/run_radius.py as
ll_singles in <run>_draws.npz. Stars with a mass (type F) are not scored.

Usage: .venv-hbm/bin/python -m hbm.radius_loo gdeg3 gdeg4 baseline gdeg6 gdeg7 [feh_g]
Writes hbm/results/radius/loo_<first>_....json (and prints the comparison table).
"""
import json, sys
from pathlib import Path
import numpy as np
import arviz as az

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hbm" / "results" / "radius"


def loo_of(run, chains=4):
    z = np.load(OUT / f"{run}_draws.npz")
    ll = z["ll_singles"].astype(float)
    ll = ll[:, np.isfinite(ll[0])]
    S, N = ll.shape
    ll = ll.reshape(chains, S // chains, N)
    idata = az.from_dict(log_likelihood={"r": ll}, posterior={"dummy": np.zeros((chains, S // chains))})
    return az.loo(idata, pointwise=True), idata


def main(runs):
    res, ids = {}, {}
    for r in runs:
        l, idata = loo_of(r)
        ids[r] = idata
        k = np.asarray(l.pareto_k)
        res[r] = dict(elpd=float(l.elpd_loo), se=float(l.se), p_loo=float(l.p_loo), n=int(len(k)),
                      k_gt_0p7=int((k > 0.7).sum()), k_max=float(k.max()))
    cmp = az.compare(ids, ic="loo")
    for r in runs:
        res[r]["rank"] = int(cmp.loc[r, "rank"])
        res[r]["elpd_diff"] = float(cmp.loc[r, "elpd_diff"])
        res[r]["dse"] = float(cmp.loc[r, "dse"])
    fn = OUT / ("loo_" + "_".join(runs) + ".json")
    json.dump(res, open(fn, "w"), indent=1)
    print(f"{'run':24s} {'elpd':>9s} {'se':>6s} {'p_loo':>6s} {'diff':>7s} {'dse':>6s} k>0.7")
    for r in sorted(runs, key=lambda r: res[r]["rank"]):
        v = res[r]
        print(f"{r:24s} {v['elpd']:9.2f} {v['se']:6.2f} {v['p_loo']:6.2f} {v['elpd_diff']:7.2f} {v['dse']:6.2f} "
              f"{v['k_gt_0p7']}")
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
