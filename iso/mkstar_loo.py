"""Held-out (leave-one-out) mkstar predictions from the production draws (rec_production).

Usage (.venv-hbm, project root):
  python -m iso.mkstar_loo binll --part 0 --nparts 4   # per-binary integrated log likelihood on a slice of draws
  python -m iso.mkstar_loo psis                        # PSIS-LOO weights + Pareto k for singles and binaries
  python -m iso.mkstar_loo refits                      # print the exact-refit commands (k > 0.7, type F, Gl 65)
  python -m iso.mkstar_loo predict                     # held-out predictive samples for every test star

How each star is held out
  * single type B/C stars: PSIS on the stored pointwise ll_singles of rec_production (the star's radius data, its
    flux radius and its diameter together, given its own Ks and parallax).
  * binaries: PSIS on the integrated per-binary orbit log likelihood (hbm/loo/common.integrated_loglik; latent
    parallax, M_K, dK and the mass deviates integrated out). In the joint mass-radius model a binary without
    radius data has no radius term, so this is exactly the leave-one-system-out quantity. Its global parameters
    (c_ref, delta, sigma0, tau_gaia) are all stored in the production npz.
  * exact refits (hbm/run_radius.py --drop-system / --drop-star, output iso/results/refits/):
      - every star or system with Pareto k > 0.7;
      - Gl 65 AB (its interferometric radii are attached to the binary, so the orbit-only likelihood is incomplete);
      - the type F stars (mass + radius; not scored in ll_singles): GJ 15 A and B together (one system),
        40 Eri C, 61 Cyg B.
Prediction = the mkstar calculation (tools/mkstar/mkstar.py) on the reweighted (or refit) draws, given the star's
own parallax and Ks with their errors: M = 10^f(M_K) e^eps_M, R = 10^g(M_K) e^eps_R, (eps_M, eps_R) bivariate
normal with each draw's sigma_M, sigma_R, rho_MR. The parallax draw of every sample is kept (iso/metrics.py uses it).
"""
from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import argparse, json, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
# Which production fit to hold stars out of. Defaults: the first production fit (rec_production, run config "rec").
# For the adopted fit with free Teff-error scale and interferometric jitter:
#   MPIR_RUN=rec_teff_free_jitter_production_long MPIR_RUN_CFG=rec_teff_free_jitter python -m iso.mkstar_loo ...
RUN = os.environ.get("MPIR_RUN", "rec_production")
RUN_CFG = os.environ.get("MPIR_RUN_CFG", "rec")
PROD = ROOT / "hbm" / "results" / "radius" / f"{RUN}_draws.npz"
PROD_JSON = ROOT / "hbm" / "results" / "radius" / f"{RUN}.json"
TABLE = ROOT / "data" / "curated" / "isochrone_test_table.csv"
EXTRA = ROOT / "iso" / "results" / "extra_stars.csv"
_SUF = "" if RUN == "rec_production" else f"_{RUN_CFG}"
OUT = ROOT / "iso" / "results" / f"mkstar_loo{_SUF}"
REFITS = ROOT / "iso" / "results" / f"refits{_SUF}"
K_BAD = 0.7
N_CHAINS = 4
LN10 = np.log(10.0)
NPRED = 8000
# exact refits that are always done (see docstring); label -> (drop_systems, drop_stars, test star_ids)
FORCED = {
    "Gl_65": (["Gl 65 AB"], [], ["Gl 65 AB:A", "Gl 65 AB:B"]),
    "GJ_15": ([], ["Gl 15A", "Gl 15B"], ["Gl 15A", "Gl 15B"]),
    "40_Eri_C": ([], ["Gl 166 C"], ["Gl 166 C"]),
    "61_Cyg_B": ([], ["Gl 820B"], ["Gl 820B"]),
}


def load_prod():
    z = np.load(PROD)
    return {k: z[k] for k in z.files}


def _cfg():
    from hbm.model import ModelConfig
    return ModelConfig(relation="bern", bern_degree=7, scatter_mode="per_star")


# ------------------------------------------------------------------------------------------- binary likelihood
def cmd_binll(a):
    from hbm.data import load_csv
    from hbm.loo.common import global_draws, integrated_loglik, INPUT
    P = load_prod()
    S = len(P["sigma0"])
    sl = np.array_split(np.arange(S), a.nparts)[a.part]
    d, df = load_csv(str(INPUT))
    assert df.system.tolist() == json.load(open(PROD_JSON)).get("systems", df.system.tolist())
    g = global_draws({k: P[k][sl] for k in ("c_ref", "delta", "sigma0", "tau_gaia")}, _cfg())
    t0 = time.time()
    ll, se = integrated_loglik(d, _cfg(), g, M=a.nmc, return_se=True, chunk=2)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"binll_part{a.part}.npz", ll=ll, se=se.astype(np.float32), idx=sl,
                        systems=np.array(df.system.tolist()))
    print(f"part {a.part}: {len(sl)} draws x {ll.shape[1]} binaries in {(time.time() - t0) / 60:.1f} min; "
          f"MC se max {se.max():.3f}, q99 {np.quantile(se, 0.99):.3f}", flush=True)


def psis(ll):
    """PSIS-LOO (ArviZ): ll (S, N), S = 4 chains x draws in chain order -> (elpd_i, k_i, log weights (S, N))."""
    import arviz as az
    S = ll.shape[0]
    arr = ll.reshape(N_CHAINS, S // N_CHAINS, -1)
    idata = az.from_dict(log_likelihood={"y": arr}, posterior={"dummy": np.zeros(arr.shape[:2])})
    lo = az.loo(idata, pointwise=True)
    lw, k = az.psislw(-ll.T)                    # (N, S) smoothed log weights, normalised
    return np.asarray(lo.loo_i), np.asarray(lo.pareto_k), np.asarray(lw).T


def cmd_psis(a):
    P = load_prod()
    prod = json.load(open(PROD_JSON))
    parts = sorted(OUT.glob("binll_part*.npz"))
    zs = [np.load(p) for p in parts]
    order = np.argsort(np.concatenate([z["idx"] for z in zs]))
    llb = np.concatenate([z["ll"] for z in zs])[order]
    seb = np.concatenate([z["se"] for z in zs])[order]
    systems = list(zs[0]["systems"])
    assert llb.shape[0] == len(P["sigma0"]), "binary log likelihood does not cover all draws"
    lls = P["ll_singles"].astype(float)
    stars = prod["stars"]
    ok = np.isfinite(lls).all(0)
    res = {}
    for kind, ll, names in (("binary", llb, systems), ("single", lls[:, ok], [s for s, o in zip(stars, ok) if o])):
        elpd, k, lw = psis(ll)
        for j, n in enumerate(names):
            res[n] = dict(kind=kind, k=float(k[j]), elpd=float(elpd[j]))
        np.savez_compressed(OUT / f"psis_{kind}.npz", lw=lw.astype(np.float32), k=k, elpd=elpd, names=np.array(names))
    json.dump(res, open(OUT / "psis_summary.json", "w"), indent=1)
    bad = {n: v for n, v in res.items() if v["k"] > K_BAD}
    print(f"binaries: k max {max(v['k'] for v in res.values() if v['kind'] == 'binary'):.2f}; "
          f"singles: k max {max(v['k'] for v in res.values() if v['kind'] == 'single'):.2f}")
    print("MC error of the binary log likelihood: max", float(seb.max()), " q99", float(np.quantile(seb, 0.99)))
    print("k > 0.7:", {n: round(v["k"], 2) for n, v in bad.items()})


def refit_jobs():
    res = json.load(open(OUT / "psis_summary.json"))
    jobs = dict(FORCED)
    for n, v in res.items():
        if v["k"] > K_BAD:
            lab = n.replace(" ", "_").replace("+", "p")
            if v["kind"] == "binary":
                if n not in sum((j[0] for j in jobs.values()), []):
                    jobs[lab] = ([n], [], [f"{n}:A", f"{n}:B"])
            elif n not in sum((j[1] for j in jobs.values()), []):
                jobs[lab] = ([], [n], [n])
    return jobs


def cmd_refits(a):
    for lab, (sysd, stard, _) in refit_jobs().items():
        args = " ".join([f'--drop-system "{s}"' for s in sysd] + [f'--drop-star "{s}"' for s in stard])
        print(f".venv-hbm/bin/python -m hbm.run_radius {RUN_CFG} --warmup 1500 --samples 3000 --target-accept 0.98 "
              f"--suffix _loo_{lab} --out {REFITS.relative_to(ROOT)} {args}")


# ------------------------------------------------------------------------------------------------- prediction
def _coeffs(P):
    """Power-series coefficients of f and g in (M_K - 7.5), per draw (exact conversion of the Bernstein form)."""
    from hbm import relation as R
    from hbm.radius import gbasis_of, RadiusConfig
    from hbm.model import _basis
    a = R.b_to_a(_basis(_cfg()).to_b(P["c_ref"], P["delta"]))
    r = R.b_to_a(gbasis_of(RadiusConfig()).to_b(P["c_ref_R"], P["delta_R"]))
    return a, r


def _poly(mk, c):
    x = mk - 7.5
    out = np.zeros_like(mk)
    for i in range(c.shape[1] - 1, -1, -1):
        out = out * x + c[:, i]
    return out


def predict_samples(plx, eplx, ks, eks, coeffs, P, w=None, n=NPRED, seed=0):
    """The mkstar Monte Carlo on (re)weighted draws. Returns dict of arrays: plx, mk, lnM, lnR, lnrho."""
    a, r = coeffs
    rng = np.random.default_rng(seed)
    S = len(P["sigma0"])
    j = rng.choice(S, n, p=w) if w is not None else rng.integers(0, S, n)
    p = plx + eplx * rng.standard_normal(n)
    mk = ks + eks * rng.standard_normal(n) + 5 * np.log10(p / 100.0)
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    rho = P["rho_MR"][j]
    lnM = LN10 * _poly(mk, a[j]) + P["sigma0"][j] * z1
    lnR = LN10 * _poly(mk, r[j]) + P["sigma_R"][j] * (rho * z1 + np.sqrt(1 - rho ** 2) * z2)
    return dict(plx=p, mk=mk, lnM=lnM, lnR=lnR, lnrho=lnM - 3 * lnR)


def _refit_draws(lab):
    z = np.load(REFITS / f"{RUN_CFG}_loo_{lab}_draws.npz")
    return {k: z[k] for k in ("c_ref", "delta", "c_ref_R", "delta_R", "sigma0", "sigma_R", "rho_MR")}


def _save(path, d):
    np.savez_compressed(path, **{f"{sid}|{k}": v.astype(np.float32) for sid, s in d.items() for k, v in s.items()})


def cmd_predict(a):
    from scipy.special import softmax
    T = pd.read_csv(TABLE, comment="#")
    P = load_prod()
    C = _coeffs(P)
    ps = {k: np.load(OUT / f"psis_{k}.npz") for k in ("binary", "single")}
    idx = {k: {n: i for i, n in enumerate(v["names"])} for k, v in ps.items()}
    jobs = refit_jobs()
    by_star = {s: lab for lab, (_, _, ts) in jobs.items() for s in ts}
    out, info, cache = {}, [], {}
    for t, row in enumerate(T.itertuples()):
        lab = by_star.get(row.star_id)
        if lab is not None:
            if not (REFITS / f"{RUN_CFG}_loo_{lab}_draws.npz").exists():
                print("missing refit", lab, "for", row.star_id)
                continue
            if lab not in cache:
                D = _refit_draws(lab)
                cache[lab] = (D, _coeffs(D))
            D, CC = cache[lab]
            s = predict_samples(row.plx, row.e_plx, row.Ks, row.e_Ks, CC, D, seed=t)
            how, k = f"exact refit ({lab})", np.nan
            kk = json.load(open(OUT / "psis_summary.json"))
            nm = row.system if row.kind == "binary" else row.star_id
            k = kk.get(nm, {}).get("k", np.nan)
        else:
            kind = "binary" if row.kind == "binary" else "single"
            name = row.system if kind == "binary" else row.star_id
            if name not in idx[kind]:
                print("not scored:", row.star_id)
                continue
            i = idx[kind][name]
            w = softmax(ps[kind]["lw"][:, i].astype(float))
            s = predict_samples(row.plx, row.e_plx, row.Ks, row.e_Ks, C, P, w=w, seed=t)
            how, k = "PSIS", float(ps[kind]["k"][i])
        out[row.star_id] = s
        info.append(dict(star_id=row.star_id, how=how, pareto_k=k))
    _save(OUT / "mkstar_loo_samples.npz", out)
    pd.DataFrame(info).to_csv(OUT / "mkstar_loo_how.csv", index=False)
    # full-data (not held out) predictions, for the relation-versus-isochrone comparison, incl. the extra stars
    full = {r.star_id: predict_samples(r.plx, r.e_plx, r.Ks, r.e_Ks, C, P, seed=10_000 + t)
            for t, r in enumerate(T.itertuples())}
    if EXTRA.exists():
        X = pd.read_csv(EXTRA)
        full.update({r.star_id: predict_samples(r.plx, r.e_plx, r.Ks, r.e_Ks, C, P, seed=50_000 + t)
                     for t, r in enumerate(X.itertuples())})
    _save(OUT / "mkstar_full_samples.npz", full)
    print(pd.DataFrame(info).how.value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["binll", "psis", "refits", "predict"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=4)
    ap.add_argument("--nmc", type=int, default=32768)
    a = ap.parse_args()
    dict(binll=cmd_binll, psis=cmd_psis, refits=cmd_refits, predict=cmd_predict)[a.cmd](a)
