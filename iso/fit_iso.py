"""Isochrone fits of single stars with the MIST and DSEP grids (isochrones package machinery + emcee).

Usage (.venv-iso; ISOCHRONES=<project>/iso/grids is set automatically):
  python -I iso/fit_iso.py check                       # setup checks (GJ 699, GJ 15 A, GJ 411) + native-package cross-check
  python -I iso/fit_iso.py run [--procs 8] [--only test|extra|flat]
Writes iso/results/isofits/<grid>_<tier>_<prior>/<star>.npz  (posterior samples and diagnostics).

Model, per star (binary components are fitted one at a time, exactly like single stars):
  parameters  eep (index of the grid's mass axis; iso/grids.py), log10 age, [Fe/H] (initial, the grid axis),
              distance d.  Extinction fixed at A_V = 0.
  grid        mass, radius, Teff, surface [Fe/H], absolute Ks: isochrones.interp.DFInterpolator (the package's own
              trilinear interpolator) on the re-sampled grid of iso/grids.py. MIST Ks from the package's MIST
              bolometric corrections; DSEP Ks from DSEP's own synthetic photometry.
  likelihood  Ks_obs ~ N(Ks_abs + 5 log10(d/10), e_Ks);  plx_obs ~ N(1000/d, e_plx);
              [Fe/H]_obs ~ N(surface [Fe/H], e_feh) if measured;  iso-full adds Teff_obs ~ N(Teff, e_Teff).
  priors      (isochrones package defaults unless stated)
              mass: ChabrierPrior (log-normal, m_c = 0.079, sigma = 0.69 below 1 Msun), through the package's
                    EEP-prior construction p(eep) = p_M(M(eep)) dM/deep;   variant "flat": flat in mass (0.05-2 Msun)
              age: flat in age between 1 and 13 Gyr (user decision; not the package default);
              [Fe/H]: FehPrior (package default, local disk + 0.1% halo);  distance: DistancePrior (~d^2, package
              default).  Package priors are tabulated once on fine grids and interpolated (checked to 1e-6).
  sampler     emcee (package dependency), 32 walkers, 1500 burn-in + 3000 steps, thinned by 5 -> 19200 samples.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ISOCHRONES", str(ROOT / "iso" / "grids"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
sys.path.insert(0, str(ROOT / "iso"))
import argparse, json, re, time, warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
TABLE = ROOT / "data" / "curated" / "isochrone_test_table.csv"
EXTRA = ROOT / "iso" / "results" / "extra_stars.csv"
OUT = ROOT / "iso" / "results" / "isofits"
AGE_LO, AGE_HI = np.log10(1e9), np.log10(13e9)
COLS = ["mass", "radius", "Teff", "logg", "feh", "Ks_abs", "dm_deep"]
NWALK, NBURN, NSTEP, THIN = 32, 1500, 3000, 5

_GRIDS = {}


def grid(name):
    if name not in _GRIDS:
        from isochrones.interp import DFInterpolator
        import grids as G
        df = G.load_grid(name)[COLS]
        _GRIDS[name] = (DFInterpolator(df), df)
    return _GRIDS[name]


class Tab:
    """A package prior tabulated on a fine grid (vectorised evaluation of the identical function)."""
    def __init__(self, prior, lo, hi, n=20001, log=False):
        self.x = np.geomspace(lo, hi, n) if log else np.linspace(lo, hi, n)
        self.lo, self.hi = lo, hi
        v = np.array([prior.lnpdf(float(t)) for t in self.x])
        self.y = np.where(np.isfinite(v), v, -1e30)

    def __call__(self, x):
        out = np.interp(x, self.x, self.y)
        return np.where((x >= self.lo) & (x <= self.hi), out, -np.inf)


_PRI = {}


def priors():
    if not _PRI:
        from isochrones.priors import ChabrierPrior, FehPrior, DistancePrior, FlatPrior
        _PRI["chabrier"] = Tab(ChabrierPrior(), 0.05, 2.0, log=True)
        _PRI["flat"] = Tab(FlatPrior((0.05, 2.0)), 0.05, 2.0, log=True)
        _PRI["feh"] = Tab(FehPrior(), -2.5, 0.6)
        _PRI["dist"] = Tab(DistancePrior(), 0.5, 1000.0, log=True)
    return _PRI


def lnpost_factory(star, gname, tier, mprior):
    interp, _ = grid(gname)
    P = priors()
    pm = P[mprior]
    Ks, eKs, plx, eplx = star["Ks"], star["e_Ks"], star["plx"], star["e_plx"]
    feh_obs = star.get("feh", np.nan)
    efeh = star.get("e_feh", np.nan)
    use_feh = np.isfinite(feh_obs) and np.isfinite(efeh)
    use_T = tier == "full"
    T_obs, eT = star.get("Teff", np.nan), star.get("e_Teff", np.nan)
    if use_T:
        assert np.isfinite(T_obs) and np.isfinite(eT)

    def lnpost(p):
        p = np.atleast_2d(p)
        eep, age, feh, d = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        out = np.full(len(p), -np.inf)
        ok = (age >= AGE_LO) & (age <= AGE_HI) & (d > 0)
        if not ok.any():
            return out
        v = interp([age[ok], feh[ok], eep[ok]], COLS)
        mass, Teff, fs, MK, dm = v[:, 0], v[:, 2], v[:, 4], v[:, 5], v[:, 6]
        lp = pm(mass) + np.log(dm) + age[ok] * np.log(10.0) + P["feh"](feh[ok]) + P["dist"](d[ok])
        ll = -0.5 * ((Ks - MK - 5 * np.log10(d[ok] / 10.0)) / eKs) ** 2 - 0.5 * ((plx - 1000.0 / d[ok]) / eplx) ** 2
        if use_feh:
            ll = ll - 0.5 * ((feh_obs - fs) / efeh) ** 2
        if use_T:
            ll = ll - 0.5 * ((T_obs - Teff) / eT) ** 2
        r = lp + ll
        out[ok] = np.where(np.isfinite(r), r, -np.inf)
        return out
    return lnpost


def initial(star, gname, rng):
    _, df = grid(gname)
    feh0 = star["feh"] if np.isfinite(star.get("feh", np.nan)) else -0.05
    lv = df.index.levels[1]
    feh0 = float(np.clip(feh0, lv.min() + 0.01, lv.max() - 0.01))     # start inside the grid
    interp, _ = grid(gname)
    e = np.arange(0, 310, 0.25)
    mk = star["Ks"] + 5 * np.log10(star["plx"] / 100.0)
    best = None
    for a0 in (9.5, 9.7, 9.9, 9.2):
        v = interp([np.full(len(e), a0), np.full(len(e), feh0), e], COLS)
        res = np.abs(v[:, 5] - mk)
        if np.isfinite(res).any():
            i = np.nanargmin(res)
            if best is None or res[i] < best[0]:
                best = (res[i], e[i], a0)
    _, e0, a0 = best
    p0 = np.column_stack([e0 + rng.normal(0, 1.0, NWALK), a0 + rng.normal(0, 0.03, NWALK),
                          feh0 + rng.normal(0, 0.03, NWALK), 1000.0 / star["plx"] * (1 + rng.normal(0, 1e-3, NWALK))])
    return p0


def fit_star(star, gname, tier, mprior, seed=0):
    import emcee
    rng = np.random.default_rng(seed)
    lnp = lnpost_factory(star, gname, tier, mprior)
    p0 = initial(star, gname, rng)
    for _ in range(20):                                  # walkers must start at finite posterior
        bad = ~np.isfinite(lnp(p0))
        if not bad.any():
            break
        good = p0[~bad]
        if len(good) == 0:
            p0[:, 0] += rng.normal(0, 3, NWALK)
            continue
        p0[bad] = good[rng.integers(0, len(good), bad.sum())] * (1 + rng.normal(0, 1e-4, (bad.sum(), 4)))
    sm = emcee.EnsembleSampler(NWALK, 4, lnp, vectorize=True)
    st = sm.run_mcmc(p0, NBURN, progress=False)
    sm.reset()
    sm.run_mcmc(st, NSTEP, progress=False)
    ch = sm.get_chain(thin=THIN, flat=True)
    try:
        tau = sm.get_autocorr_time(tol=0)
    except Exception:
        tau = np.full(4, np.nan)
    interp, _ = grid(gname)
    v = interp([ch[:, 1], ch[:, 2], ch[:, 0]], COLS)
    mk_model = v[:, 5]
    mk_obs = star["Ks"] + 5 * np.log10(star["plx"] / 100.0)
    res = dict(mass=v[:, 0], radius=v[:, 1], Teff=v[:, 2], logg=v[:, 3], feh_surf=v[:, 4], MK_model=mk_model,
               eep=ch[:, 0], log_age=ch[:, 1], feh=ch[:, 2], distance=ch[:, 3])
    res["density"] = res["mass"] / res["radius"] ** 3
    diag = dict(acc=float(np.mean(sm.acceptance_fraction)), tau_max=float(np.nanmax(tau)),
                n_eff=float(NSTEP * NWALK / np.nanmax(tau)) if np.isfinite(np.nanmax(tau)) else np.nan,
                mk_resid_sigma=float((np.median(mk_model) - mk_obs) / np.hypot(star["e_Ks"], 2.17 * star["e_plx"] / star["plx"])),
                frac_nan=float(np.mean(~np.isfinite(v[:, 0]))))
    return res, diag


def safe(s):
    return re.sub(r"[^A-Za-z0-9+_.-]", "_", s)


def _job(args):
    star, gname, tier, mprior = args
    od = OUT / f"{gname}_{tier}_{mprior}"
    f = od / f"{safe(star['star_id'])}.npz"
    if f.exists():
        return None
    t0 = time.time()
    try:
        res, diag = fit_star(star, gname, tier, mprior, seed=abs(hash(star["star_id"])) % 2**31)
    except Exception as e:                                     # noqa
        return dict(star_id=star["star_id"], grid=gname, tier=tier, prior=mprior, error=repr(e))
    diag.update(star_id=star["star_id"], grid=gname, tier=tier, prior=mprior, seconds=time.time() - t0)
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, diag=json.dumps(diag), **{k: v.astype(np.float32) for k, v in res.items()})
    return diag


def stars_from(path):
    T = pd.read_csv(path, comment="#")
    keep = ["star_id", "Ks", "e_Ks", "plx", "e_plx", "feh", "e_feh", "Teff", "e_Teff", "MK_obs"]
    return [{k: (r[k] if k == "star_id" else float(r[k])) for k in keep if k in r} for _, r in T.iterrows()]


# the flat-mass-prior subset: 30 truth stars spread over M_K (fixed list chosen by rank, reproducible)
def flat_subset(stars):
    T = pd.read_csv(TABLE, comment="#")
    T = T[(T.MK_obs <= 10.5) & T.truth_set.str.contains("bin_ind|C")].sort_values("MK_obs")
    ids = T.star_id.to_numpy()[np.linspace(0, len(T) - 1, 30).round().astype(int)]
    return [s for s in stars if s["star_id"] in set(ids)]


def jobs(only=None):
    test = stars_from(TABLE)
    J = []
    if only in (None, "test"):
        for g in ("mist", "dsep"):
            for s in test:
                J.append((s, g, "MK", "chabrier"))
                if np.isfinite(s.get("Teff", np.nan)):
                    J.append((s, g, "full", "chabrier"))
    if only in (None, "flat"):
        for g in ("mist", "dsep"):
            for s in flat_subset(test):
                J.append((s, g, "MK", "flat"))
    if only in (None, "extra") and EXTRA.exists():
        for g in ("mist", "dsep"):
            for s in stars_from(EXTRA):
                J.append((s, g, "MK", "chabrier"))
                if np.isfinite(s.get("Teff", np.nan)):
                    J.append((s, g, "full", "chabrier"))
    return J


def cmd_run(a):
    from multiprocessing import Pool
    J = jobs(a.only)
    print(len(J), "jobs", flush=True)
    log = open(OUT.parent / f"isofits_log_{a.only or 'all'}.jsonl", "a")
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, d in enumerate(pool.imap_unordered(_job, J, chunksize=2)):
            if d is not None:
                log.write(json.dumps(d) + "\n"); log.flush()
            if i % 50 == 0:
                print(i, f"{(time.time() - t0) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------------------------- setup checks
CHECK = {   # label: star_id in the test table (observables as used in production)
    "GJ 699": "Gl 699", "GJ 15 A": "Gl 15A", "GJ 411": "Gl 411"}


def cmd_check(a):
    T = pd.read_csv(TABLE, comment="#").set_index("star_id")
    rows = []
    for lab, sid in CHECK.items():
        r = T.loc[sid]
        star = dict(star_id=sid, Ks=r.Ks, e_Ks=r.e_Ks, plx=r.plx, e_plx=r.e_plx, feh=r.feh, e_feh=r.e_feh,
                    Teff=r.Teff, e_Teff=r.e_Teff)
        for g in ("mist", "dsep"):
            for tier in ("MK", "full"):
                res, diag = fit_star(star, g, tier, "chabrier", seed=1)
                q = lambda x: np.nanpercentile(x, [16, 50, 84])
                m, R, T_ = q(res["mass"]), q(res["radius"]), q(res["Teff"])
                rows.append(dict(star=lab, grid=g, tier=tier, M=m[1], eM=(m[2] - m[0]) / 2, R=R[1], eR=(R[2] - R[0]) / 2,
                                 Teff=T_[1], age=np.median(10 ** (res["log_age"] - 9)), acc=diag["acc"],
                                 tau=diag["tau_max"], mk_resid=diag["mk_resid_sigma"]))
    out = pd.DataFrame(rows)
    # cross-check against the package's native StarModel log posterior (MIST EEP grid, its own priors) at the
    # same physical point: the likelihood terms must agree (priors differ by construction: eep axes differ)
    from isochrones import get_ichrone
    from isochrones.starmodel import BasicStarModel
    ic = get_ichrone("mist", bands=["K"])
    r = T.loc["Gl 699"]
    mod = BasicStarModel(ic, K=(r.Ks, r.e_Ks), parallax=(r.plx, r.e_plx), feh=(r.feh, r.e_feh))
    cmp_rows = []
    for eep_n in (240.0, 250.0, 260.0):
        pars = np.array([eep_n, 9.7, r.feh, 1000 / r.plx, 0.0])
        ll_pkg = mod.lnlike(pars)
        mass_n = ic.interp_value([eep_n, 9.7, r.feh], ["mass"]).squeeze()
        _, _, _, mk_n = ic.interp_mag(pars, ["K"])
        # same mass on our mass axis
        interp, df = grid("mist")
        e = np.arange(0, 310, 0.01)
        v = interp([np.full(len(e), 9.7), np.full(len(e), r.feh), e], COLS)
        j = np.nanargmin(np.abs(v[:, 0] - mass_n))
        dmod = 5 * np.log10(1000 / r.plx / 10.0)
        cmp_rows.append(dict(eep_native=eep_n, mass=float(mass_n), MK_native=float(np.ravel(mk_n)[0]) - dmod,
                             MK_ours=float(v[j, 5]), feh_native=float(ic.interp_value([eep_n, 9.7, r.feh], ["feh"]).squeeze()),
                             feh_ours=float(v[j, 4]), lnlike_native=float(ll_pkg)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT.parent / "setup_checks.csv", index=False)
    pd.DataFrame(cmp_rows).to_csv(OUT.parent / "setup_native_crosscheck.csv", index=False)
    print(out.round(4).to_string())
    print(pd.DataFrame(cmp_rows).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    dict(check=cmd_check, run=cmd_run)[a.cmd](a)
