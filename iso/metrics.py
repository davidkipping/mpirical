"""Metrics, tables and figures of the mkstar-versus-isochrone test.

Usage: PYTHONPATH=. .venv-hbm/bin/python -m iso.metrics
Inputs: data/curated/isochrone_test_table.csv, iso/results/mkstar_loo/*.npz, iso/results/isofits/*/*.npz
Outputs: iso/results/metrics/*.csv, *.md and iso/results/figures/*.png

Per star and method, every predictive sample s carries its own parallax p_s (mkstar: its parallax draw; isochrone:
1000 / its distance). The truth is rescaled to that parallax, y_s = y_obs (p_s / p_obs)^k (masses k = -3, radii
k = -1, densities of binary components k = 0, of type F singles k = +3), and the residual r_s = ln pred_s - ln y_s
is formed. So the parallax error, which the prediction and the truth share, is counted once and correctly.
With e = the truth's own (parallax-free) error in ln y:
  residual   = median_s r_s                                   (ln(pred/true))
  quoted err = half the 16-84% width of ln pred
  z          = residual / sqrt(var_s r_s + e^2)
  PIT        = mean_s Phi(-r_s / e)    (probability that a draw of "prediction + truth noise" lies below the truth)
  in 68% (95%) interval: |PIT - 0.5| < 0.34 (0.475)
  log score  = ln mean_s N(r_s | 0, sqrt(e^2 + h^2)),  h = 1.06 sd(r) n^(-1/5) (kernel smoothing of the samples);
               a density in ln y, so it is comparable between methods for the same star.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "iso" / "results"
# Which mkstar fit to score (see iso/mkstar_loo.py). For a fit with an interferometric jitter sigma_C and/or a
# Teff-error scale s_Terr, the measured radii are given the same error model the fit found: sigma_C is added in
# quadrature to every interferometric radius error and the Teff part of every flux-radius error is scaled by s_Terr
# (posterior means). Defaults reproduce the first analysis (rec_production, quoted errors).
import os
RUN = os.environ.get("MPIR_RUN", "rec_production")
RUN_CFG = os.environ.get("MPIR_RUN_CFG", "rec")
_SUF = "" if RUN == "rec_production" else f"_{RUN_CFG}"
MET = RES / f"metrics{_SUF}"
FIG = RES / f"figures{_SUF}"
MKSTAR_DIR = RES / f"mkstar_loo{_SUF}"
TABLE = ROOT / "data" / "curated" / "isochrone_test_table.csv"
MK_MAX = 10.5                                   # mkstar's recommended range (user decision)
METHODS = ["mkstar", "mist_MK", "dsep_MK", "mist_full", "dsep_full"]
LABEL = {"mkstar": "M-pirical (held out)", "mist_MK": "MIST iso-MK", "dsep_MK": "DSEP iso-MK",
         "mist_full": "MIST iso-full", "dsep_full": "DSEP iso-full", "mist_MK_flat": "MIST iso-MK, flat mass prior",
         "dsep_MK_flat": "DSEP iso-MK, flat mass prior"}
COL = {"mkstar": "#222222", "mist_MK": "#1f77b4", "dsep_MK": "#d62728", "mist_full": "#6baed6", "dsep_full": "#fc9272",
       "mist_MK_flat": "#2ca02c", "dsep_MK_flat": "#9467bd"}
RESID_SIG = 3.0                                 # grid-coverage criterion (see coverage())


def safe(s):
    return re.sub(r"[^A-Za-z0-9+_.-]", "_", s)


# ------------------------------------------------------------------------------------------------ loading
_MK = {}


def mk_samples(kind="loo"):
    if kind not in _MK:
        z = np.load(MKSTAR_DIR / f"mkstar_{kind}_samples.npz")
        d = {}
        for k in z.files:
            sid, q = k.rsplit("|", 1)
            d.setdefault(sid, {})[q] = z[k].astype(float)
        for sid, s in d.items():
            s["mass"], s["radius"], s["density"] = np.exp(s["lnM"]), np.exp(s["lnR"]), np.exp(s["lnrho"])
        _MK[kind] = d
    return _MK[kind]


def iso_samples(method, sid):
    g, tier, *pr = method.split("_")
    prior = "flat" if pr == ["flat"] else "chabrier"
    f = RES / "isofits" / f"{g}_{tier}_{prior}" / f"{safe(sid)}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    s = {k: z[k].astype(float) for k in ("mass", "radius", "density", "distance")}
    ok = np.isfinite(s["mass"])
    s = {k: v[ok] for k, v in s.items()}
    s["plx"] = 1000.0 / s["distance"]
    s["diag"] = json.loads(str(z["diag"]))
    return s


def samples(method, sid):
    if method == "mkstar":
        return mk_samples("loo").get(sid)
    if method == "relation":
        return mk_samples("full").get(sid)
    return iso_samples(method, sid)


def covered(method, sid):
    """A grid covers a star if its fit reproduces the observed M_K: |median model M_K - observed| < 3 sigma
    (sigma from Ks and parallax). Stars fainter than a grid's lowest mass fail this."""
    if method in ("mkstar", "relation"):
        return True
    s = iso_samples(method, sid)
    return s is not None and abs(s["diag"]["mk_resid_sigma"]) < RESID_SIG and len(s["mass"]) > 100


# ------------------------------------------------------------------------------------------------ scoring
def score(r, e):
    """r: residual samples ln(pred/true) at each sample's parallax; e: truth error (ln). -> dict of metrics."""
    r = r[np.isfinite(r)]
    n = len(r)
    sd = np.std(r)
    h = 1.06 * sd * n ** -0.2
    s2 = e ** 2 + h ** 2
    lp = np.logaddexp.reduce(-0.5 * r ** 2 / s2) - np.log(n) - 0.5 * np.log(2 * np.pi * s2)
    pit = float(np.mean(norm.cdf(-r / e))) if e > 0 else float(np.mean(r < 0))
    q16, q84 = np.percentile(r, [16, 84])
    return dict(resid=float(np.median(r)), sd_r=float(sd), z=float(np.median(r) / np.sqrt(sd ** 2 + e ** 2)),
                pit=pit, in68=abs(pit - 0.5) < 0.34, in95=abs(pit - 0.5) < 0.475, lpd=float(lp))


def per_star(T, method, quantity):
    """Rows of per-star metrics for a truth quantity: M (individual masses), Mtot (system totals), R_C, R_B, rho."""
    rows = []
    if quantity == "Mtot":
        sysT = T[T.truth_set == "bin_tot"].groupby("system")
        for sysname, g in sysT:
            if len(g) != 2 or g.MK_obs.max() > MK_MAX:
                continue
            a, b = (samples(method, sid) for sid in g.star_id)
            if a is None or b is None or not all(covered(method, sid) for sid in g.star_id):
                continue
            n = min(len(a["mass"]), len(b["mass"]))
            pred = np.log(a["mass"][:n] + b["mass"][:n])
            p = 0.5 * (a["plx"][:n] + b["plx"][:n])
            r0 = g.iloc[0]
            y = r0.lnMtot_true - 3.0 * np.log(p / r0.plx)
            d = score(pred - y, r0.e_lnMtot_true)
            d.update(star_id=sysname, MK=float(g.MK_obs.max()), feh=r0.feh, quoted=float(0.5 * np.diff(np.percentile(pred, [16, 84]))[0]),
                     true=float(np.exp(r0.lnMtot_true)), pred=float(np.exp(np.median(pred))))
            rows.append(d)
        return pd.DataFrame(rows)
    key, ekey, kp, var = dict(M=("lnM_true", "e_lnM_true", "k_plx_M", "mass"),
                              R_C=("lnR_C_true", "e_lnR_C_true", "k_plx_R", "radius"),
                              R_B=("lnR_B_true", "e_lnR_B_true", "k_plx_R", "radius"),
                              rho=("lnrho_true", "e_lnrho_true", "k_plx_rho", "density"))[quantity]
    sub = T[np.isfinite(T[key]) & (T.MK_obs <= MK_MAX)]
    for _, t in sub.iterrows():
        s = samples(method, t.star_id)
        if s is None or not covered(method, t.star_id):
            continue
        k = t[kp]
        if quantity == "M" and t.kind == "single":
            k = 0.0                            # published (type F) masses are taken as fixed numbers
        pred = np.log(s[var])
        y = t[key] + k * np.log(s["plx"] / t.plx)
        d = score(pred - y, t[ekey])
        d.update(star_id=t.star_id, MK=t.MK_obs, feh=t.feh, quoted=float(0.5 * np.diff(np.percentile(pred, [16, 84]))[0]),
                 true=float(np.exp(t[key])), pred=float(np.exp(np.median(pred))), overlap=bool(t.teff_calib_overlap),
                 kind=t.kind)
        rows.append(d)
    return pd.DataFrame(rows)


def summarize(df):
    if df is None or len(df) == 0:
        return {}
    r = df.resid.to_numpy()
    med = np.median(r)
    slope = np.polyfit(df.MK, r, 1)[0] if len(df) > 3 else np.nan
    fe = df.feh.to_numpy(float)
    okf = np.isfinite(fe)
    sl_fe = np.polyfit(fe[okf], r[okf], 1)[0] if okf.sum() > 5 and np.ptp(fe[okf]) > 0.2 else np.nan
    return dict(N=len(df), bias=float(med), bias_pct=float(100 * np.expm1(med)),
                rms_robust=float(1.4826 * np.median(np.abs(r - med))), rms=float(np.sqrt(np.mean(r ** 2))),
                slope_MK=float(slope), slope_feh=float(sl_fe),
                z_sd_robust=float(1.4826 * np.median(np.abs(df.z - np.median(df.z)))),
                cov68=float(df.in68.mean()), cov95=float(df.in95.mean()), quoted_med=float(np.median(df.quoted)),
                lpd_sum=float(df.lpd.sum()))


def compare(T, methods, quantity, ref="mkstar", subset=None):
    """Per-method summaries on the stars that every method in `methods` can score; log-score differences vs ref."""
    per = {m: per_star(T, m, quantity) for m in methods}
    common = set.intersection(*[set(p.star_id) for p in per.values() if len(p)]) if all(len(p) for p in per.values()) else set()
    if subset is not None:
        common &= set(subset)
    out = {}
    for m, p in per.items():
        q = p[p.star_id.isin(common)].sort_values("star_id").reset_index(drop=True)
        per[m] = q
        out[m] = summarize(q)
    for m in methods:
        if m == ref or not len(per[m]):
            continue
        dlt = per[m].lpd.to_numpy() - per[ref].lpd.to_numpy()
        out[m]["dlpd_vs_ref"] = float(dlt.sum())
        out[m]["dlpd_se"] = float(np.sqrt(len(dlt)) * np.std(dlt, ddof=1)) if len(dlt) > 1 else np.nan
        out[m]["frac_ref_better"] = float(np.mean(dlt < 0))
        out[m]["dlpd_median"] = float(np.median(dlt))
    return out, per, sorted(common)


# ------------------------------------------------------------------------------------------------ figures
def fig_residuals(per_by_q, fname):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    qs = [q for q in ("M", "Mtot", "R_C", "R_B") if q in per_by_q]
    meths = [m for m in METHODS if any(m in per_by_q[q] for q in qs)]
    fig, ax = plt.subplots(len(qs), len(meths), figsize=(3.0 * len(meths), 2.4 * len(qs)), sharex=True, sharey="row",
                           squeeze=False)
    names = dict(M="individual mass", Mtot="total mass", R_C="radius (interferometry)", R_B="radius (bolometric flux)")
    for i, q in enumerate(qs):
        for j, m in enumerate(meths):
            a = ax[i, j]
            p = per_by_q[q].get(m)
            a.axhline(0, color="0.6", lw=0.8)
            if p is not None and len(p):
                e = np.abs(p.resid / np.where(p.z != 0, p.z, np.nan))
                a.errorbar(p.MK, 100 * p.resid, yerr=100 * e, fmt="o", ms=3, color=COL[m], ecolor=COL[m], alpha=0.7, lw=0.6)
                s = summarize(p)
                a.text(0.03, 0.95, f"N={s['N']} bias {100 * s['bias']:+.1f}%\nrms {100 * s['rms_robust']:.1f}%",
                       transform=a.transAxes, va="top", fontsize=7)
            if i == 0:
                a.set_title(LABEL[m], fontsize=9)
            if j == 0:
                a.set_ylabel(f"ln(pred/true) [%]\n{names[q]}", fontsize=8)
            if i == len(qs) - 1:
                a.set_xlabel("$M_K$")
    for a in ax.ravel():
        a.set_ylim(-30, 30)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=140)
    plt.close(fig)


def fig_coverage(per_by_q, fname):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    qs = [q for q in ("M", "Mtot", "R_C", "R_B") if q in per_by_q]
    fig, ax = plt.subplots(2, len(qs), figsize=(3.2 * len(qs), 5.6), squeeze=False)
    c = np.linspace(0, 1, 101)
    for j, q in enumerate(qs):
        for m, p in per_by_q[q].items():
            if not len(p):
                continue
            emp = [(np.abs(p.pit - 0.5) < cc / 2).mean() for cc in c]
            ax[0, j].plot(c, emp, color=COL[m], label=LABEL[m])
            ax[1, j].hist(p.pit, bins=np.linspace(0, 1, 11), histtype="step", color=COL[m], lw=1.3, density=True)
        ax[0, j].plot(c, c, "k:", lw=0.8)
        ax[0, j].set_title(q, fontsize=9)
        ax[0, j].set_xlabel("nominal central interval")
        ax[1, j].set_xlabel("probability integral transform")
        ax[1, j].axhline(1, color="k", ls=":", lw=0.8)
    ax[0, 0].set_ylabel("fraction of truths inside")
    ax[1, 0].set_ylabel("density")
    ax[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=140)
    plt.close(fig)


def fig_logscore(summ, fname):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = [(blk, q, m, v) for (blk, q), d in summ.items() for m, v in d.items() if "dlpd_vs_ref" in v]
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(items) + 1))
    y = np.arange(len(items))
    for i, (blk, q, m, v) in enumerate(items):
        ax.barh(i, v["dlpd_vs_ref"], xerr=v["dlpd_se"], color=COL[m], alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{q} [{blk}, N={v['N']}]: {LABEL[m]}" for blk, q, m, v in items], fontsize=7)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("summed log score, isochrone minus mkstar (negative: mkstar better)")
    ax.set_xscale("symlog", linthresh=10)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------- relation versus isochrone values
def relation_vs_iso():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = pd.read_csv(TABLE, comment="#")
    X = pd.read_csv(RES / "extra_stars.csv")
    T["sample"] = np.where(T.kind == "binary", "binary component", "radius single")
    X["sample"] = "DR4 gold single"
    A = pd.concat([T, X], ignore_index=True)
    A = A[A.MK_obs <= MK_MAX]
    full = mk_samples("full")
    rows = []
    for _, t in A.iterrows():
        rel = full.get(t.star_id)
        if rel is None:
            continue
        rv = {q: float(np.median(rel[v])) for q, v in (("M", "mass"), ("R", "radius"), ("rho", "density"))}
        for m in ("mist_MK", "dsep_MK", "mist_full", "dsep_full"):
            s = iso_samples(m, t.star_id)
            if s is None or not covered(m, t.star_id):
                continue
            d = dict(star_id=t.star_id, method=m, sample=t["sample"], MK=t.MK_obs, feh=t.feh, has_feh=np.isfinite(t.feh))
            for q, v in (("M", "mass"), ("R", "radius"), ("rho", "density")):
                d[f"rel_{q}"] = rv[q]
                d[f"iso_{q}"] = float(np.median(s[v]))
                d[f"lnratio_{q}"] = float(np.log(d[f"iso_{q}"] / rv[q]))
            # measured truths, as ln(truth/relation)
            for q, key in (("M", "lnM_true"), ("R", "lnR_C_true"), ("rho", "lnrho_true")):
                tv = t.get(key, np.nan)
                d[f"lntruth_{q}"] = float(tv - np.log(rv[q])) if np.isfinite(tv) else np.nan
            if not np.isfinite(d["lntruth_R"]) and np.isfinite(t.get("lnR_B_true", np.nan)):
                d["lntruthB_R"] = float(t.lnR_B_true - np.log(rv["R"]))
            rows.append(d)
    D = pd.DataFrame(rows)
    D.to_csv(MET / "relation_vs_isochrone_perstar.csv", index=False)
    bins = np.arange(4.0, 10.51, 0.5)
    btab = []
    for m, g in D.groupby("method"):
        for q in ("M", "R", "rho"):
            for lo in bins[:-1]:
                b = g[(g.MK >= lo) & (g.MK < lo + 0.5)]
                if len(b) < 3:
                    continue
                x = b[f"lnratio_{q}"]
                tr = b[f"lntruth_{q}"].dropna()
                btab.append(dict(method=m, quantity=q, MK_lo=lo, N=len(b), median_pct=100 * np.median(x),
                                 p16_pct=100 * np.percentile(x, 16), p84_pct=100 * np.percentile(x, 84),
                                 N_truth=len(tr), truth_median_pct=100 * np.median(tr) if len(tr) else np.nan))
    B = pd.DataFrame(btab)
    B.to_csv(MET / "relation_vs_isochrone_binned.csv", index=False)
    # [Fe/H] dependence: slope of ln(iso/relation) on [Fe/H] after removing the binned M_K trend
    ftab = []
    for m, g in D[D.has_feh].groupby("method"):
        for q in ("M", "R", "rho"):
            x = g[f"lnratio_{q}"].to_numpy()
            idx = np.digitize(g.MK, bins)
            resid = x - pd.Series(x).groupby(idx).transform("median").to_numpy()
            fe = g.feh.to_numpy()
            c = np.polyfit(fe, resid, 1)
            se = np.std(resid - np.polyval(c, fe)) / (np.std(fe) * np.sqrt(len(fe)))
            ftab.append(dict(method=m, quantity=q, N=len(g), slope_per_dex_pct=100 * c[0], se_pct=100 * se,
                             spearman=spearmanr(fe, resid).correlation))
    F = pd.DataFrame(ftab)
    F.to_csv(MET / "relation_vs_isochrone_feh.csv", index=False)
    # figures: one per method; rows M, R, rho; columns (a) 1:1, (b) ln ratio vs M_K
    names = dict(M=("mass", r"$M_\star$ [M$_\odot$]"), R=("radius", r"$R_\star$ [R$_\odot$]"),
                 rho=("density", r"$\rho_\star$ [$\rho_\odot$]"))
    for m, g in D.groupby("method"):
        fig, ax = plt.subplots(3, 2, figsize=(10, 11))
        for i, q in enumerate(("M", "R", "rho")):
            a = ax[i, 0]
            gf = g[g.has_feh]
            sc = a.scatter(gf[f"rel_{q}"], gf[f"iso_{q}"], c=gf.feh, cmap="coolwarm", vmin=-0.6, vmax=0.5, s=9)
            a.scatter(g[~g.has_feh][f"rel_{q}"], g[~g.has_feh][f"iso_{q}"], facecolor="none", edgecolor="0.4", s=9,
                      label="no [Fe/H] (prior only)")
            lim = [min(g[f"rel_{q}"].min(), g[f"iso_{q}"].min()) * 0.9, max(g[f"rel_{q}"].max(), g[f"iso_{q}"].max()) * 1.1]
            a.plot(lim, lim, "k-", lw=0.8)
            a.set_xscale("log"); a.set_yscale("log")
            a.set_xlabel(f"relation (mkstar, full production) {names[q][1]}")
            a.set_ylabel(f"{LABEL[m]} median {names[q][1]}")
            a.legend(fontsize=7, loc="upper left")
            a = ax[i, 1]
            a.scatter(gf.MK, 100 * gf[f"lnratio_{q}"], c=gf.feh, cmap="coolwarm", vmin=-0.6, vmax=0.5, s=9)
            a.scatter(g[~g.has_feh].MK, 100 * g[~g.has_feh][f"lnratio_{q}"], facecolor="none", edgecolor="0.4", s=9)
            bq = B[(B.method == m) & (B.quantity == q)]
            xc = bq.MK_lo + 0.25
            a.plot(xc, bq.median_pct, "k-", lw=1.5, label="running median (0.5 mag)")
            a.fill_between(xc, bq.p16_pct, bq.p84_pct, color="0.5", alpha=0.25, label="16-84%")
            tcol = f"lntruth_{q}"
            tt = g[np.isfinite(g[tcol])]
            a.scatter(tt.MK, 100 * tt[tcol], marker="*", s=40, color="gold", edgecolor="k", lw=0.4, zorder=5,
                      label="measured truth: ln(truth/relation)")
            if q == "R" and "lntruthB_R" in g:
                tb = g[np.isfinite(g.get("lntruthB_R", np.nan))]
                a.scatter(tb.MK, 100 * tb.lntruthB_R, marker="x", s=12, color="k", lw=0.6, zorder=4,
                          label="flux radius (secondary): ln(truth/relation)")
            a.axhline(0, color="k", lw=0.8)
            a.set_xlabel("$M_K$")
            a.set_ylabel(f"100 ln(iso/relation), {names[q][0]} [%]")
            if len(tt) >= 3:                                  # binned median of the truths, for comparison
                tb_ = tt.groupby(np.floor(tt.MK / 1.0)).agg(x=("MK", "median"), y=(tcol, "median"), n=(tcol, "size"))
                tb_ = tb_[tb_.n >= 3]
                a.plot(tb_.x, 100 * tb_.y, "D-", color="goldenrod", ms=5, lw=1.2, zorder=6,
                       label="median of truths (1-mag bins, n >= 3)")
            a.legend(fontsize=6, loc="best")
        fig.subplots_adjust(right=0.88, wspace=0.3)
        cax = fig.add_axes([0.91, 0.35, 0.015, 0.3])
        fig.colorbar(sc, cax=cax, label="[Fe/H]")
        fig.suptitle(f"{LABEL[m]} against the empirical relation (N = {len(g)} stars)")
        fig.savefig(FIG / f"relation_vs_{m}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    return D, B, F


# ------------------------------------------------------------------------------------------------ main
def fmt_table(summ):
    lines = ["| block | quantity | method | N | bias % | robust rms % | slope/mag % | slope/dex % | z robust sd | cov 68 | cov 95 | median quoted % | log score | Δ vs mkstar ± SE | mkstar better (frac.) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (blk, q), d in summ.items():
        for m, v in d.items():
            if not v:
                continue
            dl = f"{v['dlpd_vs_ref']:+.1f} ± {v['dlpd_se']:.1f}" if "dlpd_vs_ref" in v else "—"
            fr = f"{v['frac_ref_better']:.2f}" if "frac_ref_better" in v else "—"
            lines.append(f"| {blk} | {q} | {LABEL[m]} | {v['N']} | {v['bias_pct']:+.2f} | {100 * v['rms_robust']:.2f} | "
                         f"{100 * v['slope_MK']:+.2f} | {100 * v['slope_feh']:+.1f} | {v['z_sd_robust']:.2f} | "
                         f"{v['cov68']:.2f} | {v['cov95']:.2f} | {100 * v['quoted_med']:.2f} | {v['lpd_sum']:.1f} | {dl} | {fr} |")
    return "\n".join(lines)


def apply_error_model(T):
    """Inflate (sigma_C) or rescale (s_Terr) the measured radius errors as found by the fit being scored."""
    o = json.load(open(ROOT / "hbm" / "results" / "radius" / f"{RUN}.json"))
    sC = o["sigma_C"]["mean"] if "sigma_C" in o else 0.0
    sT = o["s_Terr"]["mean"] if "s_Terr" in o else 1.0
    T = T.copy()
    T["e_lnR_C_true"] = np.hypot(T.e_lnR_C_true, sC)
    eT = np.where(np.isfinite(T.e_Teff), 2 * T.e_Teff / T.Teff, 0.0)
    T["e_lnR_B_true"] = np.sqrt(np.maximum(T.e_lnR_B_true ** 2 - eT ** 2 * (1 - sT ** 2), 0.0))
    eR = np.where(T.rho_R_kind == "C", T.e_lnR_C_true, T.e_lnR_B_true)
    T["e_lnrho_true"] = np.where(np.isfinite(T.e_lnrho_true), np.hypot(T.e_lnM_true, 3 * eR), np.nan)
    print(f"truth error model of {RUN}: sigma_C = {sC:.4f}, s_Terr = {sT:.3f}")
    return T


def main():
    MET.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    T = apply_error_model(pd.read_csv(TABLE, comment="#"))
    summ, per_MK, per_full = {}, {}, {}
    base = ["mkstar", "mist_MK", "dsep_MK"]
    allm = base + ["mist_full", "dsep_full"]
    for q in ("M", "Mtot", "R_C", "R_B"):
        s, p, _ = compare(T, base, q)
        summ[("iso-MK block", q)] = s
        per_MK[q] = p
    for q in ("R_C", "R_B"):
        s, p, _ = compare(T, allm, q)
        summ[("Teff block", q)] = s
        per_full[q] = p
    s, p, _ = compare(T, allm, "M")
    summ[("Teff block", "M")] = s
    clean = set(T.star_id[T.C_clean.fillna(False).astype(bool) | (T.kind == "binary")])
    s, p, _ = compare(T, base, "R_C", subset=clean)
    summ[("iso-MK block, C_clean stars only", "R_C")] = s
    nov = set(T.star_id[~T.teff_calib_overlap.astype(bool)])
    s, p, _ = compare(T, allm, "R_C", subset=nov)
    summ[("Teff block, no calibrator overlap", "R_C")] = s
    # density (6 stars) and the stars with masses and Teff (type F)
    s, p_rho, _ = compare(T, base, "rho")
    summ[("iso-MK block", "rho")] = s
    s, p_rhoF, _ = compare(T, allm, "rho")
    summ[("Teff block", "rho")] = s
    # flat mass prior sensitivity (30-star subset), on masses and interferometric radii
    for q in ("M", "R_C"):
        meths = ["mkstar", "mist_MK", "mist_MK_flat", "dsep_MK", "dsep_MK_flat"]
        s, p, _ = compare(T, meths, q)
        summ[("flat-prior subset", q)] = s
    # write
    rows = [dict(block=b, quantity=q, method=m, **v) for (b, q), d in summ.items() for m, v in d.items()]
    pd.DataFrame(rows).to_csv(MET / "summary.csv", index=False)
    (MET / "summary.md").write_text(fmt_table(summ) + "\n")
    for q, p in per_MK.items():
        pd.concat([v.assign(method=m) for m, v in p.items()]).to_csv(MET / f"perstar_{q}_MKblock.csv", index=False)
    for q, p in per_full.items():
        pd.concat([v.assign(method=m) for m, v in p.items()]).to_csv(MET / f"perstar_{q}_Teffblock.csv", index=False)
    pd.concat([v.assign(method=m) for m, v in p_rhoF.items()] + [v.assign(method=m) for m, v in p_rho.items()
                                                                  if m not in p_rhoF]).to_csv(MET / "perstar_rho.csv", index=False)
    fig_residuals(per_MK, "residuals_vs_MK_isoMK.png")
    fig_residuals(per_full, "residuals_vs_MK_Teffblock.png")
    fig_coverage(per_MK, "coverage_isoMK.png")
    fig_coverage(per_full, "coverage_Teffblock.png")
    fig_logscore({k: v for k, v in summ.items() if "flat" not in k[0]}, "logscore_differences.png")
    # grid coverage lists
    excl = []
    for m in ("mist_MK", "dsep_MK", "mist_full", "dsep_full", "mist_MK_flat", "dsep_MK_flat"):
        for _, t in T.iterrows():
            s = iso_samples(m, t.star_id)
            if s is not None and not covered(m, t.star_id):
                excl.append(dict(method=m, star_id=t.star_id, MK=t.MK_obs, feh=t.feh,
                                 mk_resid_sigma=s["diag"]["mk_resid_sigma"]))
    pd.DataFrame(excl).to_csv(MET / "grid_coverage_exclusions.csv", index=False)
    D, B, F = relation_vs_iso()
    print(fmt_table(summ))


if __name__ == "__main__":
    main()


def floor_test(floors=(0.0, 0.02, 0.03, 0.04)):
    """Sensitivity: add a fractional systematic-error floor (Gaussian in ln) to the isochrone predictions, on the
    iso-MK common star sets, and recompute calibration and log score. Not part of any user decision; a diagnostic.
    Usage: PYTHONPATH=. .venv-hbm/bin/python -c "import iso.metrics as m; m.floor_test()" (same MPIR_* variables)."""
    T = apply_error_model(pd.read_csv(TABLE, comment="#"))
    rows = []
    rng = np.random.default_rng(3)
    global iso_samples
    orig = iso_samples
    for fl in floors:
        def noisy(method, sid, _o=orig, _fl=fl):
            s = _o(method, sid)
            if s is None or _fl == 0:
                return s
            s = dict(s)
            z1, z2 = rng.standard_normal(len(s["mass"])), rng.standard_normal(len(s["mass"]))
            s["mass"] = s["mass"] * np.exp(_fl * z1)
            s["radius"] = s["radius"] * np.exp(_fl * z2)
            s["density"] = s["mass"] / s["radius"] ** 3
            return s
        iso_samples = noisy
        for q in ("M", "R_C", "R_B"):
            out, _, _ = compare(T, ["mkstar", "mist_MK", "dsep_MK"], q)
            for m in ("mist_MK", "dsep_MK"):
                v = out[m]
                rows.append(dict(floor_pct=100 * fl, quantity=q, method=m, N=v["N"], cov68=v["cov68"], cov95=v["cov95"],
                                 dlpd_vs_mkstar=v["dlpd_vs_ref"], se=v["dlpd_se"]))
    iso_samples = orig
    F = pd.DataFrame(rows)
    F.to_csv(MET / "floor_test.csv", index=False)
    return F
