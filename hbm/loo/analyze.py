"""Analysis of the LOO study: PSIS-LOO, exact refits for high-k binaries, 10-fold CV, stacking, per-binary
contributions, stacked relation, simulation check. Writes tables and figures to hbm/results/loo/.

Usage: PYTHONPATH=. .venv-hbm/bin/python -m hbm.loo.analyze
"""
import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.optimize import minimize

from hbm.loo.common import OUT, FINE, ALL_MODELS, DERIVED, load_dataset, est_mk, folds, truth_fn
from hbm import relation as R

FITS = OUT / "fits"
K_BAD = 0.7


def lme(x, axis=0):
    return logsumexp(x, axis=axis) - np.log(x.shape[axis])


def load_full(ds, model):
    base = DERIVED.get(model, model)
    f = FITS / ds / f"{base}__full.npz"
    if not f.exists():
        return None
    z = dict(np.load(f))
    st = json.load(open(FITS / ds / f"{base}__full.json"))
    keep = z["monotone"] if model in DERIVED else np.ones(len(z["loglik"]), bool)
    return dict(ll=z["loglik"][keep], chain=z["chain"][keep], rel=z["log10M"][keep], mk=z["mk"],
                sigma0=z["g_sigma0"][keep], stats=st, n_kept=int(keep.sum()), frac_kept=float(keep.mean()),
                mc_se=z["mc_se"][keep])


def psis(ll, chain):
    """PSIS-LOO with ArviZ: pointwise elpd and k-hat."""
    import arviz as az
    nch = len(np.unique(chain))
    S = len(ll)
    if nch > 1 and all((chain == c).sum() == S // nch for c in np.unique(chain)):
        arr = ll.reshape(nch, S // nch, -1)
    else:                                    # unequal draws per chain (Mann's method after rejection)
        arr = ll[None]
    idata = az.from_dict(log_likelihood={"orbit": arr}, posterior={"dummy": np.zeros(arr.shape[:2])})
    lo = az.loo(idata, pointwise=True)
    return np.asarray(lo.loo_i), np.asarray(lo.pareto_k), lo


def exact_drop(ds, model, j):
    base = DERIVED.get(model, model)
    f = FITS / ds / f"{base}__drop{j}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    ll = z["loglik"][:, 0]
    if model in DERIVED:
        ll = ll[z["monotone"]]
    return float(lme(ll))


def kfold(ds, model, N):
    base = DERIVED.get(model, model)
    out = np.full(N, np.nan)
    for k in range(10):
        f = FITS / ds / f"{base}__fold{k}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        ll = z["loglik"]
        if model in DERIVED:
            ll = ll[z["monotone"]]
        out[z["test"]] = lme(ll)
    return out


def stacking_weights(P):
    """P: (N, K) pointwise elpd. Maximise sum_i log sum_k w_k exp(P_ik) over the simplex (Yao et al. 2018)."""
    K = P.shape[1]
    def nll(a):
        lw = a - logsumexp(a)
        return -logsumexp(P + lw[None], axis=1).sum()
    r = minimize(nll, np.zeros(K), method="BFGS")
    w = np.exp(r.x - logsumexp(r.x))
    return w


def table(P, names, se_ref=None):
    """ELPD table from pointwise values P (N, K)."""
    N = P.shape[0]
    tot = P.sum(0)
    best = int(np.argmax(tot))
    rows = []
    for k, n in enumerate(names):
        dd = P[:, k] - P[:, best]
        rows.append(dict(model=n, elpd=tot[k], se=np.sqrt(N) * P[:, k].std(ddof=1),
                         d_elpd=tot[k] - tot[best], d_se=np.sqrt(N) * dd.std(ddof=1)))
    return pd.DataFrame(rows).sort_values("elpd", ascending=False).reset_index(drop=True)


def main():
    import arviz as az
    d, df = load_dataset("real")
    N = len(df)
    mkA, mkB = est_mk(d)
    mkf = np.fmax(mkA, mkB); mkb = np.fmin(mkA, mkB)
    res = {"models": {}}
    fits = {m: load_full("real", m) for m in ALL_MODELS}
    names = [m for m in ALL_MODELS if fits[m] is not None]
    # ---------------- PSIS-LOO ----------------
    Ppsis, Pfix, khat, runinfo, badlist = {}, {}, {}, [], {}
    for m in names:
        f = fits[m]
        li, k, lo = psis(f["ll"], f["chain"])
        Ppsis[m], khat[m] = li, k
        fixed = li.copy()
        bad = np.where(k > K_BAD)[0]
        badlist[m] = bad.tolist()
        missing = []
        for j in bad:
            e = exact_drop("real", m, j)
            if e is None:
                missing.append(int(j))
            else:
                fixed[j] = e
        Pfix[m] = fixed
        st = f["stats"]
        runinfo.append(dict(model=m, rhat_max=st["rhat_max"], neff_min=st["neff_min"], divergences=st["divergences"],
                            minutes=st["minutes"], draws=f["n_kept"], frac_kept=f["frac_kept"],
                            sigma0=float(f["sigma0"].mean()), k_max=float(k.max()), n_k_gt_0p7=int((k > K_BAD).sum()),
                            n_k_gt_0p5=int((k > 0.5).sum()), exact_missing=missing,
                            mc_se_max=float(f["mc_se"].max()), mc_se_q99=float(np.quantile(f["mc_se"], 0.99)),
                            p_loo=float(lo.p_loo)))
    runinfo = pd.DataFrame(runinfo)
    runinfo.to_csv(OUT / "runs_real.csv", index=False)
    Mpsis = np.column_stack([Ppsis[m] for m in names])
    Mfix = np.column_stack([Pfix[m] for m in names])
    t_psis = table(Mpsis, names)
    t_fix = table(Mfix, names)
    # ---------------- 10-fold ----------------
    Pk = {m: kfold("real", m, N) for m in names}
    have_k = [m for m in names if np.isfinite(Pk[m]).all()]
    t_k = table(np.column_stack([Pk[m] for m in have_k]), have_k) if have_k else None
    # ---------------- stacking ----------------
    # ArviZ stacking on PSIS-LOO
    cmp = az.compare({m: az.from_dict(log_likelihood={"orbit": (fits[m]["ll"].reshape(4, -1, N) if m not in DERIVED
                                                                 else fits[m]["ll"][None])},
                                      posterior={"dummy": np.zeros((4, len(fits[m]["ll"]) // 4) if m not in DERIVED
                                                                   else (1, len(fits[m]["ll"])))})
                      for m in names}, ic="loo", method="stacking")
    cmp.to_csv(OUT / "az_compare_stacking_psis.csv")
    w_az = cmp["weight"].reindex(names).to_numpy()
    w_fix = stacking_weights(Mfix)
    w_k = stacking_weights(np.column_stack([Pk[m] for m in have_k])) if have_k else None
    W = pd.DataFrame(dict(model=names, w_psis_arviz=w_az, w_psis_exactfix=w_fix))
    if have_k:
        W["w_kfold"] = [w_k[have_k.index(m)] if m in have_k else np.nan for m in names]
    # how stable are the weights? Bayesian bootstrap over binaries (Dirichlet(1,...,1) weights on the 70 units)
    rngb = np.random.default_rng(7)
    WB = []
    for _ in range(300):
        u = rngb.dirichlet(np.ones(N)) * N
        def nllb(a):
            lw = a - logsumexp(a)
            return -(u * logsumexp(Mfix + lw[None], axis=1)).sum()
        r = minimize(nllb, np.zeros(len(names)), method="BFGS")
        WB.append(np.exp(r.x - logsumexp(r.x)))
    WB = np.array(WB)
    W["w_boot_mean"] = WB.mean(0); W["w_boot_q16"] = np.percentile(WB, 16, 0); W["w_boot_q84"] = np.percentile(WB, 84, 0)
    W["frac_boot_top"] = [(WB.argmax(1) == k).mean() for k in range(len(names))]
    W.to_csv(OUT / "stacking_weights.csv", index=False)
    # LOO score of the stacked predictive itself (optimistic: the weights were tuned on the same scores)
    pst = logsumexp(Mfix + np.log(np.maximum(w_fix, 1e-300))[None], axis=1)
    ib7 = names.index("bern7")
    stack_score = dict(elpd_stack=float(pst.sum()), elpd_bern7=float(Mfix[:, ib7].sum()),
                       d_stack_minus_bern7=float((pst - Mfix[:, ib7]).sum()),
                       d_se=float(np.sqrt(N) * (pst - Mfix[:, ib7]).std(ddof=1)))
    json.dump(stack_score, open(OUT / "stack_score.json", "w"), indent=1)
    print("stacked predictive vs bern7:", stack_score)
    # ---------------- per-binary ----------------
    best = t_fix.model[0]
    pb = pd.DataFrame(dict(system=df.system, MK_bright=mkb.round(2), MK_faint=mkf.round(2),
                           has_q=d["has_q"].astype(int), has_total=d["has_lnA"].astype(int),
                           fold=folds(d)))
    for m in names:
        pb[f"elpd_{m}"] = Pfix[m]
        pb[f"k_{m}"] = khat[m]
        if have_k and m in have_k:
            pb[f"kf_{m}"] = Pk[m]
    pb.to_csv(OUT / "pointwise_real.csv", index=False)
    # ---------------- stacked relation ----------------
    mk = fits[names[0]]["mk"]
    rng = np.random.default_rng(1)
    ntot = 40000
    counts = rng.multinomial(ntot, w_fix / w_fix.sum())
    parts = []
    for m, c in zip(names, counts):
        if c:
            r = fits[m]["rel"]
            parts.append(r[rng.integers(0, len(r), c)])
    stack = np.concatenate(parts)
    def band(r):
        return {p: np.percentile(r, p, axis=0) for p in (2.5, 16, 50, 84, 97.5)}
    bands = {"stacked": band(stack), best: band(fits[best]["rel"])}
    for m in ("bern7", "poly5_rej", "poly5"):
        if m in fits and fits[m] is not None:
            bands[m] = band(fits[m]["rel"])
    mann = R.mann19_log10M(mk)
    rows = []
    for g in (3.75, 4.0, 4.5, 5, 6, 7, 8, 9, 10, 10.5, 11.0, 11.25):
        i = int(np.argmin(abs(mk - g)))
        row = dict(MK=g)
        for n, b in bands.items():
            row[f"{n}_med_vs_mann_pct"] = 100 * (10 ** (b[50][i] - mann[i]) - 1)
            row[f"{n}_68half_pct"] = 100 * (10 ** ((b[84][i] - b[16][i]) / 2) - 1)
            row[f"{n}_95half_pct"] = 100 * (10 ** ((b[97.5][i] - b[2.5][i]) / 2) - 1)
        rows.append(row)
    bt = pd.DataFrame(rows)
    bt.to_csv(OUT / "stacked_relation_table.csv", index=False)
    np.savez_compressed(OUT / "stacked_relation_draws.npz", mk=mk, log10M=stack.astype(np.float32),
                        weights=w_fix, models=np.array(names))
    # ---------------- simulation check ----------------
    sims = {}
    for ds in ("sim_quintic", "sim_steep", "sim_flat"):
        sn = [m for m in ("poly5", "poly5_rej", "poly7", "bern5", "bern7", "bern9") if load_full(ds, m) is not None]
        if not sn:
            continue
        P, info = [], []
        tf = truth_fn(ds)
        for m in sn:
            f = load_full(ds, m)
            li, k, _ = psis(f["ll"], f["chain"])
            P.append(li)
            r = f["rel"]
            tr = tf(f["mk"])
            sel = lambda a, b: (f["mk"] >= a - 1e-9) & (f["mk"] <= b + 1e-9)
            err = 10 ** (np.median(r, 0) - tr) - 1
            info.append(dict(model=m, k_max=float(k.max()), n_k_gt_0p7=int((k > K_BAD).sum()),
                             rms_err_4_10p5_pct=100 * np.sqrt(np.mean(err[sel(4, 10.5)] ** 2)),
                             err_11_pct=100 * err[np.argmin(abs(f["mk"] - 11.0))],
                             err_4_pct=100 * err[np.argmin(abs(f["mk"] - 4.0))],
                             divergences=f["stats"]["divergences"], rhat=f["stats"]["rhat_max"]))
        P = np.column_stack(P)
        t = table(P, sn)
        w = stacking_weights(P)
        t = t.merge(pd.DataFrame(info), on="model")
        t["stack_w"] = [w[sn.index(m)] for m in t.model]
        sims[ds] = t
        t.to_csv(OUT / f"sim_check_{ds}.csv", index=False)
    # ---------------- save + print ----------------
    if t_k is not None:
        cmpt = t_fix.set_index("model")[["elpd", "se", "d_elpd", "d_se"]].add_prefix("psis_").join(
            t_k.set_index("model")[["elpd", "se", "d_elpd", "d_se"]].add_prefix("kfold_"))
        cmpt["kfold_minus_psis"] = cmpt.kfold_elpd - cmpt.psis_elpd
        cmpt.to_csv(OUT / "elpd_psis_vs_kfold.csv")
        print("\nPSIS vs 10-fold"); print(cmpt.round(2).to_string())
    key = pb[(pb.MK_faint > 10.5) | (pb.MK_bright < 4.5)].copy()
    kc = ["system", "MK_bright", "MK_faint", "has_q"]
    for m in names:
        key[f"{m}_minus_bern7"] = key[f"elpd_{m}"] - key["elpd_bern7"]
    key[kc + ["elpd_bern7"] + [f"{m}_minus_bern7" for m in names if m != "bern7"]].to_csv(OUT / "pointwise_key_systems.csv", index=False)
    for n, t in (("psis_raw", t_psis), ("psis_exactfix", t_fix), ("kfold10", t_k)):
        if t is not None:
            t.to_csv(OUT / f"elpd_{n}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(runinfo.round(3).to_string()); print("\nPSIS (k>0.7 replaced by exact refits where available)")
    print(t_fix.round(2).to_string()); print("\nPSIS raw"); print(t_psis.round(2).to_string())
    if t_k is not None:
        print("\n10-fold"); print(t_k.round(2).to_string())
    print("\nweights"); print(W.round(3).to_string())
    print("\nbands"); print(bt.round(2).to_string())
    for ds, t in sims.items():
        print("\n", ds); print(t.round(2).to_string())
    json.dump(dict(bad_k=badlist), open(OUT / "high_k.json", "w"), indent=1)
    make_figures(names, fits, bands, mk, mann, t_fix, t_k, pb, best, w_fix)


def make_figures(names, fits, bands, mk, mann, t_fix, t_k, pb, best, w):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # 1. stacked relation vs bern7, relative to Mann+19; lower panel: 68% half-widths
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    sty = {"stacked": ("#1f4e79", "stacked (all models)"), "bern7": ("#c0504d", "monotone degree 7 (paper)")}
    pct = lambda x: 100 * (10 ** (x - mann) - 1)
    for n, (c, lab) in sty.items():
        b = bands[n]
        ax.fill_between(mk, pct(b[2.5]), pct(b[97.5]), color=c, alpha=0.10, lw=0)
        ax.fill_between(mk, pct(b[16]), pct(b[84]), color=c, alpha=0.25, lw=0)
        ax.plot(mk, pct(b[50]), color=c, lw=2, label=lab + " (median, 68%, 95%)")
        ax2.plot(mk, 100 * (10 ** ((b[84] - b[16]) / 2) - 1), color=c, lw=2, label=lab + ", 68%")
        ax2.plot(mk, 100 * (10 ** ((b[97.5] - b[2.5]) / 2) - 1), color=c, lw=1.2, ls="--", label=lab + ", 95%")
    if best not in sty and best in bands:
        ax.plot(mk, pct(bands[best][50]), color="0.3", lw=1.2, ls="--", label=f"best single model ({best}), median")
    ax.axhline(0, color="k", lw=0.8)
    for a_ in (ax, ax2):
        a_.axvline(10.5, color="0.5", lw=0.8, ls=":")
        a_.axvline(4.5, color="0.5", lw=0.8, ls=":")
    MKs = np.r_[pb.MK_bright, pb.MK_faint]
    ax.plot(MKs, np.full(len(MKs), -14.5), "|", color="0.3", ms=8)
    ax.set_xlim(3.75, 11.25); ax.set_ylim(-15, 15)
    ax.set_ylabel("mass relative to Mann+19 quintic (%)")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    ax.set_title("Stacked relation vs monotone degree 7 (ticks: calibrator stars)", fontsize=10)
    ax2.set_ylim(0, 10); ax2.set_ylabel("band half-width (%)"); ax2.set_xlabel("M_K (mag)")
    ax2.legend(fontsize=7, loc="upper center", frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "fig_stacked_vs_bern7.png", dpi=150); plt.close(fig)
    # 2. ELPD differences, PSIS and 10-fold
    fig, ax = plt.subplots(figsize=(7, 4))
    order = list(t_fix.model)
    y = np.arange(len(order))
    tf = t_fix.set_index("model")
    ax.errorbar(tf.loc[order, "d_elpd"], y - 0.12, xerr=tf.loc[order, "d_se"], fmt="o", color="#1f4e79", label="PSIS-LOO")
    if t_k is not None:
        tk = t_k.set_index("model")
        bestk = t_k.model[0]
        o2 = [m for m in order if m in tk.index]
        dk = tk.loc[o2, "elpd"] - tk.loc[bestk, "elpd"]
        ax.errorbar(dk, [order.index(m) + 0.12 for m in o2], xerr=tk.loc[o2, "d_se"], fmt="s", color="#c0504d",
                    label=f"10-fold (vs its best, {bestk})")
    ax.set_yticks(y); ax.set_yticklabels(order); ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("ELPD difference from best model (higher is better)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_elpd.png", dpi=150); plt.close(fig)
    # 3. per-binary differences vs bern7
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ref = "bern7"
    for m, c in (("poly5", "#7f7f7f"), ("poly5_rej", "#2ca02c"), ("poly3", "#9467bd"), ("bern9", "#ff7f0e"),
                 ("bern5", "#17becf")):
        if f"elpd_{m}" in pb:
            ax.plot(pb.MK_faint, pb[f"elpd_{m}"] - pb[f"elpd_{ref}"], "o", ms=4, color=c, label=m)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("M_K of the fainter star"); ax.set_ylabel(f"pointwise ELPD minus {ref}")
    ax.legend(fontsize=8, frameon=False, ncol=3)
    fig.tight_layout(); fig.savefig(OUT / "fig_pointwise.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
