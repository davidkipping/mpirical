"""Summarise hbm/results/runs/*.jsonl into tables (hbm/results/*.csv, summary.json) and plots (hbm/results/*.png)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "hbm" / "results" / "runs"
OUT = ROOT / "hbm" / "results"
LN10 = np.log(10)
PCT = 100 * LN10          # dex -> percent in mass (small-change approximation)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 2})


def load(name):
    f = RUNS / f"{name}.jsonl"
    if not f.exists():
        return []
    return sorted([json.loads(l) for l in open(f)], key=lambda r: r["seed"])


def arr(rs, k):
    return np.array([r[k] for r in rs])


def recovery(rs):
    """Bias, scatter and coverage of the relation, coefficients and sigma over repeated simulations."""
    rel = arr(rs, "rel_mean"); tru = arr(rs, "rel_true")
    lo68, hi68 = arr(rs, "rel_q16"), arr(rs, "rel_q84")
    lo95, hi95 = arr(rs, "rel_q2.5"), arr(rs, "rel_q97.5")
    o = dict(n=len(rs),
             mk=rs[0]["mk_grid"],
             rel_bias_pct=((rel - tru).mean(0) * PCT).tolist(),
             rel_bias_err_pct=((rel - tru).std(0) / np.sqrt(len(rs)) * PCT).tolist(),
             rel_scatter_pct=((rel - tru).std(0) * PCT).tolist(),
             rel_postsd_pct=(arr(rs, "rel_sd").mean(0) * PCT).tolist(),
             rel_cov68=((tru >= lo68) & (tru <= hi68)).mean(0).tolist(),
             rel_cov95=((tru >= lo95) & (tru <= hi95)).mean(0).tolist(),
             divergent_fits=int((arr(rs, "divergences") > 0).sum()),
             rhat_max=float(arr(rs, "rhat_max").max()),
             secs_median=float(np.median(arr(rs, "secs"))))
    if "a_mean" in rs[0]:
        a = arr(rs, "a_mean"); at = np.array(rs[0]["a_true"])
        o["a_true"] = at.tolist()
        o["a_mean_of_means"] = a.mean(0).tolist()
        o["a_bias_over_postsd"] = ((a - at) / arr(rs, "a_sd")).mean(0).tolist()
        o["a_cov68"] = ((at >= arr(rs, "a_q16")) & (at <= arr(rs, "a_q84"))).mean(0).tolist()
        o["a_cov95"] = ((at >= arr(rs, "a_q2.5")) & (at <= arr(rs, "a_q97.5"))).mean(0).tolist()
    s = rs[0]["sigma0"]
    sm = np.array([r["sigma0"]["mean"] for r in rs]); ss = np.array([r["sigma0"]["sd"] for r in rs])
    tgt = 0.02 if rs[0]["name"] not in ("mann", "kc03_mann") else np.median(arr(rs, "sigma_tot_equiv"))
    o["sigma_target"] = float(tgt)
    o["sigma_mean_of_means"] = float(sm.mean())
    o["sigma_spread_of_means"] = float(sm.std())
    o["sigma_mean_postsd"] = float(ss.mean())
    o["sigma_cov68"] = float(np.mean([(r["sigma0"]["q16"] <= tgt <= r["sigma0"]["q84"]) for r in rs]))
    o["sigma_cov95"] = float(np.mean([(r["sigma0"]["q2_5"] <= tgt <= r["sigma0"]["q97_5"]) for r in rs]))
    o["sigma_frac_q2.5_below_0.01"] = float(np.mean([r["sigma0"]["q2_5"] < 0.01 for r in rs]))
    o["sigma_tot_equiv"] = float(np.median(arr(rs, "sigma_tot_equiv")))
    for k in ["beta_kcont", "tau_gaia"]:
        if k in rs[0]:
            v = np.array([r[k]["mean"] for r in rs]); vs = np.array([r[k]["sd"] for r in rs])
            o[k] = dict(mean_of_means=float(v.mean()), mean_postsd=float(vs.mean()))
    return o


def paired(shift, ref):
    a, b = load(shift), load(ref)
    sb = {r["seed"]: r for r in b}
    pairs = [(r, sb[r["seed"]]) for r in a if r["seed"] in sb]
    if not pairs:
        return None
    d = np.array([np.array(x["rel_mean"]) - np.array(y["rel_mean"]) for x, y in pairs]) * PCT
    psd = np.array([x["rel_sd"] for x, _ in pairs]).mean(0) * PCT
    ds = np.array([x["sigma0"]["mean"] - y["sigma0"]["mean"] for x, y in pairs])
    tru = np.array(pairs[0][0]["rel_true"])
    cov95 = np.mean([(tru >= np.array(x["rel_q2.5"])) & (tru <= np.array(x["rel_q97.5"])) for x, _ in pairs], 0)
    return dict(n=len(pairs), mk=pairs[0][0]["mk_grid"], shift_pct=d.mean(0).tolist(),
                shift_err_pct=(d.std(0) / np.sqrt(len(d))).tolist(), postsd_pct=psd.tolist(),
                shift_over_postsd=(d.mean(0) / psd).tolist(), cov95=cov95.tolist(),
                dsigma=float(ds.mean()), dsigma_err=float(ds.std() / np.sqrt(len(ds))))


def main():
    names = sorted(p.stem for p in RUNS.glob("*.jsonl"))
    rec = {n: recovery(load(n)) for n in names if load(n)}
    pairs_def = {
        "kc03_full": "full", "kc03_totonly": "totonly", "kc03_mann": "mann", "kc03_full_beta": "full_beta",
        "kcflip_full": "full", "kcflip_totonly": "totonly", "kcflip_full_beta": "full_beta",
        "g3_notau": "g1_notau", "g3_tau": "full", "goff_tau": "full", "goff_notau": "g1_notau",
        "full_beta": "full", "g1_notau": "full",
    }
    pr = {k: paired(k, v) for k, v in pairs_def.items() if (RUNS / f"{k}.jsonl").exists()}
    pr = {k: v for k, v in pr.items() if v}
    json.dump(dict(recovery=rec, paired=pr), open(OUT / "summary.json", "w"), indent=1)

    # ---------- compact tables ----------
    rows = []
    for n, o in rec.items():
        mk = np.array(o["mk"]); sel = (mk >= 5) & (mk <= 10)
        rows.append(dict(scenario=n, n=o["n"],
                         rel_postsd_pct_median_5to10=np.median(np.array(o["rel_postsd_pct"])[sel]),
                         rel_scatter_pct_median_5to10=np.median(np.array(o["rel_scatter_pct"])[sel]),
                         rel_absbias_pct_max_5to10=np.max(np.abs(o["rel_bias_pct"])[sel]),
                         rel_cov68_mean=np.mean(o["rel_cov68"]), rel_cov95_mean=np.mean(o["rel_cov95"]),
                         sigma_target=o["sigma_target"], sigma_mean=o["sigma_mean_of_means"],
                         sigma_postsd=o["sigma_mean_postsd"], sigma_cov68=o["sigma_cov68"],
                         sigma_cov95=o["sigma_cov95"], fits_with_divergences=o["divergent_fits"],
                         rhat_max=o["rhat_max"]))
    pd.DataFrame(rows).round(4).to_csv(OUT / "recovery_table.csv", index=False)
    rows = []
    for n, o in pr.items():
        mk = np.array(o["mk"])
        r = dict(scenario=n, n=o["n"], dsigma=o["dsigma"])
        for m in (5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
            i = int(np.argmin(np.abs(mk - m)))
            r[f"shift_pct_MK{m:g}"] = o["shift_pct"][i]
            r[f"shift/postsd_MK{m:g}"] = o["shift_over_postsd"][i]
        rows.append(r)
    if rows:
        pd.DataFrame(rows).round(4).to_csv(OUT / "paired_shift_table.csv", index=False)
    if "full" in rec and "a_true" in rec["full"]:
        o = rec["full"]
        pd.DataFrame(dict(coef=[f"a{i}" for i in range(6)], true=o["a_true"], mean_of_means=o["a_mean_of_means"],
                          bias_over_postsd=o["a_bias_over_postsd"], cov68=o["a_cov68"], cov95=o["a_cov95"])
                     ).to_csv(OUT / "coefficients_full.csv", index=False)

    # ---------- figures ----------
    # 1: recovery for the full model
    if "full" in rec:
        o = rec["full"]; mk = np.array(o["mk"]); rs = load("full")
        rel = (arr(rs, "rel_mean") - arr(rs, "rel_true")) * PCT
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for r in rel:
            ax[0].plot(mk, r, color="#b6d5f8", lw=0.8)
        ax[0].plot(mk, o["rel_bias_pct"], color=C[0], label="mean over simulations")
        ax[0].plot(mk, o["rel_postsd_pct"], color="#666666", ls="--", lw=1.2, label="typical posterior ±1σ")
        ax[0].plot(mk, -np.array(o["rel_postsd_pct"]), color="#666666", ls="--", lw=1.2)
        ax[0].axhline(0, color="#191919", lw=0.8)
        ax[0].set(xlabel="M_K (mag)", ylabel="fitted − true mass (%)",
                  title=f"Fitted relation minus truth ({o['n']} simulated samples)")
        ax[0].legend(frameon=False, fontsize=8)
        ax[1].plot(mk, o["rel_cov68"], "o-", color=C[0], label="68% intervals")
        ax[1].plot(mk, o["rel_cov95"], "s-", color=C[1], label="95% intervals")
        ax[1].axhline(0.68, color=C[0], lw=0.8, ls=":"); ax[1].axhline(0.95, color=C[1], lw=0.8, ls=":")
        ax[1].set(ylim=(0.4, 1.02), xlabel="M_K (mag)", ylabel="fraction containing the truth",
                  title="Coverage of the relation's credible intervals")
        ax[1].legend(frameon=False, fontsize=8, loc="lower left")
        fig.tight_layout(); fig.savefig(OUT / "fig1_recovery_full.png", dpi=150); plt.close(fig)

    # 2: what q buys
    sets = [("full", "71 systems, totals + q (per-star scatter)"), ("totonly", "71 systems, totals only (per-star scatter)"),
            ("mann", "71 systems, totals only, Mann-style scatter on total"), ("mann62_q", "62 Mann systems, totals + 19 q"),
            ("mann62_tot", "62 Mann systems, totals only (per-star scatter)")]
    sets = [s for s in sets if s[0] in rec]
    if sets:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for i, (n, lab) in enumerate(sets):
            ax[0].plot(rec[n]["mk"], rec[n]["rel_postsd_pct"], color=C[i], label=lab)
        ax[0].set(xlabel="M_K (mag)", ylabel="posterior 1σ of relation (%)", title="Precision of the fitted relation")
        ax[0].legend(frameon=False, fontsize=7.5)
        for i, (n, lab) in enumerate(sets):
            rs = load(n)
            m = np.array([r["sigma0"]["mean"] for r in rs]) * 100
            lo = np.array([r["sigma0"]["q16"] for r in rs]) * 100
            hi = np.array([r["sigma0"]["q84"] for r in rs]) * 100
            y = i + np.linspace(-0.3, 0.3, len(rs))
            ax[1].hlines(y, lo, hi, color=C[i], lw=0.8)
            ax[1].plot(m, y, "o", color=C[i], ms=3)
        ax[1].axvline(2.0, color="#191919", lw=1, label="true per-star scatter (2%)")
        if "mann" in rec:
            ax[1].axvline(rec["mann"]["sigma_tot_equiv"] * 100, color="#191919", lw=1, ls="--",
                          label="its equivalent on total mass")
        ax[1].set_yticks(range(len(sets))); ax[1].set_yticklabels([s[0] for s in sets])
        ax[1].set(xlabel="fitted scatter σ (%): posterior mean and 68% interval", title="Recovered scatter, each simulation")
        ax[1].set_ylim(-0.5, len(sets) + 0.3)
        ax[1].legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
        fig.tight_layout(); fig.savefig(OUT / "fig2_what_q_buys.png", dpi=150); plt.close(fig)

    # 3: Kcont bias
    ks = [("kc03_totonly", "totals only"), ("kc03_mann", "Mann-style"), ("kc03_full", "totals + q"),
          ("kc03_full_beta", "totals + q + free Kcont correction"), ("kcflip_totonly", "full flip: totals only"),
          ("kcflip_full", "full flip: totals + q"), ("kcflip_full_beta", "full flip: + free correction")]
    ks = [k for k in ks if k[0] in pr]
    if ks:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for j, sub in enumerate([[k for k in ks if k[0].startswith("kc03")], [k for k in ks if k[0].startswith("kcflip")]]):
            for i, (n, lab) in enumerate(sub):
                o = pr[n]
                col = C[{"totonly": 0, "mann": 1, "full": 2, "full_beta": 3}[n.split("_", 1)[1]]]
                ax[j].errorbar(o["mk"], o["shift_pct"], o["shift_err_pct"], color=col, label=lab, capsize=0, lw=1.6)
            if sub:
                ax[j].plot(pr[sub[0][0]]["mk"], pr[sub[0][0]]["postsd_pct"], color="#666666", ls="--", lw=1.1,
                           label="posterior 1σ (scale)")
            ax[j].axhline(0, color="#191919", lw=0.8)
            ax[j].set(xlabel="M_K (mag)", ylabel="shift in fitted mass (%)",
                      title=["dK of 8 Kcont systems low by 0.03·dK", "low by 0.01 + 0.062·dK (sign flip)"][j])
            ax[j].legend(frameon=False, fontsize=7.5)
        fig.tight_layout(); fig.savefig(OUT / "fig3_kcont_bias.png", dpi=150); plt.close(fig)

    # 4: Gaia dK misspecification
    gs = [("g3_notau", "errors 3× stated, no extra term"), ("g3_tau", "errors 3× stated, free extra term"),
          ("goff_notau", "+0.05 mag offset, no extra term"), ("goff_tau", "+0.05 mag offset, free extra term")]
    gs = [g for g in gs if g[0] in pr]
    if gs:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for i, (n, lab) in enumerate(gs):
            o = pr[n]
            ax[0].errorbar(o["mk"], o["shift_pct"], o["shift_err_pct"], color=C[i], label=lab, lw=1.6)
            ax[1].plot(o["mk"], o["cov95"], "o-", color=C[i], label=lab, ms=4)
        ax[0].plot(pr[gs[0][0]]["mk"], pr[gs[0][0]]["postsd_pct"], color="#666666", ls="--", lw=1.1, label="posterior 1σ (scale)")
        ax[0].axhline(0, color="#191919", lw=0.8)
        ax[0].set(xlabel="M_K (mag)", ylabel="shift in fitted mass (%)", title="Effect of wrong Gaia-predicted dK")
        ax[0].legend(frameon=False, fontsize=7.5)
        ax[1].axhline(0.95, color="#191919", lw=0.8, ls=":")
        ax[1].set(ylim=(0.5, 1.02), xlabel="M_K (mag)", ylabel="95% interval coverage", title="Coverage under misspecification")
        fig.tight_layout(); fig.savefig(OUT / "fig4_gaia_dK_misspec.png", dpi=150); plt.close(fig)
    print(pd.read_csv(OUT / "recovery_table.csv").to_string())
    if pr:
        print(pd.read_csv(OUT / "paired_shift_table.csv").to_string())


if __name__ == "__main__":
    main()
