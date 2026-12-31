"""Tables and figures for the joint mass-radius model (plans/radius_model_report.md).

Usage: .venv-hbm/bin/python -m hbm.analyze_radius
Reads hbm/results/radius/<run>.json, <run>_draws.npz, sims_*.jsonl; writes hbm/results/radius/summary_tables.md,
summary.json and fig_*.png.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hbm import radius as RM

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hbm" / "results" / "radius"
LN10 = np.log(10)
MKQ = (5.0, 7.0, 9.0)
RUN_ORDER = ["baseline", "no_EQPeg", "no_40EriC", "no_EQPeg_no_40EriC", "40EriC_DR4mass", "no_EQPeg_40EriC_DR4mass", "C_clean", "model_radii",
             "no_EQPeg_model_radii", "feh_g", "fbol_free", "teff_err_free", "no_F_masses",
             "gdeg3", "gdeg4", "gdeg6", "gdeg7", "no_EQPeg_gdeg3", "no_EQPeg_gdeg4", "no_EQPeg_gdeg6"]


def load(run):
    p = OUT / f"{run}.json"
    if not p.exists():
        return None, None
    return json.load(open(p)), dict(np.load(OUT / f"{run}_draws.npz"))


def q(o, k, f=1.0, nd=3):
    v = o.get(k)
    if v is None:
        return "—"
    return f"{f * v['q50']:.{nd}f} [{f * v['q16']:.{nd}f}, {f * v['q84']:.{nd}f}]"


def main():
    lines = []
    summ = {}
    mo, mz = load("mass_only")
    mk = np.asarray(mo["mk"]) if mo else RM.MK_FINE
    rng_mask = (mk >= 4.0) & (mk <= 10.5)
    idx = [int(np.argmin(abs(mk - m))) for m in MKQ]

    # ---------------- parameter table
    lines.append("## Parameters (posterior median [16th, 84th percentile])\n")
    lines.append("| run | N single (B/C/both) | N with M and R | sigma_M (%) | sigma_R (%) | rho_MR | P(rho>0) | dT (K) | "
                 "density scatter, intrinsic (%) | max shift of f vs mass-only (sigma) | R-hat max | ESS min | divergences |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for run in RUN_ORDER:
        o, z = load(run)
        if o is None:
            continue
        sh = np.nan
        if mo is not None:
            df = (np.asarray(o["f_mean"]) - np.asarray(mo["f_mean"])) / np.asarray(mo["f_sd"])
            sh = float(np.abs(df[rng_mask]).max())
            shloc = float(mk[rng_mask][np.argmax(np.abs(df[rng_mask]))])
        prho = float((z["rho_MR"] > 0).mean())
        nMR = o["n_massF"] + sum(1 for _ in o["attach"])
        lines.append(f"| {run} | {o['n_singles']} ({o['n_B']}/{o['n_C']}/{o['n_B_and_C']}) | {nMR} | "
                     f"{q(o, 'sigma0', 100, 2)} | {q(o, 'sigma_R', 100, 2)} | {q(o, 'rho_MR', 1, 2)} | {prho:.2f} | "
                     f"{q(o, 'dT', 1, 1)} | {q(o, 'sigma_rho_int', 100, 1)} | {sh:.2f} (M_K {shloc:.2f}) | "
                     f"{o['rhat_max']:.3f} | {o['neff_min']:.0f} | {o['divergences']} |")
        dens = o["dens"]
        summ[run] = dict(sigma_M=o["sigma0"], sigma_R=o["sigma_R"], rho_MR=o["rho_MR"], dT=o.get("dT"),
                         P_rho_pos=prho, sigma_rho_int=o["sigma_rho_int"], f_shift_max_sigma=sh,
                         f_shift_at_MK=shloc if mo else None,
                         rhat_max=o["rhat_max"], neff_min=o["neff_min"], divergences=o["divergences"],
                         dens_at={str(m): dict(sd_rel=dens["sd_rel"][i], sd_int=dens["sd_int"][i],
                                               sd_tot=dens["sd_tot"][i], mean=dens["mean"][i])
                                  for m, i in zip(MKQ, idx)},
                         R_at={str(m): dict(R=float(10 ** o["g_mean"][i]), sd_pct=100 * LN10 * o["g_sd"][i],
                                            R_mann15=float(RM.mann15_R(m))) for m, i in zip(MKQ, idx)},
                         extra={k: o[k] for k in ("ln_sF", "s_Terr", "g_feh") if k in o})
    if mo is not None:
        summ["mass_only"] = dict(sigma_M=mo["sigma0"], rhat_max=mo["rhat_max"], neff_min=mo["neff_min"],
                                 divergences=mo["divergences"])
        lines.append(f"\nmass_only (same code, radius off): sigma_M {q(mo, 'sigma0', 100, 2)} %, R-hat "
                     f"{mo['rhat_max']:.3f}, ESS {mo['neff_min']:.0f}, divergences {mo['divergences']}\n")

    # ---------------- density scatter table
    lines.append("\n## Predicted scatter of ln(density) for a new star of known M_K (fractional, %)\n")
    lines.append("| run | M_K | relation only | intrinsic | total | Kipping-style chain (rho=+1, sigma_R=0), our sigma_M | same, sigma_M=2% |")
    lines.append("|---|---|---|---|---|---|---|")
    for run in [r for r in RUN_ORDER if r in summ][:12]:
        o, z = load(run)
        f, g = z["log10M"].astype(float), z["log10R"].astype(float)
        dmk = np.gradient(mk)
        beta = (np.gradient(g, axis=1) / dmk).mean(0) / (np.gradient(f, axis=1) / dmk).mean(0)   # dlnR/dlnM
        sM = np.median(z["sigma0"])
        for m, i in zip(MKQ, idx):
            d = o["dens"]
            kip = abs(1 - 3 * beta[i])
            lines.append(f"| {run} | {m:.0f} | {100*d['sd_rel'][i]:.1f} | {100*d['sd_int'][i]:.1f} | "
                         f"{100*d['sd_tot'][i]:.1f} | {100*kip*sM:.1f} | {100*kip*0.02:.1f} |")
            summ[run]["dens_at"][str(m)]["kipping_like_our_sM"] = float(kip * sM)
            summ[run]["dens_at"][str(m)]["kipping_like_2pct"] = float(kip * 0.02)
            summ[run]["dens_at"][str(m)]["dlnR_dlnM"] = float(beta[i])

    # ---------------- simulations
    for sset in ("recovery", "nscan"):
        fn = OUT / f"sims_{sset}.jsonl"
        if not fn.exists():
            continue
        R = [json.loads(l) for l in open(fn)]
        rows = []
        for r in R:
            j, t = r["job"], r["truth"]
            rows.append(dict(rho=j["rho"], NMR=j["NMR"], seed=j["seed"],
                             rho_mean=r["rho_MR"]["mean"], rho_sd=r["rho_MR"]["sd"],
                             rho_in68=r["rho_MR"]["q16"] <= j["rho"] <= r["rho_MR"]["q84"],
                             sR=r["sigma_R"]["mean"], sR_sd=r["sigma_R"]["sd"],
                             sR_in68=r["sigma_R"]["q16"] <= t["sigma_R"] <= r["sigma_R"]["q84"],
                             sM=r["sigma0"]["mean"], dT=r["dT"]["mean"], dT_sd=r["dT"]["sd"],
                             dT_in68=r["dT"]["q16"] <= t["dT"] <= r["dT"]["q84"],
                             g_z=np.mean(np.abs(r["g_err_over_sd"])), g_in68=np.mean(r["g_in68"]),
                             g_err_pct=np.mean(np.abs(r["g_err_pct"])),
                             dens_bias=np.mean(r["dens_bias_over_truesd"]),
                             cov68=np.mean(r["dens_cov68"]), cov95=np.mean(r["dens_cov95"]),
                             dens_sd_ratio=np.mean(np.asarray(r["dens_pred_sd"]) / r["dens_true_sd"]),
                             div=r["divergences"], rhat=r["rhat_max"]))
        D = pd.DataFrame(rows)
        D.to_csv(OUT / f"sims_{sset}_table.csv", index=False)
        G = D.groupby(["NMR", "rho"]).agg(n=("seed", "size"), rho_mean=("rho_mean", "mean"),
                                          rho_sd=("rho_sd", "mean"), rho_in68=("rho_in68", "mean"),
                                          sR=("sR", "mean"), sR_sd=("sR_sd", "mean"), sR_in68=("sR_in68", "mean"),
                                          sM=("sM", "mean"), dT=("dT", "mean"), dT_sd=("dT_sd", "mean"),
                                          dT_in68=("dT_in68", "mean"), g_in68=("g_in68", "mean"),
                                          g_err_pct=("g_err_pct", "mean"), dens_bias=("dens_bias", "mean"),
                                          cov68=("cov68", "mean"), cov95=("cov95", "mean"),
                                          dens_sd_ratio=("dens_sd_ratio", "mean"), div=("div", "sum"),
                                          rhat=("rhat", "max")).reset_index()
        lines.append(f"\n## Simulations: {sset} (truth sigma_M 3%, sigma_R 2.5%, dT -15 K)\n")
        Gr = G.round(3).astype(str)
        lines.append("| " + " | ".join(Gr.columns) + " |")
        lines.append("|" + "---|" * len(Gr.columns))
        for _, rr in Gr.iterrows():
            lines.append("| " + " | ".join(rr.values) + " |")
        summ[f"sims_{sset}"] = G.to_dict(orient="records")

    open(OUT / "summary_tables.md", "w").write("\n".join(lines) + "\n")
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1, default=float)
    figures(summ)
    print("\n".join(lines))


def figures(summ):
    o, z = load("baseline")
    if o is None:
        return
    mk = np.asarray(o["mk"])
    S = pd.read_csv(ROOT / "hbm" / "data" / "radius_singles.csv", comment="#")
    Ssel = RM.select_singles(S, RM.RadiusConfig())
    fig, ax = plt.subplots(2, 1, figsize=(7, 8), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.3]))
    g = z["log10R"].astype(float)
    Rm = RM.mann15_R(mk)
    for a, ref in ((ax[0], 1.0), (ax[1], Rm)):
        lo, mid, hi = (np.percentile(10 ** g, p, 0) / ref for p in (16, 50, 84))
        a.fill_between(mk, lo, hi, color="C0", alpha=0.35, label="g(M_K), 68% band")
        a.plot(mk, mid, "C0")
    ax[0].plot(mk, Rm, "k--", lw=1, label="Mann+15 quadratic")
    mB = Ssel.useB & ~Ssel.useC
    RB = Ssel.R_M15_DR4
    RC = Ssel.R_C_DR4
    ax[0].plot(Ssel.MK_obs[Ssel.useB], RB[Ssel.useB], ".", color="C1", ms=4, label="type B (Mann+15 SED, DR4)")
    ax[0].plot(Ssel.MK_obs[Ssel.useC], RC[Ssel.useC], "s", color="C2", ms=4, mfc="none", label="type C (interferometry)")
    ax[1].plot(Ssel.MK_obs[Ssel.useB], RB[Ssel.useB] / RM.mann15_R(Ssel.MK_obs[Ssel.useB]), ".", color="C1", ms=4)
    ax[1].plot(Ssel.MK_obs[Ssel.useC], RC[Ssel.useC] / RM.mann15_R(Ssel.MK_obs[Ssel.useC]), "s", color="C2", ms=4,
               mfc="none")
    ax[1].axhline(1, color="k", ls="--", lw=1)
    ax[0].set_ylabel("R (R_sun)")
    ax[1].set_ylabel("R / R_Mann+15")
    ax[1].set_xlabel("M_K")
    ax[1].set_ylim(0.8, 1.2)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_g_relation.png", dpi=130)
    plt.close(fig)

    # rho posteriors
    fig, ax = plt.subplots(figsize=(7, 4))
    for run in ["baseline", "no_EQPeg", "no_EQPeg_no_40EriC", "40EriC_DR4mass", "model_radii", "no_EQPeg_model_radii"]:
        oo, zz = load(run)
        if oo is None:
            continue
        ax.hist(zz["rho_MR"], bins=40, range=(-1, 1), density=True, histtype="step", label=run)
    ax.axhline(0.5, color="k", ls=":", lw=1, label="flat prior")
    ax.set_xlabel("rho_MR")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_rho_posteriors.png", dpi=130)
    plt.close(fig)

    # density scatter vs M_K
    fig, ax = plt.subplots(figsize=(7, 4))
    for run, c in (("baseline", "C0"), ("no_EQPeg_no_40EriC", "C1"), ("no_EQPeg", "C2")):
        oo, _ = load(run)
        if oo is None:
            continue
        d = oo["dens"]
        ax.plot(mk, 100 * np.asarray(d["sd_tot"]), c, label=f"{run}: total")
        ax.plot(mk, 100 * np.asarray(d["sd_rel"]), c + "--", label=f"{run}: relation only")
    ax.set_xlabel("M_K")
    ax.set_ylabel("fractional scatter of density (%)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_density_scatter.png", dpi=130)
    plt.close(fig)

    # nscan
    fn = OUT / "sims_nscan_table.csv"
    if fn.exists():
        D = pd.read_csv(fn)
        fig, ax = plt.subplots(figsize=(6, 4))
        for rho, c in ((0.0, "C0"), (0.9, "C3")):
            G = D[D.rho == rho].groupby("NMR").rho_sd.agg(["mean", "std"]).reset_index()
            ax.errorbar(G.NMR, G["mean"], G["std"], fmt="o-", color=c, label=f"simulated, true rho={rho}")
        F = pd.read_csv(ROOT / "data" / "curated" / "rho_mr_forecast.csv") if (ROOT / "data" / "curated" / "rho_mr_forecast.csv").exists() else None
        ax.axhline(0.577, color="k", ls=":", label="flat prior")
        ax.plot([8, 20, 56], [0.47, 0.37, 0.25], "kx", label="forecast (data report)")
        ax.set_xscale("log")
        ax.set_xlabel("number of stars with mass and radius")
        ax.set_ylabel("posterior sd of rho_MR")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "fig_rho_width_vs_N.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
