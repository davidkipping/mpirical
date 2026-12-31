"""Figures and numbers for paper/mass_mk_dr4.tex. Run: PYTHONPATH=. .venv-hbm/bin/python paper/make_figures.py"""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from hbm.relation import mann19_log10M
P = "hbm/results/production/"
LN10 = np.log(10)
plt.rcParams.update({"font.size": 9, "figure.dpi": 200})

# Fig 1: relation relative to Mann+19 published
fig, ax = plt.subplots(2, 1, figsize=(3.5, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1.3]})
for run, lab, c in [("baseline_bern_n4000", "This work (baseline)", "#1f5fa8"), ("mann_total_bern", "Mann+19 data, this code", "#c05a1a")]:
    z = np.load(P + f"{run}_draws.npz"); mk = z["mk"]; d = (z["log10M"] - mann19_log10M(mk)) * LN10 * 100
    lo, med, hi = np.percentile(d, [16, 50, 84], axis=0)
    ax[0].fill_between(mk, lo, hi, color=c, alpha=0.3, lw=0); ax[0].plot(mk, med, color=c, lw=1.2, label=lab)
    sd = z["log10M"].std(0) * LN10 * 100
    ax[1].plot(mk, sd, color=c, lw=1.2)
ax[0].axhline(0, color="k", lw=0.6); ax[0].set_ylabel(r"$\Delta M_\star$ vs. Mann+19 (%)"); ax[0].legend(frameon=False, fontsize=7)
ax[0].set_ylim(-8, 10)
ax[1].set_ylabel(r"1$\sigma$ of relation (%)"); ax[1].set_xlabel(r"$M_{K_S}$ (mag)"); ax[1].set_ylim(0, 4)
fig.tight_layout(); fig.savefig("paper/fig_relation_vs_mann.pdf")

# Fig 2: scatter posteriors
fig, ax = plt.subplots(figsize=(3.5, 2.4))
for run, lab, c, ls in [("baseline_bern_n4000", "70 systems, per star", "#1f5fa8", "-"), ("new_total_bern", "70 systems, on total", "#1f5fa8", "--"),
                        ("mann_perstar_bern", "Mann data, per star", "#c05a1a", "-"), ("mann_total_bern", "Mann data, on total", "#c05a1a", "--")]:
    s = np.load(P + f"{run}_draws.npz")["sigma0"] * 100
    h, e = np.histogram(s, bins=60, range=(0, 6), density=True)
    ax.step(e[:-1], h, where="post", color=c, ls=ls, lw=1.1, label=lab)
ax.set_xlabel(r"intrinsic scatter (%)"); ax.set_ylabel("posterior density"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("paper/fig_scatter.pdf")

# numbers for tables
b = json.load(open(P + "baseline_bern_n4000.json"))
z = np.load(P + "baseline_bern_n4000_draws.npz")
print("coeff mean", b["a_mean"]); print("coeff sd", b["a_sd"])
