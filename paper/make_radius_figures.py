"""Radius/density figures for paper/mass_mk_dr4.tex from the adopted joint fit (hbm/results/radius/rec_teff_free_jitter_production_long).
Usage (from the project root): PYTHONPATH=. .venv-hbm/bin/python paper/make_radius_figures.py"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hbm import radius as RM

P = "hbm/results/radius/"
RUN = "rec_teff_free_jitter_production_long"
o = json.load(open(P + RUN + ".json"))
z = np.load(P + RUN + "_draws.npz")
mk = z["mk"]
LN10 = np.log(10)

# ---- radius relation with data
S = pd.read_csv("hbm/data/radius_singles.csv", comment="#")
Ssel = RM.select_singles(S, RM.RadiusConfig())
g = z["log10R"].astype(float)
Rm = RM.mann15_R(mk)
fig, ax = plt.subplots(2, 1, figsize=(6.5, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.2]))
for a, ref in ((ax[0], 1.0), (ax[1], Rm)):
    lo, mid, hi = (np.percentile(10 ** g, p, 0) / ref for p in (16, 50, 84))
    a.fill_between(mk, lo, hi, color="#1f5fa8", alpha=0.3, lw=0)
    a.plot(mk, mid, color="#1f5fa8", label="This work, $g(M_K)$ (68% band)")
ax[0].plot(mk, Rm, "k--", lw=1, label="Mann et al. (2015)")
uB, uC = Ssel.useB.astype(bool), Ssel.useC.astype(bool)
for a, ref in ((ax[0], None), (ax[1], "ratio")):
    for m, col, mkr, lab, R in ((uB, "#c05a1a", ".", "Bolometric flux + Teff + parallax", Ssel.R_M15_DR4),
                                (uC, "#2a8a3a", "s", "Interferometry", Ssel.R_C_DR4)):
        y = R[m] if ref is None else R[m] / RM.mann15_R(Ssel.MK_obs[m].to_numpy())
        a.plot(Ssel.MK_obs[m], y, mkr, color=col, ms=4 if mkr == "." else 4, mfc="none" if mkr == "s" else col,
               label=lab if ref is None else None)
ax[1].axhline(1, color="k", ls="--", lw=1)
ax[0].set_ylabel(r"$R\ (R_\odot)$"); ax[1].set_ylabel(r"$R\,/\,R_{\rm Mann+15}$")
ax[1].set_xlabel(r"$M_{K_S}$"); ax[0].set_xlim(3.75, 10.5); ax[1].set_ylim(0.8, 1.25)
ax[0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("paper/fig_radius.pdf"); plt.close(fig)

# ---- density scatter vs M_K
d = o["dens"]; dm = np.array(d["mk"])
f = z["log10M"].astype(float)
fp, gp = np.gradient(np.median(f, 0), mk), np.gradient(np.median(g, 0), mk)
beta = gp / fp                                            # d ln R / d ln M along the relations
kip = np.abs(1 - 3 * beta) * 0.02                         # Kipping et al. chain: rho_MR = +1, sigma_M = 2%
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(dm, 100 * np.array(d["sd_tot"]), color="#1f5fa8", lw=2, label="This work: total")
ax.plot(dm, 100 * np.array(d["sd_int"]), color="#1f5fa8", ls="--", label="intrinsic scatter (marginalised over $\\rho_{MR}$)")
ax.plot(dm, 100 * np.array(d["sd_rel"]), color="#1f5fa8", ls=":", label="relation uncertainty")
ax.plot(mk, 100 * kip, color="#c05a1a", lw=1.5, label="Chain with $\\rho_{MR}=+1$, $\\sigma_M=2\\%$ (Kipping et al.)")
ax.set_xlim(3.75, 10.5); ax.set_ylim(0, 16)
ax.set_xlabel(r"$M_{K_S}$"); ax.set_ylabel(r"fractional scatter in $\rho_\star$ (%)")
ax.legend(fontsize=8, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("paper/fig_density_scatter.pdf"); plt.close(fig)
print("beta at 5,7,9:", [round(float(np.interp(m, mk, beta)), 2) for m in (5, 7, 9)],
      "kipping %:", [round(float(np.interp(m, mk, 100 * kip)), 1) for m in (5, 7, 9)])
