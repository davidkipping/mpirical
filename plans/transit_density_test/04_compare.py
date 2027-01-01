"""Step 4: mpirical densities for the hosts of tidally circularised planets, compared with the transit densities.

Cuts (host): not a false positive; Gaia DR4 parallax; RUWE < 1.4; 2MASS Ks quality 'A' and no contamination flag;
no Gaia DR4 source within 5" that is less than 3 mag fainter in G; accepted by mpirical (its own limits).
Cuts (transit): tau_e < 0.1 Gyr (step 3); a real posterior (sd > 0.001 dex).
One planet per star for the statistics: the one with the most precise transit density (multi-planet systems share
one mpirical density, so using every planet would double-count it). Figures and all planets are kept in the outputs.

Agreement per star: z = Phi^-1(P(x_transit > x_mpirical)), from 200 000 independent pairs of samples of the two
posteriors (x = log10 rho / kg m^-3). This does not assume either posterior is Gaussian (transit posteriors can be
skewed by the a/R*-impact parameter degeneracy). If both are honest, z ~ N(0, 1).
Offset and extra scatter: delta = median(x_tr) - median(x_mp) ~ N(mu, sd_tr^2 + sd_mp^2 + s^2), maximum likelihood.

Outputs: plans/transit_density_test/results.csv, summary.txt, fig_transit_vs_mpirical.pdf/.png
"""
import glob, os, sys, numpy as np, pandas as pd
from math import erf, sqrt
sys.path.insert(0, "src")
import mpirical
from scipy import stats, optimize
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

TURIN = os.path.expanduser("~/turin")
D = "data/raw/transit_density_test/"
OUTD = "plans/transit_density_test/"
p = pd.read_csv(D + "planets.csv")
g = pd.read_csv(D + "hosts_gaia.csv")
p = p.merge(g, on="host", how="left")

log = []
def note(s):
    print(s); log.append(s)

def kchar(flag, i=2):
    return flag[i] if isinstance(flag, str) and len(flag) == 3 else "?"

c = p[p.circular & p.lr_med.notna() & (p.lr_sd > 1e-3) & (p.disposition != "FP")].copy()
note(f"tidally circularised planets with a transit density: {len(c)} ({c.host.nunique()} stars)")
cuts = [("Gaia DR4 parallax", c.parallax.notna()),
        ("RUWE < 1.4", c.ruwe < 1.4),
        ("2MASS Ks quality A, no contamination flag", (c.qflg.map(kchar) == "A") & (c.cflg.map(kchar) == "0")),
        ("no Gaia source within 5\" and < 3 mag fainter", ~(c.nb5_dG_min < 3.0))]
keep = pd.Series(True, index=c.index)
for lab, m in cuts:
    keep &= m.fillna(False)
    note(f"  after {lab}: {keep.sum()} planets, {c[keep].host.nunique()} stars")
c = c[keep].copy()

# mpirical for each star
res, refused = {}, {}
for hst, row in c.drop_duplicates("host").set_index("host").iterrows():
    try:
        r = mpirical.estimate(row.parallax, row.parallax_error, row.kmag, row.e_kmag, n_samples=100_000, seed=7, rhodist=True)
        res[hst] = r
    except mpirical.OutOfRangeError as e:
        refused[hst] = str(e)
c = c[c.host.isin(res)].copy()
note(f"  accepted by mpirical: {len(c)} planets, {c.host.nunique()} stars ({len(refused)} stars refused: "
     f"{sum('outside the calibrated' in v for v in refused.values())} outside M_K 4.0-10.5, "
     f"{sum('edge' in v for v in refused.values())} too near the edge, {sum('parallax /' in v for v in refused.values())} imprecise parallax)")

rng = np.random.default_rng(11)
out = []
for i, row in c.iterrows():
    r = res[row.host]
    xm = r.samples["log10_density_si"]
    xt = pd.read_csv(f"{TURIN}/{row['name']}/{row.rho_file}", comment="#").iloc[:, 0].to_numpy(float)
    xt = xt[np.isfinite(xt)]
    a, b = rng.choice(xt, 200_000), rng.choice(xm, 200_000)
    pgt = np.clip(np.mean(a > b), 0.5 / 200_000, 1 - 0.5 / 200_000)
    out.append(dict(name=row["name"], host=row.host, mission=row.mission, period=row.period, pl_rade=row.pl_rade,
                    multiplicity=row.multiplicity, tau_e_gyr=row.tau_e_gyr, MK=r.mk.median, parallax=row.parallax,
                    kmag=row.kmag, ruwe=row.ruwe, mp_med=np.median(xm), mp_sd=xm.std(), mp_q16=np.percentile(xm, 16),
                    mp_q84=np.percentile(xm, 84), tr_med=row.lr_med, tr_sd=row.lr_sd, tr_q16=row.lr_q16, tr_q84=row.lr_q84,
                    p_tr_gt_mp=pgt, z=stats.norm.ppf(pgt), delta=row.lr_med - np.median(xm)))
R = pd.DataFrame(out)
R["best_of_star"] = R.groupby("host").tr_sd.transform("min") == R.tr_sd
R.to_csv(OUTD + "results.csv", index=False)


def fit_offset(d, sd):
    def nll(t):
        mu, ls = t; v = sd ** 2 + np.exp(ls) ** 2
        return 0.5 * np.sum((d - mu) ** 2 / v + np.log(v))
    f = optimize.minimize(nll, [0.0, np.log(0.02)], method="Nelder-Mead")
    H = np.zeros((2, 2)); e = 1e-4                             # numerical Hessian for the errors
    for j in range(2):
        for k in range(2):
            t = f.x.copy()
            def fv(dj, dk):
                u = t.copy(); u[j] += dj; u[k] += dk; return nll(u)
            H[j, k] = (fv(e, e) - fv(e, -e) - fv(-e, e) + fv(-e, -e)) / (4 * e * e)
    cov = np.linalg.inv(H)
    return f.x[0], np.sqrt(cov[0, 0]), np.exp(f.x[1]), np.exp(f.x[1]) * np.sqrt(cov[1, 1])


note("")
note("one planet per star (the most precise transit density); x = log10(rho / kg m^-3)")
S = R[R.best_of_star]
for lab, m in [("all", S.tr_sd < 99), ("transit sd < 0.2 dex", S.tr_sd < 0.2), ("transit sd < 0.1 dex", S.tr_sd < 0.1),
               ("transit sd < 0.2 dex, single-planet systems", (S.tr_sd < 0.2) & (S.multiplicity == 1))]:
    s = S[m]
    if len(s) < 3:
        note(f"  {lab}: {len(s)} stars (too few)"); continue
    mu, emu, sc, esc = fit_offset(s.delta.values, np.hypot(s.tr_sd.values, s.mp_sd.values))
    z = s.z.values
    note(f"  {lab}: {len(s)} stars | offset transit - mpirical {mu:+.3f} +- {emu:.3f} dex ({100*(10**mu-1):+.1f}%), "
         f"extra scatter {sc:.3f} +- {esc:.3f} dex | z: mean {z.mean():+.2f}, sd {z.std(ddof=1):.2f}, "
         f"|z|<1: {np.mean(abs(z) < 1):.0%}, |z|<2: {np.mean(abs(z) < 2):.0%}, KS p vs N(0,1) {stats.kstest(z, 'norm').pvalue:.2f}")
note("")
note("in bins of M_K (one planet per star, transit sd < 0.2 dex):")
s0 = S[S.tr_sd < 0.2]
for lo, hi in [(4.0, 5.5), (5.5, 7.0), (7.0, 8.5), (8.5, 10.5)]:
    s = s0[(s0.MK >= lo) & (s0.MK < hi)]
    if len(s) >= 3:
        mu, emu, sc, esc = fit_offset(s.delta.values, np.hypot(s.tr_sd.values, s.mp_sd.values))
        note(f"  M_K {lo}-{hi}: {len(s):3d} stars, offset {mu:+.3f} +- {emu:.3f} dex, extra scatter {sc:.3f}, mean z {s.z.mean():+.2f}")
    else:
        note(f"  M_K {lo}-{hi}: {len(s)} stars")
open(OUTD + "summary.txt", "w").write("\n".join(log) + "\n")

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
prec = S.tr_sd < 0.2
cm = plt.get_cmap("viridis")
for sub, alpha, ms in [(S[~prec], 0.18, 3), (S[prec], 0.9, 5)]:
    ax[0].errorbar(sub.mp_med, sub.tr_med, xerr=[sub.mp_med - sub.mp_q16, sub.mp_q84 - sub.mp_med],
                   yerr=[sub.tr_med - sub.tr_q16, sub.tr_q84 - sub.tr_med], fmt="none", ecolor="0.6", alpha=alpha, lw=0.8)
    sc_ = ax[0].scatter(sub.mp_med, sub.tr_med, c=sub.MK, cmap=cm, vmin=4, vmax=10.5, s=ms ** 2, alpha=alpha, zorder=3)
lim = [min(S.mp_med.min(), 3.0) - 0.1, max(S.mp_med.max(), 4.8) + 0.2]
ax[0].plot(lim, lim, "k-", lw=0.8)
ax[0].set_xlim(lim); ax[0].set_ylim(lim[0] - 0.6, lim[1] + 0.6)
ax[0].set_xlabel(r"mpirical $\log_{10}(\rho_\star\,/\,\mathrm{kg\,m^{-3}})$")
ax[0].set_ylabel(r"transit $\log_{10}(\rho_\star\,/\,\mathrm{kg\,m^{-3}})$ (circular)")
ax[0].set_title("One planet per star (faint: transit error > 0.2 dex)", fontsize=9)
plt.colorbar(sc_, ax=ax[0], label=r"$M_K$")

s = S[prec]
ax[1].errorbar(s.MK, s.delta, yerr=np.hypot(s.tr_sd, s.mp_sd), fmt="o", ms=4, color="C0", ecolor="0.6", lw=0.8)
ax[1].axhline(0, color="k", lw=0.8)
mu, emu, sc, esc = fit_offset(s.delta.values, np.hypot(s.tr_sd.values, s.mp_sd.values))
ax[1].axhspan(mu - emu, mu + emu, color="C1", alpha=0.3, label=f"mean offset {mu:+.3f} $\\pm$ {emu:.3f} dex")
ax[1].set_xlabel(r"$M_K$"); ax[1].set_ylabel(r"transit $-$ mpirical  (dex)")
ax[1].set_title("Transit error < 0.2 dex", fontsize=9); ax[1].legend(fontsize=8)

zz = np.linspace(-4, 4, 200)
ax[2].hist(np.clip(s.z, -4, 4), bins=np.arange(-4, 4.01, 0.5), density=True, color="C0", alpha=0.6,
           label=f"{len(s)} stars, transit error < 0.2 dex")
ax[2].plot(zz, stats.norm.pdf(zz), "k-", label="N(0, 1): both honest")
ax[2].set_xlabel(r"$z = \Phi^{-1}[P(\rho_{\rm transit} > \rho_{\rm mpirical})]$"); ax[2].set_ylabel("density")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUTD + "fig_transit_vs_mpirical.pdf"); fig.savefig(OUTD + "fig_transit_vs_mpirical.png", dpi=130)
note(f"figure: {OUTD}fig_transit_vs_mpirical.pdf")
