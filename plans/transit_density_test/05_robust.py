"""Step 5: robust comparison. Several transit densities are off by factors of 6-200, far beyond any stellar
explanation (mpirical's density error is ~7%): blends or eclipsing binaries among the candidates, a disintegrating
planet (KOI-2700.01), very short or grazing transits. We therefore fit a mixture (Hogg, Bovy & Lang 2010):

    delta_i = x_tr,i - x_mp,i  ~  (1 - f) N(mu, sd_i^2 + s^2)  +  f N(0, sd_i^2 + W^2),   W = 1 dex,

x = log10(rho / kg m^-3), sd_i^2 = sd_tr^2 + sd_mp^2. mu is the mean offset of the good population, s its extra
scatter beyond the quoted errors, f the outlier fraction. Each star's probability of being an outlier is reported.
Uncertainties by bootstrap over stars (2000 resamples).
Outputs: plans/transit_density_test/robust_summary.txt, fig_transit_vs_mpirical.pdf/.png (replaces step 4's figure),
results_robust.csv
"""
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore", category=RuntimeWarning)   # exp overflow at extreme optimiser trial values
from scipy import stats, optimize
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUTD = "plans/transit_density_test/"
W = 1.0
R = pd.read_csv(OUTD + "results.csv")
S = R[R.best_of_star].copy()
S["sd"] = np.hypot(S.tr_sd, S.mp_sd)


def comps(t, d, sd):
    mu, ls, lf = t
    s, f = np.exp(ls), 1 / (1 + np.exp(-lf))
    g = (1 - f) * stats.norm.pdf(d, mu, np.sqrt(sd ** 2 + s ** 2))
    o = f * stats.norm.pdf(d, 0.0, np.sqrt(sd ** 2 + W ** 2))
    return g, o


def fit(d, sd):
    nll = lambda t: -np.sum(np.log(np.sum(comps(t, d, sd), axis=0) + 1e-300))
    best = min((optimize.minimize(nll, [m0, np.log(0.03), -2.0], method="Nelder-Mead",
                                  options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000)) for m0 in (-0.05, 0.0, 0.05)),
               key=lambda r: r.fun)
    mu, ls, lf = best.x
    return mu, np.exp(ls), 1 / (1 + np.exp(-lf)), best.x


log = []
def note(s):
    print(s); log.append(s)


def report(lab, s, nboot=2000, seed=0):
    d, sd = s.delta.values, s.sd.values
    mu, sc, f, t = fit(d, sd)
    g, o = comps(t, d, sd)
    pout = o / (g + o)
    rng = np.random.default_rng(seed)
    B = np.array([fit(d[i], sd[i])[:3] for i in (rng.integers(0, len(d), len(d)) for _ in range(nboot))])
    emu, esc = B[:, 0].std(), B[:, 1].std()
    good = pout < 0.5
    z = s.z.values[good]
    note(f"{lab}: {len(s)} stars, {np.sum(~good)} outliers (P > 0.5)")
    note(f"    good population: offset transit - mpirical {mu:+.3f} +- {emu:.3f} dex ({100 * (10 ** mu - 1):+.1f}%), "
         f"extra scatter {sc:.3f} +- {esc:.3f} dex (95% upper {np.percentile(B[:, 1], 95):.3f}); outlier fraction {f:.2f}")
    note(f"    good population z: mean {z.mean():+.2f}, sd {z.std(ddof=1):.2f}, |z|<1 {np.mean(abs(z) < 1):.0%} "
         f"(expect 68%), |z|<2 {np.mean(abs(z) < 2):.0%} (expect 95%), KS p vs N(0,1) {stats.kstest(z, 'norm').pvalue:.2f}")
    return pout, mu, emu, sc


for cut in (0.2, 0.1, 0.3):
    s = S[S.tr_sd < cut]
    pout, mu, emu, sc = report(f"transit sd < {cut} dex", s)
    if cut == 0.2:
        S.loc[s.index, "p_outlier"] = pout
        keep = (mu, emu, sc)
s = S[(S.tr_sd < 0.2) & (S.multiplicity == 1)]
report("transit sd < 0.2 dex, single-planet systems", s)

s = S[(S.tr_sd < 0.2)]
note("")
note("outliers (transit sd < 0.2 dex, P(outlier) > 0.5):")
for _, r in s[s.p_outlier > 0.5].sort_values("delta").iterrows():
    note(f"    {r['name']:12s} P = {r.period:.3f} d, Rp = {r.pl_rade:.1f} R_E, M_K = {r.MK:.2f}: transit - mpirical "
         f"{r.delta:+.2f} dex (factor {10 ** r.delta:.3g}), P(outlier) = {r.p_outlier:.3f}")
good = s[s.p_outlier < 0.5]
note("")
note("good population by M_K (transit sd < 0.2 dex), weighted mean offset (quoted errors + fitted extra scatter):")
for lo, hi in [(4.0, 4.7), (4.7, 5.5), (5.5, 8.0)]:
    g = good[(good.MK >= lo) & (good.MK < hi)]
    if len(g):
        w = 1 / (g.sd ** 2 + keep[2] ** 2)
        m = np.sum(w * g.delta) / np.sum(w)
        note(f"    M_K {lo}-{hi}: {len(g):2d} stars, offset {m:+.3f} +- {1 / np.sqrt(np.sum(w)):.3f} dex")
open(OUTD + "robust_summary.txt", "w").write("\n".join(log) + "\n")
S.to_csv(OUTD + "results_robust.csv", index=False)

# ------------------------------------------------------------------ figure
mu, emu, sc = keep
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.9))
faint = S.tr_sd >= 0.2
out = (S.tr_sd < 0.2) & (S.p_outlier > 0.5)
gd = (S.tr_sd < 0.2) & (S.p_outlier <= 0.5)
a = ax[0]
a.errorbar(S[faint].mp_med, S[faint].tr_med, yerr=[S[faint].tr_med - S[faint].tr_q16, S[faint].tr_q84 - S[faint].tr_med],
           fmt="o", ms=2.5, color="0.75", ecolor="0.85", lw=0.6, label="transit error > 0.2 dex")
a.errorbar(S[out].mp_med, S[out].tr_med, yerr=[S[out].tr_med - S[out].tr_q16, S[out].tr_q84 - S[out].tr_med],
           fmt="x", ms=6, color="C3", ecolor="C3", lw=0.8, label="outliers (blend, EB, disintegrating...)")
a.errorbar(S[gd].mp_med, S[gd].tr_med, xerr=[S[gd].mp_med - S[gd].mp_q16, S[gd].mp_q84 - S[gd].mp_med],
           yerr=[S[gd].tr_med - S[gd].tr_q16, S[gd].tr_q84 - S[gd].tr_med], fmt="o", ms=5, color="C0", ecolor="C0",
           lw=0.9, label="transit error < 0.2 dex")
lim = [3.2, 4.7]
a.plot(lim, lim, "k-", lw=0.8); a.set_xlim(lim); a.set_ylim(2.4, 5.0)
a.set_xlabel(r"mpirical $\log_{10}(\rho_\star\,/\,\mathrm{kg\,m^{-3}})$")
a.set_ylabel(r"transit $\log_{10}(\rho_\star\,/\,\mathrm{kg\,m^{-3}})$, circular orbit")
a.legend(fontsize=7.5, loc="upper left")
n_off = int(((S.tr_med < 2.4) | (S.tr_med > 5.0)).sum())
a.set_title(f"Hosts of tidally circularised planets ({n_off} points off the scale)", fontsize=9)

a = ax[1]
a.errorbar(S[gd].MK, S[gd].delta, yerr=S[gd].sd, fmt="o", ms=5, color="C0", ecolor="C0", lw=0.9)
yl = (-0.45, 0.45)
for _, r in S[out].iterrows():
    y = np.clip(r.delta, yl[0] + 0.04, yl[1] - 0.04)
    a.annotate("", xy=(r.MK, y + np.sign(r.delta) * 0.035), xytext=(r.MK, y - np.sign(r.delta) * 0.02),
               arrowprops=dict(arrowstyle="->", color="C3"))
a.axhline(0, color="k", lw=0.8)
a.axhspan(mu - emu, mu + emu, color="C1", alpha=0.35, label=f"offset {mu:+.3f} $\\pm$ {emu:.3f} dex")
a.fill_between([3.9, 8.0], -0.029, 0.029, color="0.85", zorder=0, label="mpirical's own 1$\\sigma$ (~0.03 dex)")
a.set_xlim(3.9, 8.0); a.set_ylim(*yl)
a.set_xlabel(r"$M_K$"); a.set_ylabel(r"transit $-$ mpirical (dex)")
a.legend(fontsize=7.5, loc="upper left"); a.set_title("Arrows: outliers, off the scale", fontsize=9)

a = ax[2]
zz = np.linspace(-4, 4, 200)
a.hist(S[gd].z, bins=np.arange(-4, 4.01, 0.5), density=True, color="C0", alpha=0.6, label=f"{gd.sum()} stars (not outliers)")
a.plot(zz, stats.norm.pdf(zz), "k-", label="N(0, 1)")
a.set_xlabel(r"$z = \Phi^{-1}[P(\rho_{\rm transit} > \rho_{\rm mpirical})]$"); a.set_ylabel("probability density")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUTD + "fig_transit_vs_mpirical.pdf"); fig.savefig(OUTD + "fig_transit_vs_mpirical.png", dpi=130)
