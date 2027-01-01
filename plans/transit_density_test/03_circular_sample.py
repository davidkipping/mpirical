"""Step 3: which planets are safely tidally circularised, and the transit density posterior of each.

Eccentricity damping by tides raised on the planet (Goldreich & Soter 1966; e.g. Jackson et al. 2008, eq. 2):
    tau_e = (4/63) Q'_p (M_p / M*) (a / R_p)^5 sqrt(a^3 / (G M*))
- M* from the target catalogue (Mstar_median), not from mpirical, so the selection is independent of the test.
- R_p from the catalogue (pl_rade). M_p from R_p by the Chen & Kipping (2017) mean relation: Terran M = (R/1.008)^(1/0.279)
  below 1.23 R_E, Neptunian M = 2.04 (R/1.23)^(1/0.589) up to 8 R_E; giants (R > 8 R_E) M = 2 M_J, a high value, since a
  heavier planet circularises more slowly.
- Q'_p deliberately high (slow damping): 1e3 rocky (R < 1.6 R_E), 1e5 Neptunes (1.6-8 R_E), 1e6 giants.
A residual e biases the circular-orbit density by ~3 e sin(omega). Damping e from 0.3 to 0.01 takes ln 30 = 3.4 e-folds,
so a star older than 1 Gyr needs tau_e < 0.3 Gyr; we require tau_e < 0.1 Gyr (10 e-folds at 1 Gyr).

Transit density: turin's *_lineph_logrho.csv (linear ephemeris), else *_ttv_logrho.csv; log10(rho / kg m^-3),
circular orbit, no stellar-density prior in any run. Output: data/raw/transit_density_test/planets.csv
"""
import glob, os, numpy as np, pandas as pd
TURIN = os.path.expanduser("~/turin")
OUT = "data/raw/transit_density_test/"
G, MSUN, RSUN, REARTH, MEARTH, MJUP, GYR = 6.67430e-11, 1.98892e30, 6.957e8, 6.371e6, 5.972e24, 1.898e27, 3.156e16
TAU_MAX_GYR = 0.1

h = pd.read_csv(OUT + "hosts.csv")


def planet_mass_earth(r):
    r = np.asarray(r, float)
    return np.where(r < 1.23, (r / 1.008) ** (1 / 0.279),
                    np.where(r < 8.0, 2.04 * (r / 1.23) ** (1 / 0.589), 2.0 * MJUP / MEARTH))


def qprime(r):
    return np.where(r < 1.6, 1e3, np.where(r < 8.0, 1e5, 1e6))


Ms = h.Mstar_median.values * MSUN
Rp = h.pl_rade.values * REARTH
Mp = planet_mass_earth(h.pl_rade.values) * MEARTH
P = h.period.values * 86400.0
a = (G * (Ms + Mp) * P ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
tau = (4 / 63) * qprime(h.pl_rade.values) * (Mp / Ms) * (a / Rp) ** 5 * np.sqrt(a ** 3 / (G * Ms)) / GYR
h["Mp_est_earth"] = Mp / MEARTH
h["a_over_Rstar_cat"] = a / (h.Rstar_median.values * RSUN)
h["tau_e_gyr"] = tau
h["circular"] = tau < TAU_MAX_GYR

# transit density posterior summaries (log10 rho, kg/m^3)
rows = []
for n in h.name:
    files = sorted(glob.glob(f"{TURIN}/{n}/{n}_lineph_logrho.csv")) or sorted(glob.glob(f"{TURIN}/{n}/{n}_ttv_logrho.csv"))
    if not files:
        rows.append({}); continue
    x = pd.read_csv(files[0], comment="#").iloc[:, 0].to_numpy(float)
    x = x[np.isfinite(x)]
    q = np.percentile(x, [2.5, 16, 50, 84, 97.5])
    rows.append(dict(rho_file=os.path.basename(files[0]), n_rho=len(x), lr_mean=x.mean(), lr_sd=x.std(),
                     lr_q025=q[0], lr_q16=q[1], lr_med=q[2], lr_q84=q[3], lr_q975=q[4]))
h = pd.concat([h, pd.DataFrame(rows)], axis=1)
h.to_csv(OUT + "planets.csv", index=False)

ok = h.lr_med.notna() & (h.disposition != "FP")
print(f"planets with a transit density (not false positives): {ok.sum()}")
print(f"  tidally circularised (tau_e < {TAU_MAX_GYR} Gyr): {(ok & h.circular).sum()}")
for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 1e9)]:
    s = ok & (h.period >= lo) & (h.period < hi)
    print(f"  P {lo:>4}-{hi:<5} d: {s.sum():4d} planets, {(s & h.circular).sum():4d} circular")
c = h[ok & h.circular]
print("circular sample: radius range %.2f-%.1f R_E, period %.2f-%.2f d, median tau_e %.2g Gyr, multis %d"
      % (c.pl_rade.min(), c.pl_rade.max(), c.period.min(), c.period.max(), c.tau_e_gyr.median(), (c.multiplicity > 1).sum()))
