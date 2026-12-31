"""Group C predict-and-compare test.

For each group-C system (one or two new epochs only):
  1. Refit Mann's OWN relative astrometry (Table 2 rows only) by least squares, starting
     from Mann's published orbit, to get a best-fit orbit and its covariance (Laplace
     approximation, errors rescaled so the reduced chi-square is 1).
  2. Predict every new literature point from that orbit, with uncertainty from 4000
     draws of the covariance.
  3. Miss significance: 2-D Mahalanobis distance of (new - predicted), using the
     prediction covariance plus the measurement error. Expressed as an equivalent
     Gaussian "sigma" (same tail probability). Refit only if a point misses by > 3 sigma.
Points the harvest flagged as a 180-degree flip are compared with the flipped prediction.

Run: .venv-orbit/bin/python -I plans/orbit_refits/group_c_test.py
Writes plans/orbit_refits/diagnostics/group_C_test.csv
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2, norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prep_data import mann_pred, to_xy, GROUP_C, fname  # noqa: E402

PAR = ["P", "a", "e", "i", "omega", "Omega", "T0"]

def resid(p, d):
    el = dict(zip(PAR, p))
    dra, ddec = mann_pred(el, d.epoch.values)
    x, y = to_xy(d.sep.values, d.pa.values)
    ur = np.vstack([np.sin(np.radians(d.pa)), np.cos(np.radians(d.pa))])
    ut = np.vstack([np.cos(np.radians(d.pa)), -np.sin(np.radians(d.pa))])
    rx, ry = x - dra, y - ddec
    sr = d.e_sep.values; st = d.sep.values * np.radians(d.e_pa.values)
    return np.concatenate([(rx * ur[0] + ry * ur[1]) / sr, (rx * ut[0] + ry * ut[1]) / st])

def main():
    rows = []
    rng = np.random.default_rng(1)
    for name in GROUP_C:
        dirn = HERE / "inputs" / fname(name)
        meta = json.load(open(dirn / "meta.json"))
        g = pd.read_csv(dirn / "ground.csv")
        mann = g[g.origin == "mann19_table2"]
        new = g[g.origin != "mann19_table2"]
        el0 = meta["mann"]["elements"]
        p0 = np.array([el0[k] for k in PAR], float)
        fit = least_squares(resid, p0, args=(mann,), x_scale=np.maximum(abs(p0) * 1e-3, 1e-3))
        dof = max(1, 2 * len(mann) - len(PAR))
        chi2nu = 2 * fit.cost / dof
        J = fit.jac
        cov = np.linalg.pinv(J.T @ J) * max(chi2nu, 1.0)
        draws = rng.multivariate_normal(fit.x, cov, size=4000)
        for _, r in new.iterrows():
            flipped = "flip" in str(r.get("lit_flag", ""))
            preds = np.array([mann_pred(dict(zip(PAR, dd)), np.array([r.epoch])) for dd in draws])[:, :, 0]
            sgn = -1 if flipped else 1
            pmean = sgn * preds.mean(0); pcov = np.cov(preds.T)
            x, y = to_xy(r.sep, r.pa)
            pa = np.radians(r.pa)
            ur = np.array([np.sin(pa), np.cos(pa)]); ut = np.array([np.cos(pa), -np.sin(pa)])
            mcov = r.e_sep ** 2 * np.outer(ur, ur) + (r.sep * np.radians(r.e_pa)) ** 2 * np.outer(ut, ut)
            dv = np.array([x, y]) - pmean
            m2 = float(dv @ np.linalg.solve(pcov + mcov, dv))
            p = chi2.sf(m2, 2)
            sig = float(norm.isf(p / 2)) if p > 0 else np.inf
            rows.append(dict(name=name, epoch_yr=2000 + (r.epoch - 51544.5) / 365.25, source=r.source,
                             sep=r.sep, pa=r.pa, err_imputed=int(r.err_imputed), compared_as_flip=flipped,
                             oc_mas=float(np.hypot(*dv)), pred_err_mas=float(np.sqrt(np.trace(pcov))),
                             meas_err_mas=float(np.sqrt(np.trace(mcov))), miss_sigma=sig,
                             mann_refit_chi2nu=chi2nu, mann_refit_vs_published_dP_yr=fit.x[0] - p0[0]))
    df = pd.DataFrame(rows)
    df["refit_needed"] = df.miss_sigma > 3
    df.to_csv(HERE / "diagnostics/group_C_test.csv", index=False, float_format="%.5g")
    print(df[["name", "epoch_yr", "source", "compared_as_flip", "oc_mas", "pred_err_mas", "meas_err_mas",
              "err_imputed", "miss_sigma", "refit_needed"]].to_string())

if __name__ == "__main__":
    main()
