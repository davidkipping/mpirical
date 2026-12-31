"""Scratch feasibility test: within-transit (per-CCD) scatter of DR4 epoch_astrometry vs formal errors.
Orbital motion within one ~40 s field-of-view transit is negligible, so the normalised scatter of AF CCD
centroids about the transit mean (after the AL linear drift across the 9 AF CCDs is removed? -> no: the
local-plane w coordinate already refers to a common reference point; we fit a mean+slope in time per
transit to absorb residual attitude drift) tests the per-CCD error calibration independently of any orbit.
Usage: python -I epoch_within_transit_scatter.py <dir with EPOCH_ASTROMETRY_*.ecsv>"""
import sys, glob, numpy as np
from astropy.table import Table
for f in sorted(glob.glob(sys.argv[1] + "/*.ecsv")):
    t = Table.read(f, format="ascii.ecsv")
    z_all, z_mp, z_nomp, terr, tmed, nccd = [], [], [], [], [], []
    for row in t:
        w = np.asarray(row["centroid_pos_al"], float); s = np.asarray(row["centroid_pos_error_al"], float)
        tt = np.asarray(row["obs_time_tcb"], float) / 1e9; u = np.asarray(row["used_by_agis_al"], bool)
        m = u & np.isfinite(w) & np.isfinite(s)
        m[0] = False                      # drop SM (first entry), as DPAC recommends
        if m.sum() < 5: continue
        A = np.vstack([np.ones(m.sum()), tt[m] - tt[m].mean()]).T
        c, *_ = np.linalg.lstsq(A / s[m, None], w[m] / s[m], rcond=None)
        r = (w[m] - A @ c) / s[m]
        chi2r = (r**2).sum() / (m.sum() - 2)
        z_all.append(chi2r); (z_mp if row["multipeak"] else z_nomp).append(chi2r)
        terr.append(1/np.sqrt((1/s[m]**2).sum())); nccd.append(m.sum())
    z_all = np.array(z_all)
    print(f.split("_")[-1], f"transits={len(z_all)} medCCD={np.median(nccd):.0f}",
          f"sqrt(median chi2_red)={np.sqrt(np.median(z_all)):.2f}",
          f"multipeak={np.sqrt(np.median(z_mp)) if z_mp else np.nan:.2f} (n={len(z_mp)})",
          f"single={np.sqrt(np.median(z_nomp)):.2f}", f"median transit sigma={np.median(terr):.3f} mas")
