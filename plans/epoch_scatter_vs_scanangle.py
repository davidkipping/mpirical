"""Scratch: within-transit normalised scatter vs along-scan projected separation of the companion.
Usage: python -I epoch_scatter_vs_scanangle.py <ecsv file> <sep_mas> <PA_deg>"""
import sys, numpy as np
from astropy.table import Table
t = Table.read(sys.argv[1], format="ascii.ecsv"); sep, pa = float(sys.argv[2]), float(sys.argv[3])
out = []
for row in t:
    w = np.asarray(row["centroid_pos_al"], float); s = np.asarray(row["centroid_pos_error_al"], float)
    tt = np.asarray(row["obs_time_tcb"], float)/1e9; u = np.asarray(row["used_by_agis_al"], bool)
    psi = np.asarray(row["scan_pos_angle"], float); m = u & np.isfinite(w) & np.isfinite(s); m[0] = False
    if m.sum() < 5: continue
    A = np.vstack([np.ones(m.sum()), tt[m]-tt[m].mean()]).T
    c, *_ = np.linalg.lstsq(A/s[m,None], w[m]/s[m], rcond=None)
    chi = np.sqrt((((w[m]-A@c)/s[m])**2).sum()/(m.sum()-2))
    out.append((abs(sep*np.cos(np.radians(np.nanmedian(psi)-pa))), abs(sep*np.sin(np.radians(np.nanmedian(psi)-pa))), chi, bool(row["multipeak"])))
o = np.array(out, float)
for lo, hi in [(0,150),(150,300),(300,450),(450,700)]:
    k = (o[:,0]>=lo)&(o[:,0]<hi)
    if k.any(): print(f"|AL sep| {lo:3d}-{hi:3d} mas: n={k.sum():3d} median sqrt(chi2_red)={np.median(o[k,2]):.2f}  frac multipeak={o[k,3].mean():.2f}  median |AC sep|={np.median(o[k,1]):.0f}")
