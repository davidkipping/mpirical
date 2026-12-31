"""Scratch: inspect DR4 epoch_astrometry DataLink products for a resolved pair (Gl 234)."""
import sys, glob, numpy as np
from astropy.table import Table
for f in sorted(glob.glob(sys.argv[1] + "/*.ecsv")):
    t = Table.read(f, format="ascii.ecsv")
    print("=====", f.split("/")[-1], len(t), "rows")
    for c in t.colnames:
        v = t[c]; shp = v.shape[1:] if hasattr(v, "shape") else ()
        print(f"  {c:28s} {str(v.dtype):10s} shape={shp} unit={v.unit} ex={v[0] if len(shp)==0 else np.asarray(v[0]).ravel()[:4]}")
    flat = lambda c: np.concatenate([np.atleast_1d(np.asarray(x, float)) for x in t[c]])
    tt = flat("obs_time_tcb")/86400e9  # ns -> d (TCB since J2010?)
    print("  ccd obs:", tt.size, " time span (d):", np.nanmin(tt), np.nanmax(tt), "=", (np.nanmax(tt)-np.nanmin(tt))/365.25, "yr")
    err = flat("centroid_pos_error_al"); used = flat("used_by_agis_al").astype(bool)
    print("  AL err median (mas): all", np.nanmedian(err), " used", np.nanmedian(err[used]), " frac used", used.mean())
    print("  ipd_error_al median", np.nanmedian(flat("ipd_error_al")))
    print("  excess noise (mas) median per transit", np.nanmedian(np.asarray(t["agis_source_excess_noise"], float)))
    for c in ("multipeak", "blended"):
        print(f"  {c}: frac True={np.mean(np.asarray(t[c], bool)):.3f}")
    print("  g_mag median", np.nanmedian(np.asarray(t["g_mag"], float)), " g_class", np.unique(np.asarray(t["g_class"])))
    pa = np.asarray([np.atleast_1d(np.asarray(x,float))[0] for x in t["scan_pos_angle"]])
    print("  scan angle quantiles", np.percentile(pa % 180, [0,25,50,75,100]).round(1))
