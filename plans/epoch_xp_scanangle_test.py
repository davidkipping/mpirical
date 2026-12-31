"""Test whether DR4 epoch XP spectra of Gl 234 A carry a scan-angle-dependent signature of the
companion Gl 234 B (rho ~1.1", dG = 2.3). Uses the epoch XP DataLink file and the commanded scan law.
Approximations: scan angle taken from the nearest commanded-scan-law sample whose FoV centre is
closest to the target; relative B-A position fixed at the DR4 catalogue positions (orbital motion
over the mission ignored, P = 16.5 yr)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); from tap import q
E = sys.argv[1] if len(sys.argv) > 1 else "scratch/rt_EPOCH_SPECTRUM_XP_DATAMODEL_GAIA_csv.out"
e = pd.read_csv(E).dropna(subset=["bp_obs_time"])
sl = pd.read_csv("plans/xp_data/gl234_scanlaw.csv")
ra0, de0 = 97.35106759679338, -2.8174748763110835
pos = q("select source_id, ra, dec from gaiadr4.gaia_source where source_id in (3117120863523946368,3117120863525952000)").set_index("source_id")
A, B = pos.loc[3117120863523946368], pos.loc[3117120863525952000]
dE = (B.ra - A.ra) * np.cos(np.radians(A.dec)) * 3.6e6; dN = (B.dec - A.dec) * 3.6e6
print(f"B-A offset: dE={dE:.0f} mas dN={dN:.0f} mas, rho={np.hypot(dE,dN):.0f} mas")
def sep(ra, de):
    r1, d1, r2, d2 = map(np.radians, (ra, de, ra0, de0))
    return np.degrees(np.arccos(np.clip(np.sin(d1)*np.sin(d2)+np.cos(d1)*np.cos(d2)*np.cos(r1-r2), -1, 1)))
psi = []
for t in e.bp_obs_time:
    s = sl[np.abs(sl.jd_time - t) < 0.0008]
    best = (99, np.nan)
    for _, r in s.iterrows():
        for f in ("1", "2"):
            dd = sep(r[f"ra_fov{f}"], r[f"dec_fov{f}"])
            if dd < best[0]: best = (dd, r[f"scan_angle_fov{f}"])
    psi.append(best[1])
e["psi"] = np.array(psi)
# Gaia scan angle psi measured from local north towards east; AL unit vector = (sin psi, cos psi) in (E,N)
e["dAL"] = dE*np.sin(np.radians(e.psi)) + dN*np.cos(np.radians(e.psi))
P = lambda s: np.array([float(x) for x in s.strip("()").split(",")])
out = []
for _, r in e.iterrows():
    for b in ("bp", "rp"):
        f = P(r[f"{b}_flux"]); x = P(r[f"{b}_pseudo_wavelength"])
        m = np.isfinite(f)
        out.append(dict(transit=r.transit_id, band=b, dAL=r.dAL, psi=r.psi, tot=np.nansum(f),
                        cen=np.sum(f[m]*x[m])/np.sum(f[m]), ac_ce=r[f"{b}_ac_ce"]))
o = pd.DataFrame(out)
for b in ("bp", "rp"):
    s = o[(o.band == b) & np.isfinite(o.dAL)]
    A_ = np.vstack([np.ones(len(s)), s.dAL/59.0]).T
    c, res, *_ = np.linalg.lstsq(A_, s.cen, rcond=None)
    rr = s.cen - A_ @ c
    print(f"{b}: N={len(s)} centroid = {c[0]:.2f} + {c[1]:.3f} * (dAL/59mas) [samples]; "
          f"scatter {rr.std():.3f}; corr(cen,dAL)={np.corrcoef(s.cen,s.dAL)[0,1]:.2f}; "
          f"corr(tot,|dAL|)={np.corrcoef(s.tot,np.abs(s.dAL))[0,1]:.2f}")
o.to_csv("plans/xp_data/gl234_epoch_centroids.csv", index=False)
