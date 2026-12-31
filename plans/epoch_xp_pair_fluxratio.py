"""Per-band flux ratios of close pairs from DR4 EPOCH XP spectra of the primary's window.
The companion's light lands shifted along-scan by dAL (mas) = rho . u_AL(psi); since XP disperse
along scan, the flux-weighted centroid of each epoch spectrum (in samples, 1 sample ~ 59 mas AL)
shifts by ~ f_B * dAL/59 where f_B = F_B/(F_A+F_B) in that band. A linear fit of centroid vs
dAL/59 over ~100 transits gives f_B in BP and RP independently of the astrometric G ratio.
Relative positions per transit are computed from the DR4 resolved_pair_orbit elements
(t_periastron taken relative to J2017.5, checked against catalogue offsets); scan angles from
gaiadr4.commanded_scan_law (nearest FoV centre to target; approximate).
Usage: python plans/epoch_xp_pair_fluxratio.py"""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); from tap import q
v = pd.read_csv("data/curated/mann19_dG_vs_dK_test.csv")
P = lambda s: np.array([float(x) if x.strip() not in ("null", "") else np.nan for x in s.strip("()").split(",")])

def rel_pos(r, t_days_2010):
    t = (t_days_2010 - (2017.5-2010.0)*365.25)                       # days rel. J2017.5
    M = 2*np.pi*(t - r.t_periastron)/r.period; E = M.copy()
    for _ in range(50): E = E - (E - r.eccentricity*np.sin(E) - M)/(1 - r.eccentricity*np.cos(E))
    X = np.cos(E) - r.eccentricity; Y = np.sqrt(1-r.eccentricity**2)*np.sin(E)
    w, W, i, a = np.radians(r.arg_periastron), np.radians(r.pos_ascending_node), np.radians(r.inclination), r.semi_major_axis
    A = a*(np.cos(w)*np.cos(W) - np.sin(w)*np.sin(W)*np.cos(i)); B = a*(np.cos(w)*np.sin(W) + np.sin(w)*np.cos(W)*np.cos(i))
    F = a*(-np.sin(w)*np.cos(W) - np.cos(w)*np.sin(W)*np.cos(i)); G = a*(-np.sin(w)*np.sin(W) + np.cos(w)*np.cos(W)*np.cos(i))
    return B*X + G*Y, A*X + F*Y                                       # (dE, dN) secondary - primary

def angsep(ra, de, ra0, de0):
    r1, d1, r2, d2 = map(np.radians, (ra, de, ra0, de0))
    return np.degrees(np.arccos(np.clip(np.sin(d1)*np.sin(d2)+np.cos(d1)*np.cos(d2)*np.cos(r1-r2), -1, 1)))

rows = []
for fn in sorted(glob.glob("plans/xp_data/epoch_*.csv")):
    e = pd.read_csv(fn).dropna(subset=["bp_obs_time", "rp_obs_time"])
    sid = int(e.source_id.iloc[0]); r = v[(v.source_id == sid) | (v.source_id_secondary == sid)].iloc[0]
    pos = q(f"select source_id, ra, dec from gaiadr4.gaia_source where source_id in ({r.source_id},{r.source_id_secondary})").set_index("source_id")
    pa, pb = pos.loc[r.source_id], pos.loc[r.source_id_secondary]
    cE = (pb.ra-pa.ra)*np.cos(np.radians(pa.dec))*3.6e6; cN = (pb.dec-pa.dec)*3.6e6
    oE, oN = rel_pos(r, np.array([(2017.5-2010)*365.25]))
    sign = 1 if (oE[0]*cE + oN[0]*cN) > 0 else -1                    # orbit convention check
    t = np.unique(np.round(e.bp_obs_time.values, 4))
    sl = pd.concat([q("select jd_time, ra_fov1, dec_fov1, scan_angle_fov1, ra_fov2, dec_fov2, scan_angle_fov2 from gaiadr4.commanded_scan_law where "
                      + " or ".join(f"(jd_time between {x-0.0007:.5f} and {x+0.0007:.5f})" for x in t[k:k+60])) for k in range(0, len(t), 60)])
    out = []
    for _, x in e.iterrows():
        s = sl[np.abs(sl.jd_time - x.bp_obs_time) < 0.0008]
        if not len(s): continue
        d1 = angsep(s.ra_fov1, s.dec_fov1, pa.ra, pa.dec).values; d2 = angsep(s.ra_fov2, s.dec_fov2, pa.ra, pa.dec).values
        k1, k2 = np.argmin(d1), np.argmin(d2)
        psi = s.scan_angle_fov1.values[k1] if d1[k1] < d2[k2] else s.scan_angle_fov2.values[k2]
        dE, dN = rel_pos(r, np.array([x.bp_obs_time])); dE, dN = sign*dE[0], sign*dN[0]
        dAL = dE*np.sin(np.radians(psi)) + dN*np.cos(np.radians(psi))
        rec = dict(dAL=dAL)
        for b in ("bp", "rp"):
            f = P(x[f"{b}_flux"]); u = P(x[f"{b}_pseudo_wavelength"]); m = np.isfinite(f)
            rec[b] = np.sum(f[m]*u[m])/np.sum(f[m])
        out.append(rec)
    o = pd.DataFrame(out); res = dict(Name=r.Name, sep_2017=round(np.hypot(cE, cN)), orbit_sign=sign, N=len(o),
                                      dG_astrom=round(r.dG, 3), dK_mann=r.DeltaK, baseline_resid=round(r.resid, 3))
    for b in ("bp", "rp"):
        X = np.c_[np.ones(len(o)), o.dAL/58.9]; c, *_ = np.linalg.lstsq(X, o[b], rcond=None)
        rr = o[b] - X@c; cov = np.linalg.inv(X.T@X)*rr.var(ddof=2)
        fB, efB = c[1], np.sqrt(cov[1, 1]); res[f"fB_{b}"] = round(fB, 3); res[f"e_fB_{b}"] = round(efB, 3)
        res[f"dmag_{b}"] = round(-2.5*np.log10(fB/(1-fB)), 3) if 0 < fB < 1 else np.nan
        res[f"corr_{b}"] = round(np.corrcoef(o[b], o.dAL)[0, 1], 2)
    rows.append(res)
R = pd.DataFrame(rows); print(R.to_string(index=False)); R.to_csv("plans/epoch_xp_pair_fluxratio.csv", index=False)
