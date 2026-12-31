"""Feasibility test: can Gaia DR4 XP (BP/RP) spectra + 2MASS + WISE give bolometric flux (Fbol) and effective
temperature (Teff), and hence radius, for M dwarfs?  Test set: Mann+15 stars matched to DR4 (scripts/33).

Fbol: integrate the calibrated XP spectrum (336-1020 nm, GaiaXPy, DR4 release), then a piecewise power law through
  the flux densities of 2MASS J, H, Ks and AllWISE W1-W4 at their isophotal wavelengths, and a Rayleigh-Jeans tail
  beyond W4. One overall scale factor (fitted, then left-one-out) absorbs the bias of interpolating across the water
  bands. Compared with Mann+15 Fbol.
Teff: (a) Gaia DR4 pipeline values (ap_xp teff_gspphot, teff_espucd; gaia_source teff) vs Mann+15;
  (b) an empirical calibration on the Mann+15 Teffs: ridge regression on the first principal components of the
  normalised log XP spectrum plus J-H, H-Ks, Ks-W1, Ks-W2, with leave-one-out (LOO) cross-validation.
Radius: R = d*sqrt(Fbol/(sigma Teff^4)) with the DR4 parallax and the LOO Fbol and Teff; compared with Mann+15 R
  rescaled to the DR4 parallax.
Writes data/curated/xp_feasibility_test.csv and prints summary statistics."""
import sys, os, io, numpy as np, pandas as pd, requests
R0 = "./"
sys.path.insert(0, R0 + "scripts"); import gaia_fetch as gf
C = R0 + "data/raw/radius_search/xp_test/"; os.makedirs(C, exist_ok=True)
B = pd.read_csv(R0 + "data/curated/radius_typeB_mann15_dr4.csv", dtype={"source_id": "Int64", "dr3_id": "Int64"})
B = B[B.source_id.notna() & B.parallax.notna()].copy()
B["source_id"] = B.source_id.astype("int64")
ids = B.source_id.tolist()
wl = np.arange(336, 1021, 2.0)

# --- XP spectra
xf = C + "xp_calibrated.npz"
if not os.path.exists(xf):
    from gaiaxpy import calibrate
    import time
    cwd = os.getcwd(); os.chdir(C); parts = []
    uid = list(dict.fromkeys(ids))
    # The DR4 DataLink service delivered ~25 spectra per 10 min on 2026-12-30, so by default only the first XP_N stars
    # are used (XP_N=50: a test sample, as scoped). Set XP_N=999 for all.
    uid = uid[:int(os.environ.get("XP_N", 50))]
    for k in range(0, len(uid), 25):          # the archive drops large DataLink requests; small chunks with retries
        pf = C + f"xp_part_{k}.npz"
        if not os.path.exists(pf):
            for t in range(6):
                try:
                    df, _ = calibrate(uid[k:k + 25], release="dr4", save_file=False, sampling=wl); break
                except Exception as e:
                    print("XP retry", k, t, str(e)[:80], flush=True); time.sleep(30*(t + 1))
            else: raise RuntimeError("XP download failed")
            np.savez(pf, source_id=df.source_id.values.astype("int64"), flux=np.vstack(df.flux.values), flux_error=np.vstack(df.flux_error.values))
        parts.append(np.load(pf))
    os.chdir(cwd)
    np.savez(xf, source_id=np.concatenate([p_["source_id"] for p_ in parts]), flux=np.vstack([p_["flux"] for p_ in parts]),
             flux_error=np.vstack([p_["flux_error"] for p_ in parts]))
X = np.load(xf)
xp = pd.DataFrame({"source_id": X["source_id"]}); FL = X["flux"]*100.0; EF = X["flux_error"]*100.0   # W m-2 nm-1 -> erg s-1 cm-2 A-1
print("XP spectra:", len(xp), "of", len(ids))

# --- AllWISE (IRSA TAP, upload of positions at epoch 2010.5)
wf = C + "allwise.csv"
if not os.path.exists(wf):
    G = pd.read_csv(R0 + "data/raw/radius_search/mann15_xmatch/gaia.csv")
    G = G[G.source_id.isin(set(xp.source_id))]
    dt = 2010.5 - 2017.5   # DR4 reference epoch J2017.5 (as in scripts/12)
    ra = G.ra + G.pmra/3.6e6/np.cos(np.radians(G.dec))*dt; de = G.dec + G.pmdec/3.6e6*dt
    # IRSA rejects positional joins against uploaded tables, so one small cone query per star (3" radius)
    out = []
    for sid_, a_, d_ in zip(G.source_id, ra, de):
        qy = ("SELECT designation, w1mpro, w1sigmpro, w2mpro, w2sigmpro, w3mpro, w3sigmpro, w4mpro, w4sigmpro, ph_qual, cc_flags, "
              "ext_flg, nb, ra, dec FROM allwise_p3as_psd "
              f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {a_:.7f}, {d_:.7f}, 0.000833)) = 1")
        import time
        w_ = None
        for t in range(4):
            r = requests.get("https://irsa.ipac.caltech.edu/TAP/sync", params={"LANG": "ADQL", "FORMAT": "csv", "QUERY": qy}, timeout=300)
            if r.text.startswith("designation"): w_ = pd.read_csv(io.StringIO(r.text)); break
            print("IRSA retry", sid_, r.text[:150].replace("\n", " "), flush=True); time.sleep(10*(t + 1))
        if w_ is None: continue
        if len(w_): w_["sep"] = np.hypot((w_.ra - a_)*np.cos(np.radians(d_)), w_.dec - d_)*3600
        if len(w_): out.append(w_.sort_values("sep").iloc[[0]].assign(sid=sid_))
    pd.concat(out).to_csv(wf, index=False)
W = pd.read_csv(wf).rename(columns={"sid": "source_id", "ph_qual": "wise_ph_qual", "ra": "wise_ra", "dec": "wise_dec"})
D = B.merge(xp.reset_index().rename(columns={"index": "ix"}), on="source_id").merge(W, on="source_id", how="left")
T = pd.read_csv(R0 + "data/raw/radius_search/mann15_xmatch/tmass.csv")
D = D.merge(T[["tmass_id", "j_m", "h_m"]].drop_duplicates("tmass_id"), on="tmass_id", how="left")

# --- Fbol
lam = {"J": 12350., "H": 16620., "K": 21590., "W1": 33526., "W2": 46028., "W3": 115608., "W4": 220883.}
zp = {"J": 3.129e-10, "H": 1.133e-10, "K": 4.283e-11,   # Cohen+03 (2MASS) and Jarrett+11 (WISE), erg s-1 cm-2 A-1
       "W1": 8.1787e-12, "W2": 2.4150e-12, "W3": 6.5151e-14, "W4": 5.0901e-15}
mag = {"J": "j_m", "H": "h_m", "K": "ks_m", "W1": "w1mpro", "W2": "w2mpro", "W3": "w3mpro", "W4": "w4mpro"}
def fbol_row(r):
    f = FL[r.ix]; w = wl*10
    if not np.all(np.isfinite(f)): return np.nan, np.nan
    fx = np.trapezoid(f, w)
    pts = [(w[-1], np.median(f[-5:]))]
    for b in ["J", "H", "K", "W1", "W2", "W3", "W4"]:
        m = r[mag[b]]
        if pd.notna(m): pts.append((lam[b], zp[b]*10**(-0.4*m)))
    pts = np.array(pts)
    ir = 0.0
    for (l1, f1), (l2, f2) in zip(pts[:-1], pts[1:]):
        a = np.log(f2/f1)/np.log(l2/l1)                       # power-law index
        ir += f1*l1/(a + 1)*((l2/l1)**(a + 1) - 1) if abs(a + 1) > 1e-6 else f1*l1*np.log(l2/l1)
    ir += pts[-1, 1]*pts[-1, 0]/3                              # Rayleigh-Jeans tail
    return (fx + ir)/1e-8, fx/(fx + ir)
res = D.apply(fbol_row, axis=1, result_type="expand"); D["Fbol_raw"] = res[0]; D["xp_frac"] = res[1]
ok = D.Fbol_raw.notna() & D.w3mpro.notna()
lr = np.log(D.Fbol/D.Fbol_raw)
# LOO scale factor (one parameter) and a second variant with a linear trend in J-Ks
s_all = lr[ok].mean()
D["Fbol_xp"] = D.Fbol_raw*np.exp((lr[ok].sum() - lr.where(ok, 0))/(ok.sum() - ok.astype(int)))
D["dlnF"] = np.log(D.Fbol_xp/D.Fbol)

# --- Teff (a): DR4 pipelines
apf = C + "ap_xp.csv"
if not os.path.exists(apf):
    gf._run("SELECT source_id, teff_gspphot, teff_espucd, radius_gspphot, radius_flame, lum_flame FROM gaiadr4.ap_xp WHERE source_id IN ({ids})", ids).to_csv(apf, index=False)
AP = pd.read_csv(apf)
G = pd.read_csv(R0 + "data/raw/radius_search/mann15_xmatch/gaia.csv")[["source_id", "teff", "mh", "logg"]].rename(columns={"teff": "teff_gaia_source"})
D = D.merge(AP, on="source_id", how="left").merge(G, on="source_id", how="left")

# literature XP parameters: Zhang, Green & Rix (2023, MNRAS 524, 1855; DR3 XP + 2MASS + WISE, data-driven), from the
# GAVO TAP re-publication (xpparams.main), fetched for the Mann+15 DR3 ids into xp_test/zhang2023_xpparams_gavo.csv
zf = C + "zhang2023_xpparams_gavo.csv"
if os.path.exists(zf):
    Zg = pd.read_csv(zf, dtype={"source_id": "Int64"}).rename(columns={"source_id": "dr3_id", "teff": "teff_zgr23", "err_teff": "e_teff_zgr23", "quality_flags": "qf_zgr23"})
    D = D.merge(Zg[["dr3_id", "teff_zgr23", "e_teff_zgr23", "qf_zgr23"]], on="dr3_id", how="left")

# --- Teff (b): empirical LOO calibration on Mann+15
good = ok & np.isfinite(FL[D.ix.values]).all(1) & (FL[D.ix.values] > 0)[:, 40:].all(1)
sel = D[good].copy()
S = np.log(np.clip(FL[sel.ix.values], 1e-30, None)); S = S[:, 40:]                 # 416-1020 nm (BP blue end is noisy for M dwarfs)
S = S - S.mean(1, keepdims=True)
col = np.c_[sel.j_m - sel.h_m, sel.h_m - sel.ks_m, sel.ks_m - sel.w1mpro, sel.ks_m - sel.w2mpro]
def loo_ridge(Xf, y, lam_):
    n = len(y); pred = np.empty(n)
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        mu, sd = Xf[m].mean(0), Xf[m].std(0) + 1e-12
        Z = (Xf[m] - mu)/sd; Zi = (Xf[i] - mu)/sd
        A = Z.T @ Z + lam_*np.eye(Z.shape[1]); b = Z.T @ (y[m] - y[m].mean())
        pred[i] = y[m].mean() + Zi @ np.linalg.solve(A, b)
    return pred
y = sel.Teff.values.astype(float)
best = None
for npc in (3, 5, 8, 12):
    U, s_, Vt = np.linalg.svd(S - S.mean(0), full_matrices=False)
    # PCA basis from all stars (no labels used, so no leakage of Teff)
    P = (S - S.mean(0)) @ Vt[:npc].T
    for use_col in (False, True):
        Xf = np.c_[P, col] if use_col else P
        for lam_ in (0.1, 1, 10):
            pr = loo_ridge(Xf, y, lam_); rms = np.sqrt(np.mean((pr - y)**2)); mad = 1.4826*np.median(np.abs(pr - y))
            if best is None or rms < best[0]: best = (rms, mad, npc, use_col, lam_, pr)
            print(f"  npc={npc:2d} colours={use_col!s:5} lambda={lam_:5}: LOO rms {rms:5.1f} K, robust {mad:5.1f} K")
print("best Teff model:", best[2:5], f"LOO rms {best[0]:.1f} K robust {best[1]:.1f} K")
sel["Teff_xp_loo"] = best[5]
D = D.merge(sel[["source_id", "Teff_xp_loo"]], on="source_id", how="left")

# --- radius
SIG, RSUN, PC = 5.670374e-5, 6.957e10, 3.0857e18
D["R_xp"] = np.sqrt(D.Fbol_xp*1e-8/(SIG*D.Teff_xp_loo**4))*(1000/D.parallax)*PC/RSUN
D["dlnR"] = np.log(D.R_xp/D.R_DR4)
D["dlnR_FbolOnly"] = np.log(np.sqrt(D.Fbol_xp*1e-8/(SIG*D.Teff**4))*(1000/D.parallax)*PC/RSUN/D.R_DR4)
def stats(x):
    x = x.dropna(); return f"N={len(x)} mean={x.mean():+.4f} rms={np.sqrt((x**2).mean()):.4f} robust_sd={1.4826*np.median(np.abs(x - x.median())):.4f}"
print("Fbol scale factor exp(mean ln(M15/raw)) =", round(float(np.exp(s_all)), 4))
print("ln Fbol_XP/Fbol_M15 (LOO):", stats(D.dlnF[ok]))
print("XP fraction of Fbol: median", round(D.xp_frac.median(), 3), "range", round(D.xp_frac.min(), 3), round(D.xp_frac.max(), 3))
for c in ["teff_gspphot", "teff_espucd", "teff_gaia_source", "teff_zgr23", "Teff_xp_loo"]:
    if c in D and D[c].notna().any(): print(f"Teff {c} - Mann+15:", stats(D[c] - D.Teff))
print("ln R_XP/R_M15(DR4 plx), XP Fbol + XP Teff:", stats(D.dlnR))
print("ln R with XP Fbol and Mann Teff:", stats(D.dlnR_FbolOnly))
D["clean"] = D.gaia_clean
print("clean single stars only: dlnR", stats(D.dlnR[D.clean]), "| dTeff", stats((D.Teff_xp_loo - D.Teff)[D.clean]), "| dlnF", stats(D.dlnF[D.clean & ok]))
keep = ["name", "cns3", "source_id", "Teff", "e_Teff", "Fbol", "e_Fbol", "R_DR4", "e_R_DR4", "MKs", "feh", "gaia_clean",
        "phot_g_mean_mag", "j_m", "h_m", "ks_m", "w1mpro", "w2mpro", "w3mpro", "w4mpro", "ph_qual", "wise_ph_qual", "Fbol_raw", "xp_frac",
        "Fbol_xp", "dlnF", "teff_gspphot", "teff_espucd", "teff_gaia_source", "teff_zgr23", "e_teff_zgr23", "qf_zgr23", "Teff_xp_loo", "R_xp", "dlnR"]
D[keep].to_csv(R0 + "data/curated/xp_feasibility_test.csv", index=False)
