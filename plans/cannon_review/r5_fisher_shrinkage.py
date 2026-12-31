"""Review check 5: re-run the plan fisher_two_label.py with the intrinsic-scatter covariance shrunk towards its diagonal (weight ALPHA), to see how much of the XP information rests on poorly estimated small eigenvalues of a 106x106 covariance estimated from ~400 stars. Usage: .venv/bin/python plans/cannon_review/r5_fisher_shrinkage.py "plans/xp_data/goldp_*.csv" ALPHA"""
"""Two-label (M_K, z) Cannon-like model of DR4 mean-XP coefficients at 10 pc, where z is a
metallicity proxy (offset in M_G from the BP-RP main-sequence locus), SHARED by both binary
components. Fisher forecasts for (M_K,A, M_K,B, z) from: XP blend; + system Ks; + per-component
astrometric G (via a fitted M_G(M_K, z) relation with its intrinsic scatter).
Usage: python plans/fisher_two_label.py 'plans/xp_data/goldp_*.csv'"""
import sys, numpy as np, pandas as pd
from itertools import product
def block_diag(a, b):
    n, m = len(a), len(b); C = np.zeros((n+m, n+m)); C[:n,:n] = a; C[n:,n:] = b; return C
sys.path.insert(0, "plans"); from xp_io import load_mean
ALPHA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
pat = sys.argv[1] if len(sys.argv) > 1 else "plans/xp_data/goldp_*.csv"
gold = pd.read_csv("plans/xp_data/gold_subset.csv").set_index("source_id")
xp = load_mean(pat)
ids = [i for i in xp if i in gold.index and len(xp[i]["bp"]) == 51 and len(xp[i]["rp"]) == 55]
g = gold.loc[ids]; MK = (g.ks_m + 5*np.log10(g.parallax/100)).values; MG = g.MG.values; BPRP = g.bp_rp.values
sc = (g.parallax.values/100)**-2
Cabs = np.array([np.r_[xp[i]["bp"], xp[i]["rp"]] for i in ids])*sc[:, None]
cf = np.polyfit(BPRP, MG, 5); z = MG - np.polyval(cf, BPRP)           # metallicity/CMD-offset proxy
ok = (np.abs(z) < 1.2) & (MK > 4.5) & (MK < 9.5)
MK, MG, z, Cabs, sc = MK[ok], MG[ok], z[ok], Cabs[ok], sc[ok]; ids = [i for i, k in zip(ids, ok) if k]
print("N =", ok.sum(), " M_K range", MK.min().round(2), MK.max().round(2), " sd(z) =", z.std().round(3))
def design(mk, zz):
    t = (np.atleast_1d(mk)-7)/2; zz = np.atleast_1d(zz)
    return np.array([t**i*zz**j for i, j in product(range(5), range(3)) if i+2*j <= 4]).T
Y = Cabs*10**(0.4*MK)[:, None]
W, *_ = np.linalg.lstsq(design(MK, z), Y, rcond=None)
R = Y - design(MK, z)@W
nr = np.linalg.norm(R/Y.std(0), axis=1); keep = nr < np.percentile(nr, 95)
S0 = np.cov(R[keep].T); S = (1-ALPHA)*S0 + ALPHA*np.diag(np.diag(S0))                                                   # intrinsic scatter (K-normalised)
model = lambda mk, zz: (design(mk, zz)@W)[0]*10**(-0.4*mk)
def jac(mk, zz, h=1e-3):
    return ((model(mk+h, zz)-model(mk-h, zz))/(2*h), (model(mk, zz+h)-model(mk, zz-h))/(2*h))
# M_G(M_K, z) relation and its scatter (what per-component astrometric G constrains)
Dg = design(MK, z); wg, *_ = np.linalg.lstsq(Dg, MG, rcond=None); rg = MG - Dg@wg
sg = 1.4826*np.median(np.abs(rg - np.median(rg)))
hG = lambda mk, zz: (design(mk, zz)@wg)[0]
print(f"M_G(M_K,z) intrinsic robust scatter = {sg:.3f} mag (vs M_G(M_K) only: "
      f"{1.4826*np.median(np.abs(MG-np.polyval(np.polyfit(MK,MG,4),MK) )):.3f})")
def covobs(mk):
    j = np.argmin(np.abs(MK-mk)); i = ids[j]
    return block_diag(xp[i]["bp_cov"], xp[i]["rp_cov"])*sc[j]**2
rows = []
for dK in (0.0, 0.25, 0.5, 1.0, 2.0):
    mA, mB, z0 = 6.5, 6.5+dK, 0.0
    jA, zA = jac(mA, z0); jB, zB = jac(mB, z0)
    J = np.c_[jA, jB, zA+zB]
    mtot = -2.5*np.log10(10**(-0.4*mA)+10**(-0.4*mB))
    Sig = covobs(mtot) + S*10**(-0.8*mA) + S*10**(-0.8*mB)
    Fxp = J.T@np.linalg.solve(Sig, J)
    fA, fB = 10**(-0.4*mA), 10**(-0.4*mB); jK = np.array([fA, fB, 0])/(fA+fB)
    h = 1e-3
    gA = np.array([(hG(mA+h, z0)-hG(mA-h, z0))/(2*h), 0, (hG(mA, z0+h)-hG(mA, z0-h))/(2*h)])
    gB = np.array([0, (hG(mB+h, z0)-hG(mB-h, z0))/(2*h), (hG(mB, z0+h)-hG(mB, z0-h))/(2*h)])
    sG2 = sg**2 + 0.01**2
    FK = np.outer(jK, jK)/0.02**2; FG = (np.outer(gA, gA)+np.outer(gB, gB))/sG2
    Fz = np.diag([0, 0, 1/z.std()**2])                                  # population prior on z
    for name, F in [("XP blend", Fxp+Fz), ("XP + Ks", Fxp+FK+Fz), ("G_A,G_B + Ks (no XP)", FG+FK+Fz),
                    ("XP + Ks + G_A,G_B", Fxp+FK+FG+Fz)]:
        Ci = np.linalg.pinv(F + 1e-10*np.eye(3)); sA, sB = np.sqrt(np.diag(Ci))[:2]
        sdK = np.sqrt(max(Ci[0, 0]+Ci[1, 1]-2*Ci[0, 1], 0)); rows.append(
            dict(dK=dK, case=name, sig_MKA=sA, sig_MKB=sB, sig_dK=sdK, sig_z=np.sqrt(Ci[2, 2])))
out = pd.DataFrame(rows); print(out.round(3).to_string(index=False)); out.to_csv(f"plans/cannon_review/fisher_shrink_{ALPHA}.csv", index=False)
