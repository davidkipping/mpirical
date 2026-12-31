"""Part B: vet the Dupuy & Liu (2017, ApJS 231, 15) systems that Mann+19 did not use.
For each: total mass (DL17), the distance-free part a^3/P^2 (DL17 "total mass at fixed distance"), resolved K-band
contrast (weighted mean of DL17 tables 2-3 in K/Ks/K'), 2MASS system Ks (IRSA) and the Gaia DR4 parallax (GAVO gaia.dr4lite mirror) (nearest source
within 3" after moving back to J2000). Mass is rescaled to the DR4 parallax: M = M_fixed (d_DR4 / d_fixed)^3.
Output: data/raw/faint_search/dl17_extra_systems.csv"""
import sys, re, numpy as np, pandas as pd
import io, requests
def tapq(url, adql):   # ESA archive overloaded on 30 Dec 2026: Gaia DR4 from the GAVO mirror (gaia.dr4lite), 2MASS from IRSA
    r = requests.post(url, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}, timeout=300)
    r.raise_for_status(); return pd.read_csv(io.StringIO(r.text))
GAVO = "https://dc.zah.uni-heidelberg.de/tap/sync"; IRSA = "https://irsa.ipac.caltech.edu/TAP/sync"
R = "./"; MJ = 0.000954588
def rd(f):
    L = [l for l in open(R + "data/raw/dupuy_liu2017/" + f) if not l.startswith("#") and l.strip()]
    h = L[0].rstrip("\n").split("\t"); return pd.DataFrame([l.rstrip("\n").split("\t") for l in L[3:]], columns=h).apply(lambda c: c.str.strip())
t1, t5 = rd("table1.tsv"), rd("table5.tsv")
t1["ID"] = t1.ID.str.replace(" ", "")
for c in ("Median", "e_Median", "E_Median"): t5[c] = pd.to_numeric(t5[c], errors="coerce")
dk = pd.concat([rd("table2.tsv"), rd("table3.tsv")])
for c in ("Delmag", "e_Delmag"): dk[c] = pd.to_numeric(dk[c], errors="coerce")
dk = dk[dk.Filt.isin(["K", "Ks", "Kp"]) & dk.Delmag.notna() & (dk.e_Delmag > 0)]
used = {"LHS1901AB", "2MASSJ0746+2000AB", "2MASSJ1017+1308AB", "2MASSJ1047+4026AB", "LSPMJ1735+2634AB", "2MASSJ2140+1625AB", "2MASSJ2206-2047AB"}
rows = []
for sid, s in t5.groupby("ID"):
    g = lambda pat: s[s.Prop.str.contains(pat, regex=False)]
    M = g("Total mass M_Total_"); F = g("Total mass at fixed distance"); Pp = g("Orbital period P"); Pi = g("Absolute parallax")
    d = dk[dk.ID == sid]
    w = 1/d.e_Delmag**2
    row = dict(ID=sid, in_mann19=sid in used,
               Mtot_dl17=M.Median.iloc[0]*MJ if len(M) else np.nan,
               e_Mtot_dl17=(M.e_Median.iloc[0] + M.E_Median.iloc[0])/2*MJ if len(M) else np.nan,
               P_yr=Pp.Median.iloc[0] if len(Pp) else np.nan, plx_dl17=Pi.Median.iloc[0] if len(Pi) else np.nan,
               dK=np.sum(w*d.Delmag)/np.sum(w) if len(d) else np.nan,
               e_dK_stat=1/np.sqrt(np.sum(w)) if len(d) else np.nan, sd_dK=d.Delmag.std() if len(d) > 1 else np.nan, n_dK=len(d))
    if len(F):
        dfix = float(re.search(r"d/([\d.]+)", F.Prop.iloc[0]).group(1))
        row.update(Mfix=F.Median.iloc[0]*MJ, e_Mfix=(F.e_Median.iloc[0] + F.E_Median.iloc[0])/2*MJ, d_fix=dfix)
    rows.append(row)
o = pd.DataFrame(rows).merge(t1[["ID", "SpT", "Name", "_RA", "_DE"]], on="ID", how="left")
o = o[~o.in_mann19]
out = []
for _, s in o.iterrows():
    ra, de = float(s._RA), float(s._DE)
    gs = tapq(GAVO, f"""SELECT source_id, ra, dec, pmra, pmdec, parallax, parallax_error, phot_g_mean_mag, ruwe FROM gaia.dr4lite
               WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({ra},{de},{20/3600.}))""")
    tm = tapq(IRSA, f"""SELECT designation, ra, dec, k_m AS ks_m, k_msigcom AS ks_msigcom, ph_qual FROM fp_psc
               WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{de},{4/3600.}))""")
    r = s.to_dict()
    if len(gs):
        ra0 = gs.ra + gs.pmra.fillna(0)/3.6e6/np.cos(np.radians(gs.dec))*(-17.5); de0 = gs.dec + gs.pmdec.fillna(0)/3.6e6*(-17.5)
        gs["sep"] = 3600*np.hypot((ra0-ra)*np.cos(np.radians(de)), de0-de); gs = gs[gs.sep < 3].sort_values("phot_g_mean_mag")
        if len(gs):
            b = gs.iloc[0]; r.update(gaia_source_id=int(b.source_id), plx_dr4=b.parallax, e_plx_dr4=b.parallax_error, G=b.phot_g_mean_mag,
                                     ruwe=b.ruwe, n_gaia_3as=len(gs))
    if len(tm):
        tm["sep"] = 3600*np.hypot((tm.ra-ra)*np.cos(np.radians(de)), tm.dec-de); b = tm.sort_values("sep").iloc[0]
        r.update(tmass=b.designation, Ks_sys=b.ks_m, e_Ks_sys=b.ks_msigcom, ph_qual=b.ph_qual)
    out.append(r)
o = pd.DataFrame(out)
plx = o.plx_dr4.where(o.plx_dr4.notna(), o.plx_dl17)
o["plx_used"] = plx; o["plx_source"] = np.where(o.plx_dr4.notna(), "DR4", "DL17")
o["Mtot_rescaled"] = o.Mfix*(1000/plx/o.d_fix)**3
o["e_Mtot_rescaled"] = o.Mtot_rescaled*np.hypot(o.e_Mfix/o.Mfix, 3*o.e_plx_dr4.fillna(0)/plx)
fb = 1/(1 + 10**(-0.4*o.dK))
o["MK_A"] = o.Ks_sys - 2.5*np.log10(fb) + 5*np.log10(plx/100); o["MK_B"] = o.MK_A + o.dK
o.to_csv(R + "data/raw/faint_search/dl17_extra_systems.csv", index=False)
pd.set_option("display.width", 250)
print(o[["ID","SpT","P_yr","Mtot_dl17","e_Mtot_dl17","Mfix","e_Mfix","plx_dl17","plx_dr4","e_plx_dr4","ruwe","Mtot_rescaled","e_Mtot_rescaled","Ks_sys","dK","sd_dK","MK_A","MK_B"]].round(4).to_string())
