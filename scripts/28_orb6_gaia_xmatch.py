"""Cross-match ORB6 visual orbits that could involve a late-M star with Gaia DR4, and flag any with a star at M_K > 10.
Pre-selection (local): orbits NOT already covered by the hand review of late-type orbits (scripts/32), with no WDS
spectral type and primary V > 11 or missing, or a type not starting O-K / M0-M4.x and V > 11 (Galactic-centre
orbits excluded). (A full upload cross-match of all 4050
orbits timed out on the GAVO mirror and the ESA archive was returning HTTP 503 on 30 Dec 2026.)
Each kept orbit: 15" cone on gaia.dr4lite (GAVO mirror of Gaia DR4: same source_id, astrometry, G), parallax > 10 mas,
Gaia position moved to J2000 must lie within 4". Total mass = a^3/(plx^3 P^2) with the brightest match's parallax.
Outputs: data/raw/faint_search/orb6_xmatch/orb6_gaia_dr4.csv"""
import io, re, time, requests, numpy as np, pandas as pd
R = "./"; D = R + "data/raw/faint_search/orb6_xmatch/"
URL = "https://dc.zah.uni-heidelberg.de/tap/sync"
sp = {}
for L in open(R + "data/raw/lit_astrometry/downloads/wds_summ/wdsweb_summ2.txt", errors="ignore"):
    m = re.match(r"^(\d{5}[+-]\d{4})", L)
    if m: sp.setdefault(m.group(1), []).append(L[70:80].strip())
o = pd.read_csv(D + "orb6_parsed.csv"); o["oid"] = np.arange(len(o))
o["spt"] = [" ".join(sp.get(w, [])).strip() for w in o.wds]
late = o.spt.str.contains(r"M\s*[6-9]|M\s*5\.5|^L|\+L|^T|\+T", regex=True)
early = o.spt.str.contains(r"^[OBAFGK]|^M[0-4]", regex=True)
faintV = (o.V1 > 11) | o.V1.isna()
sel = o[(~late) & (((o.spt == "") & faintV) | (~early & faintV)) & (o.wds != "17457-2900")]   # the 108 late-type orbits are reviewed by hand (scripts/32); 17457-2900 = stars around Sgr A*
print(len(sel), "ORB6 orbits pre-selected of", len(o), flush=True)
rows = []
for _, s in sel.iterrows():
    q = f"""SELECT source_id, ra, dec, pmra, pmdec, parallax, parallax_error, phot_g_mean_mag, ruwe FROM gaia.dr4lite
            WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({s.ra},{s.dec},{15/3600})) AND parallax > 10"""
    for k in range(4):
        try:
            r = requests.post(URL, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=120)
            if r.status_code == 200: break
        except requests.RequestException: pass
        time.sleep(10)
    g = pd.read_csv(io.StringIO(r.text), dtype={"source_id": str})
    if not len(g): continue
    ra0 = g.ra + g.pmra.fillna(0)/3.6e6/np.cos(np.radians(g.dec))*(-17.5); de0 = g.dec + g.pmdec.fillna(0)/3.6e6*(-17.5)
    g["sep_j2000"] = 3600*np.hypot((ra0-s.ra)*np.cos(np.radians(s.dec)), de0-s.dec)
    g = g[g.sep_j2000 < 4].sort_values("phot_g_mean_mag")
    for i, (_, x) in enumerate(g.head(2).iterrows()):
        rows.append(dict(oid=s.oid, rank=i, n_gaia=len(g), **x.to_dict()))
m = pd.DataFrame(rows).merge(o.drop(columns=["ra", "dec"]), on="oid")
m["MG"] = m.phot_g_mean_mag + 5*np.log10(m.parallax/100)
m["Mtot"] = m.a_arcsec**3/m.P_yr**2/(m.parallax/1000)**3
m["e_Mtot_frac_orbit"] = np.hypot(3*m.e_a_arcsec/m.a_arcsec, 2*m.e_P_yr/m.P_yr)
m.to_csv(D + "orb6_gaia_dr4.csv", index=False)
print("orbits with a Gaia DR4 match:", m.oid.nunique())
f = m.groupby("oid").filter(lambda d: d.MG.max() > 14.5)     # a star (or the combined light) faint enough for M_K > ~9.6
pd.set_option("display.width", 250)
print(f[["wds", "disc", "spt", "rank", "source_id", "parallax", "ruwe", "phot_g_mean_mag", "MG", "P_yr", "e_P_yr", "a_arcsec", "e_a_arcsec",
         "grade", "ref", "Mtot", "e_Mtot_frac_orbit"]].round(3).to_string())
