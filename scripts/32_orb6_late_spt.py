"""Part B: ORB6 orbits whose WDS spectral type is M5.5 or later (or L/T) -> data/raw/faint_search/orb6_xmatch/orb6_late_spt.csv.
These 108 orbits were checked by hand against the existing calibrators, Dupuy & Liu 2017 and Gaia DR4 (see
plans/faint_calibrators_report.md). For the few not otherwise identified, Gaia DR4 sources within 15" (GAVO mirror
gaia.dr4lite) give the parallax, M_G and the implied total mass a^3/(plx^3 P^2)."""
import io, re, requests, numpy as np, pandas as pd
R = "./"
sp = {}
for L in open(R + "data/raw/lit_astrometry/downloads/wds_summ/wdsweb_summ2.txt", errors="ignore"):
    m = re.match(r"^(\d{5}[+-]\d{4})", L)
    if m: sp.setdefault(m.group(1), []).append(L[70:80].strip())
o = pd.read_csv(R + "data/raw/faint_search/orb6_xmatch/orb6_parsed.csv")
late = lambda w: next((s for s in sp.get(w, []) if re.search(r"M\s*([6-9])|M\s*5\.5|^L|\+L|^T|\+T|dM[6-9]", s)), "")
o["spt_wds"] = [late(w) for w in o.wds]
x = o[o.spt_wds != ""].copy(); x.to_csv(R + "data/raw/faint_search/orb6_xmatch/orb6_late_spt.csv", index=False)
print(len(x), "ORB6 orbits with a late spectral type in the WDS")
for w in ["23597-4405", "22259-7501", "12335+0901", "15192-1245", "00329-0434"]:   # not otherwise identified
    s = x[x.wds == w].iloc[0]
    r = requests.post("https://dc.zah.uni-heidelberg.de/tap/sync", data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY":
        f"SELECT source_id, parallax, parallax_error, phot_g_mean_mag, ruwe FROM gaia.dr4lite WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({s.ra},{s.dec},{15/3600}))"}, timeout=300)
    d = pd.read_csv(io.StringIO(r.text), dtype={"source_id": str}); d = d[d.parallax > 5]
    d["MG"] = d.phot_g_mean_mag + 5*np.log10(d.parallax/100); d["Mtot"] = s.a_arcsec**3/s.P_yr**2/(d.parallax/1000)**3
    print(w, s.disc, s.spt_wds, f"P={s.P_yr}+-{s.e_P_yr} a={s.a_arcsec}+-{s.e_a_arcsec} grade={s.grade}"); print(d.round(3).to_string())
