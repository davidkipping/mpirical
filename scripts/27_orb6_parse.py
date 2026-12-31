"""Parse the local ORB6 catalogue (Sixth Catalog of Orbits of Visual Binary Stars) into a CSV with J2000 position,
WDS id, discoverer, magnitudes, period (yr), semi-major axis (arcsec), e, grade and reference.
Output: data/raw/faint_search/orb6_xmatch/orb6_parsed.csv (later uploaded to the Gaia archive for a cross-match)."""
import re, numpy as np, pandas as pd
R = "./"
L = open(R + "data/raw/lit_astrometry/downloads/orb6/orb6orbits.txt", errors="ignore").read().splitlines()
H = L[5]
def col(tag):  # start/end of the field whose header token starts with `tag`
    i = H.index(tag); j = i
    while j < len(H) and H[j] != " ": j += 1
    return i, j
fP, fa, fe, fG, fV1, fV2 = col("PPPP"), col("AAA."), col("E.EEE"), col("G N")[0], col("V1.11"), col("V2.22")
rows = []
for l in L[7:]:
    m = re.match(r"(\d\d)(\d\d)(\d\d\.\d+)([+-])(\d\d)(\d\d)(\d\d\.?\d*)", l[:18])
    if not m: continue
    h, mi, s, sg, d, dm, ds = m.groups()
    ra = 15*(int(h)+int(mi)/60+float(s)/3600); dec = (1 if sg == "+" else -1)*(int(d)+int(dm)/60+float(ds)/3600)
    def num(a, b):
        try: return float(l[a:b])
        except ValueError: return np.nan
    P = num(fP[0], fP[1]-1); uP = l[fP[1]-1]
    P_yr = {"y": P, "d": P/365.25, "c": P*100, "m": P/525960, "h": P/8766}.get(uP, np.nan)
    a = num(fa[0], fa[1]-1); ua = l[fa[1]-1]
    a_as = {"a": a, "m": a/1000, "u": a/1e6}.get(ua, np.nan)
    eP = num(fP[1], fa[0]); ea = num(fa[1], H.index("III.III"))
    eP_yr = eP*P_yr/P if P else np.nan; ea_as = ea*a_as/a if a else np.nan
    g = l[fG:fG+1].strip()
    rows.append(dict(ra=ra, dec=dec, wds=l[19:29].strip(), disc=l[30:44].strip(), V1=num(*fV1), V2=num(*fV2),
                     P_yr=P_yr, e_P_yr=eP_yr, a_arcsec=a_as, e_a_arcsec=ea_as, e=num(*fe), grade=int(g) if g.isdigit() else -1,
                     ref=l[fG+4:fG+13].strip(), line=l[:260]))
o = pd.DataFrame(rows)
o.to_csv(R + "data/raw/faint_search/orb6_xmatch/orb6_parsed.csv", index=False)
print(len(o), "orbits; grade counts:", o.grade.value_counts().sort_index().to_dict())
print(o[o.wds.isin(["17352+2635", "13143+1320", "10522+4423"])].drop(columns="line").to_string())
