"""Attach Gaia DR4 source identifiers to the literature multiplicity table (scripts/11).
 - Gaia DR3 ids -> DR4 through gaiadr4.dr3_neighbourhood
 - Gaia DR2 ids -> DR3 through gaiadr3.dr2_neighbourhood -> DR4
 - 2MASS designations -> DR3 through the DR3 2MASS best-neighbour table -> DR4
 - position-only entries (Winters 2019, Ward-Duong 2015, Mann 2015): nearest pool star after moving the DR4
   position back to epoch 2000 with its proper motion (match radius 3 arcsec, and |K_lit - K_2MASS| < 0.3 if given);
   unmatched ones are left unmatched (optional cone searches with DO_CONES=1).
Output: data/curated/lit_multiplicity_long_dr4.csv (adds dr3_id, dr4_id, match_method)."""
import sys, os, numpy as np, pandas as pd
R = "./"
sys.path.insert(0, R + "scripts"); import gaia_fetch as gf; from tap import q
L = pd.read_csv(R + "data/curated/lit_multiplicity_long.csv", dtype={"gaia_dr3": str, "gaia_dr2": str, "tmass": str, "karmn": str})
for c in ("gaia_dr3", "gaia_dr2", "tmass"): L[c] = L[c].fillna("")
CACHE = R + "data/raw/gold_singles/xmatch_cache/"; os.makedirs(CACHE, exist_ok=True)
def toint(s):
    """exact integer conversion of 19-digit identifiers (float64 would lose precision)"""
    return pd.Series([int(v) if str(v) not in ("", "nan", "<NA>") else pd.NA for v in s], index=s.index, dtype="Int64")
def mapx(s, d):
    """dictionary lookup keeping exact 64-bit integers (pandas .map would turn them into float64 when NaN appear)"""
    return pd.Series(pd.array([d.get(int(v), pd.NA) if pd.notna(v) and not isinstance(v, str) else (d.get(v, pd.NA) if isinstance(v, str) else pd.NA) for v in s], dtype="Int64"), index=s.index)
def cached(name, fn):
    f = CACHE + name
    if not os.path.exists(f): fn().to_csv(f, index=False)
    return pd.read_csv(f)
L["dr3_id"] = toint(L.gaia_dr3)
L["match_method"] = np.where(L.dr3_id.notna(), "dr3_id", "")
# DR2 -> DR3
dr2 = cached("dr2_to_dr3.csv", lambda: gf.dr2_to_dr3(toint(L.gaia_dr2).dropna()))
mp = {int(a): int(b) for a, b in zip(dr2.dr2_source_id, dr2.dr3_source_id)}
i = L.dr3_id.isna() & (L.gaia_dr2 != "")
L.loc[i, "dr3_id"] = mapx(toint(L.loc[i, "gaia_dr2"]), mp); L.loc[i & L.dr3_id.notna(), "match_method"] = "dr2_id"
# 2MASS -> DR3
des = L.loc[L.dr3_id.isna() & (L.tmass != ""), "tmass"].unique().tolist()
tm = cached("tmass_to_dr3.csv", lambda: gf.tmass_designation_to_dr3(des))
mp = {str(a): int(b) for a, b in zip(tm.tmass_id, tm.dr3_source_id)}
i = L.dr3_id.isna() & (L.tmass != "")
L.loc[i, "dr3_id"] = mapx(L.loc[i, "tmass"], mp); L.loc[i & L.dr3_id.notna(), "match_method"] = "tmass_id"
# DR3 -> DR4
d34 = cached("dr3_to_dr4.csv", lambda: gf.dr3_to_dr4(L.dr3_id.dropna()))
mp = {int(a): int(b) for a, b in zip(d34.dr3_source_id, d34.source_id)}
L["dr4_id"] = mapx(L.dr3_id, mp)
# positions -> pool
pool = pd.read_csv(R + "data/raw/gaia_pool/dr4_tmass_pool_plx25.csv")
dt = 2000.0 - 2017.5
pr = pool.ra + pool.pmra/3.6e6/np.cos(np.radians(pool.dec))*dt; pd_ = pool.dec + pool.pmdec/3.6e6*dt
i = np.where(L.dr4_id.isna() & L.ra2000.notna())[0]
from numpy import radians, cos
for j in i:
    ra, de = L.ra2000.iat[j], L.dec2000.iat[j]
    s = np.hypot((pr - ra)*cos(radians(de)), pd_ - de)*3600
    k = np.argmin(s.values)
    ok = s.iat[k] < 3.0
    if ok and pd.notna(L.ks_lit.iat[j]) and pd.notna(pool.ks_m.iat[k]): ok = abs(L.ks_lit.iat[j] - pool.ks_m.iat[k]) < 0.3
    if ok:
        L.iat[j, L.columns.get_loc("dr4_id")] = int(pool.source_id.iat[k]); L.iat[j, L.columns.get_loc("match_method")] = "position_pool"
# remaining position-only rows: single cone searches (radius 10" at DR4 epoch, then epoch-2000 check)
rest = np.where(L.dr4_id.isna() & L.ra2000.notna())[0]
# These stars are not in the 40 pc pool, so they failed its basic cuts (2MASS match, parallax precision, full
# astrometric solution) or lie beyond 40 pc; they cannot become gold/silver either way, so the slow one-by-one
# cone searches are skipped by default (set DO_CONES=1 to run them).
if not os.environ.get("DO_CONES"): rest = rest[:0]
print("position-only rows not in pool:", len(rest), flush=True)
def cones():
    out = []
    for j in rest:
        ra, de = L.ra2000.iat[j], L.dec2000.iat[j]
        try:
            c = q(f"""SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, parallax FROM gaiadr4.gaia_source
                      WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({ra},{de},{60/3600.})) AND ruwe IS NOT NULL AND phot_g_mean_mag < 17""")
        except Exception as e:
            print("cone fail", j, e); continue
        if len(c):
            c["row"] = j; out.append(c)
    return pd.concat(out) if out else pd.DataFrame(columns=["row"])
C = cached("position_cones.csv", cones)
for j, c in C.groupby("row"):
    ra, de = L.ra2000.iat[j], L.dec2000.iat[j]
    r0 = c.ra + c.pmra/3.6e6/np.cos(np.radians(c.dec))*dt; d0 = c.dec + c.pmdec/3.6e6*dt
    s = np.hypot((r0 - ra)*cos(radians(de)), d0 - de)*3600
    k = np.argmin(s.values)
    if s.iat[k] < 3.0:
        L.iat[j, L.columns.get_loc("dr4_id")] = int(c.source_id.iat[k]); L.iat[j, L.columns.get_loc("match_method")] = "position_cone"
L["dr4_id"] = L.dr4_id.astype("Int64")
L.to_csv(R + "data/curated/lit_multiplicity_long_dr4.csv", index=False)
print(L.groupby("survey").apply(lambda d: pd.Series(dict(n=len(d), matched=d.dr4_id.notna().sum()))))
print(L.match_method.value_counts())
