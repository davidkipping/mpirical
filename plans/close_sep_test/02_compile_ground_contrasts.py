"""Compile ground-based resolved contrasts (magnitude differences between the two stars of a pair) from
speckle and adaptive-optics tables into one long table, one row per measurement.

Columns: cat, wds, name, ra, dec (J2000 deg, approximate target position), epoch (yr), lam_nm (filter centre),
band (I-like / V-like / R-like / K), sep (arcsec), pa (deg), dm (mag), flag (raw quality flag), good (bool)

"good" excludes: upper/lower limits, SOAR ':' (noisy, dm likely over-estimated), entries without dm.
Run with python -I (reads untrusted downloads). Output: data/raw/close_sep_test/ground_contrasts_long.csv
"""
import re, numpy as np, pandas as pd
R = "./"
D = R + "data/raw/lit_astrometry/downloads/"

def vz(path):
    L = [l.rstrip("\n").split("\t") for l in open(path) if not l.startswith("#") and l.strip()]
    hdr = [h.strip() for h in L[0]]
    rows = [r + [""]*(len(hdr) - len(r)) for r in L[3:]]
    d = pd.DataFrame(rows, columns=hdr)
    return d.apply(lambda c: c.str.strip())

num = lambda s: pd.to_numeric(s, errors="coerce")
SOAR_LAM = {"I": 824, "y": 543, "V": 550, "R": 650, "B": 440, "HA": 656}

# WDS summary: precise coordinates for tables without positions
wds = {}
for l in open(D + "wds_summ/wdsweb_summ2.txt", encoding="latin-1"):
    if len(l) < 130 or not re.match(r"\d{5}[+-]\d{4}", l[:10]): continue
    pc = l[112:].strip()
    m = re.match(r"(\d{2})(\d{2})(\d{2}\.\d+)([+-])(\d{2})(\d{2})(\d{2}\.?\d*)", pc)
    if not m or l[:10] in wds: continue
    h, mi, s, sg, dd, dm_, ds = m.groups()
    ra = 15*(int(h) + int(mi)/60 + float(s)/3600)
    dec = (1 if sg == "+" else -1)*(int(dd) + int(dm_)/60 + float(ds)/3600)
    wds[l[:10]] = (ra, dec)

out = []
def add(cat, d, wds_c, name_c, ra_c, dec_c, ep, filt, sep, pa, dm, flag, lim=None, ep_off=0.0, lam=None, sep_scale=1.0):
    t = pd.DataFrame(dict(cat=cat, wds=d[wds_c] if wds_c else "", name=d[name_c] if name_c else "",
                          ra=num(d[ra_c]) if ra_c else np.nan, dec=num(d[dec_c]) if dec_c else np.nan,
                          epoch=num(d[ep]) + ep_off, sep=num(d[sep])*sep_scale, pa=num(d[pa]) if pa else np.nan,
                          dm=num(d[dm]), flag=d[flag] if flag else "", lim=d[lim] if lim else ""))
    if lam is not None: t["lam_nm"] = lam
    else: t["lam_nm"] = d[filt].map(lambda f: SOAR_LAM.get(f.strip(), num(pd.Series([f.split("/")[0]])).iloc[0]))
    t["filt_raw"] = d[filt] if filt else ""
    out.append(t)

# SOAR series (Tokovinin, Mason, Mendez et al.), filters I (824/170 nm) and y (543/22 nm)
for tab, ep, dmc, fl in [("155_235_table3", "Epoch", "Dmag", "f_Dmag"), ("158_48_table2", "Epoch", "Dm", "f_Dm"),
                         ("160_7_table2", "Epoch.Y", "Delm", "f_Delm"), ("162_41_table2", "Tobs", "dmag", "f_dmag"),
                         ("164_58_table2", "Epoch", "Dmag", "f_Dmag"), ("166_139_table2", "Epoch.Y", "Delm", "f_Delm"),
                         ("168_28_table1", "Epoch", "Delm", "f_Delm")]:
    d = vz(D + f"vizier_J_AJ_{tab}/data.tsv")
    rac = "RAJ2000" if "RAJ2000" in d else "_RA"; dec_ = "DEJ2000" if "DEJ2000" in d else "_DE"
    namec = "OName" if "OName" in d else None
    add("SOAR_" + tab.split("_table")[0], d, "WDS", namec, rac, dec_, ep, "Filt", "Sep", "PA", dmc, fl)

# SOAR 2024-25 (MRT fixed width)
rows = []
for l in open(D + "soar2024_25_mrt/ajae6cf5t1_mrt.txt", encoding="latin-1"):
    if not re.match(r"\d{5}[+-]\d{4}", l[:10]) or len(l) < 108: continue
    rows.append(dict(WDS=l[0:10], OName=l[28:44].strip(), RA=l[45:54], DE=l[55:64], ep=l[65:74], Filt=l[75:77].strip(),
                     PA=l[80:85], Sep=l[91:97], dm=l[103:107], fl=l[108:109].strip()))
add("SOAR_2024_25", pd.DataFrame(rows), "WDS", "OName", "RA", "DE", "ep", "Filt", "Sep", "PA", "dm", "fl")

# Vrijmoet+2022 (SOAR, 25 pc M dwarfs; I band) and Vrijmoet+2026 (SOAR, 30 pc M dwarfs; I band)
d = vz(D + "vizier_J_AJ_163_178_table2/data.tsv"); d = d[d["Res?"] == "Y"]
d["Filt"] = "I"; add("Vrijmoet2022", d, "WDS", None, None, None, "Obs.Y", "Filt", "Sep", "PA", "Dmag", "Flags")
rows = []
for l in open(D + "vrijmoet2026_mrt/ajae3b40t1_mrt.txt", encoding="latin-1"):
    if not re.match(r"\d{5}[+-]\d{4}", l[:10]) or len(l) < 60: continue
    rows.append(dict(WDS=l[0:10], ep=l[24:33], res=l[34:35], Sep=l[36:44], PA=l[45:52], dm=l[53:56], fl=l[72:73].strip(),
                     refs=l[74:84].strip(), Filt="I"))
d = pd.DataFrame(rows); d = d[(d.res == "Y") & d.refs.str.contains("SOAR|This|TW|Tok|Vri", regex=True, na=False) | (d.res == "Y")]
add("Vrijmoet2026", d, "WDS", None, None, None, "ep", "Filt", "Sep", "PA", "dm", "fl")

# Horch et al. DSSI/NESSI (WIYN, Gemini): filters 562/692/832/880 nm; '<' = limit
d = vz(D + "vizier_J_AJ_157_56_table2/data.tsv")
add("Horch2019", d, "WDS", "OName", "_RA", "_DE", "Date", "lambda", "Sep", "PA", "Dmag", "f_Dmag", lim="l_Dmag", ep_off=2000)
d = vz(D + "vizier_J_AJ_159_233_table5/data.tsv")
add("Horch2020", d, "WDS", "OName", "_RA", "_DE", "Date", "lambda", "Sep", "PA", "dmag", "fcat", lim="l_dmag")
d = vz(D + "vizier_J_AJ_161_295_table3/data.tsv")
add("Horch2021", d, "WDS", "OName", None, None, "Date", "lambda", "Sep", "PA", "dmag", "Flag", lim="l_dmag", ep_off=2000)
# POKEMON (Clark+2024 and 2026), DSSI/NESSI/'Alopeke-like filters; Epoch = year - 2000
d = vz(D + "vizier_J_AJ_167_56_table4/data.tsv")
add("POKEMON2024", d, "WDS", "Name", None, None, "Epoch", "Filt", "Sep1", "PA1", "Dmag1", None, lim="l_Dmag1", ep_off=2000)
rows = []
for l in open(D + "pokemon4_mrt/ajae63c2t5_mrt.txt", encoding="latin-1"):
    if len(l) < 60 or not re.match(r"\d{5}[+-]\d{4}", l[18:28]): continue
    rows.append(dict(name=l[0:17].strip(), WDS=l[18:28], ep=l[29:36], lf=l[37:38].strip(), Filt=l[39:42].strip(),
                     PA=l[46:51], Sep=l[52:58], ld=l[59:60].strip(), dm=l[61:65]))
d = pd.DataFrame(rows); d["lim"] = d.lf + d.ld
add("POKEMON2026", d, "WDS", "name", None, None, "ep", "Filt", "Sep", "PA", "dm", None, lim="lim", ep_off=2000)

# Mann+2019 Table 2: per-epoch AO contrasts (raw filters). K-band only here; Kcont/BrG converted to Ks with the
# corrected (+) sign: dKs = dKcont + (0.005 + 0.031 dKcont)
rows = []
for l in open(R + "data/raw/mann19_src/anc/Table2.mrt", encoding="latin-1"):
    if len(l) < 90 or not re.match(r"\d{4}-\d{2}-\d{2}", l[32:42]): continue
    rows.append(dict(name=l[0:10].strip(), RA=15*(int(l[11:13]) + int(l[14:16])/60 + float(l[17:21])/3600),
                     DE=(-1 if l[22] == "-" else 1)*(int(l[23:25]) + int(l[26:28])/60 + int(l[29:31])/3600),
                     ep=pd.Timestamp(l[32:42]).year + (pd.Timestamp(l[32:42]).day_of_year - 0.5)/365.25,
                     sep=l[43:51], pa=l[59:66], filt=l[73:80].strip(), dm=l[81:87], edm=l[88:93], src=l[94:140].strip()))
d = pd.DataFrame(rows); d["sep"] = num(d.sep)/1000
d = d[d.filt.isin(["K", "Ks", "K'", "K_cont_", "BrG"]) & num(d.dm).notna()].copy()
raw = num(d.dm); narrow = d.filt == "K_cont_"   # BrG (2.166 um) sits at the Ks centre: no correction
d["dm"] = np.where(narrow, raw + 0.005 + 0.031*raw, raw)
d["WDS"] = ""; d["lamb"] = 2150
add("Mann2019_K", d, "WDS", "name", "RA", "DE", "ep", "filt", "sep", "pa", "dm", "src", lam=2150)
out[-1]["edm"] = num(d.edm).values

C = pd.concat(out, ignore_index=True)
C["wds"] = C.wds.fillna("").str.strip()
miss = C.ra.isna() & C.wds.isin(wds.keys())
C.loc[miss, "ra"] = C.loc[miss, "wds"].map(lambda w: wds[w][0]); C.loc[miss, "dec"] = C.loc[miss, "wds"].map(lambda w: wds[w][1])
C["lim"] = C["lim"].fillna("").astype(str).str.strip()
C["flag"] = C["flag"].fillna("").astype(str).str.strip()
soarlike = C.cat.str.startswith("SOAR") | C.cat.str.startswith("Vrij")
C["good"] = C.dm.notna() & C.sep.notna() & C.ra.notna() & (C.lim == "") & ~(soarlike & C.flag.str.contains(":"))
# Vrijmoet+2022/2026 re-list SOAR measurements already in the Tokovinin series (including y-band ones that their
# table labels as I): drop a Vrijmoet row if a SOAR row of the same WDS system has the same epoch and separation
S_ = C[C.cat.str.startswith("SOAR")][["wds", "epoch", "sep"]]
vr = C.cat.str.startswith("Vrij")
key = lambda d: d.wds + "|" + (d.epoch*100).round().astype("Int64").astype(str)
soar_keys = dict()
for k_, s_ in zip(key(S_), S_.sep): soar_keys.setdefault(k_, []).append(s_)
dup = [vr.iloc[i] and any(abs(sp - x) < 0.003 for x in soar_keys.get(kk, [])) for i, (kk, sp) in enumerate(zip(key(C), C.sep))]
C["dup_of_soar"] = dup
print("Vrijmoet rows duplicating SOAR rows:", int(np.sum(dup)))
C.loc[C.dup_of_soar, "good"] = False
C["band"] = pd.cut(C.lam_nm, [0, 600, 750, 1000, 3000], labels=["V", "R", "I", "K"])
C.to_csv(R + "data/raw/close_sep_test/ground_contrasts_long.csv", index=False)
print(C.groupby("cat").agg(n=("dm", "size"), good=("good", "sum"), lt05=("sep", lambda s: (s < 0.5).sum())))
print("good, sep<0.6:", (C.good & (C.sep < 0.6)).sum(), " missing coords:", C.ra.isna().sum())
