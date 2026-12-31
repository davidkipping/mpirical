"""Match the 65 unflagged new DR4 resolved pairs to WDS entries by position (moved back to J2000 with
the DR4 proper motion; DR4 reference epoch assumed J2017.5). Writes data/curated/dr4_new_pairs_wds_ids.csv."""
import re, numpy as np, pandas as pd
rows = []
for L in open('data/raw/lit_astrometry/downloads/wds_summ/wdsweb_summ2.txt', errors='ignore'):
    m = re.match(r'^(\d{5}[+-]\d{4})', L)
    if not m or len(L) < 130: continue
    pc = L[112:130]
    mm = re.match(r'(\d\d)(\d\d)(\d\d\.\d+)([+-])(\d\d)(\d\d)(\d\d\.?\d*)', pc.strip())
    if not mm: continue
    h, mi, s, sg, d, dm, ds = mm.groups()
    ra = 15*(int(h)+int(mi)/60+float(s)/3600); dec = (1 if sg=='+' else -1)*(int(d)+int(dm)/60+float(ds)/3600)
    rows.append((m.group(1), L[10:17].strip(), L[17:22].strip(), int(L[28:32]) if L[28:32].strip().isdigit() else np.nan,
                 int(L[33:37]) if L[33:37].strip().isdigit() else np.nan, float(L[52:58]) if L[52:58].strip() else np.nan, ra, dec))
w = pd.DataFrame(rows, columns=['wds_id','discoverer','comp','last_obs','n_obs','sep_last','ra','dec'])
t = pd.read_csv('data/curated/dr4_new_pairs_coverage_tiers.csv')
n = pd.read_csv('data/curated/dr4_rpo_new_lowmass_calibrators.csv').set_index('source_id')
out = []
for _, r in t.iterrows():
    s = n.loc[r.source_id]; dt = 2000 - 2017.5
    ra0 = s.ra + s.pmra/3.6e6*dt/np.cos(np.radians(s.dec)); de0 = s.dec + s.pmdec/3.6e6*dt
    sep = 3600*np.hypot((w.ra-ra0)*np.cos(np.radians(de0)), w.dec-de0)
    k = sep.idxmin(); best = w.loc[k]
    out.append(dict(source_id=r.source_id, tier=r.tier, P_yr=r.P_yr, wds_id=best.wds_id if sep[k] < 10 else '',
                    discoverer=best.discoverer if sep[k] < 10 else '', comp=best.comp if sep[k] < 10 else '',
                    match_sep_arcsec=round(sep[k],2), wds_last_obs=best.last_obs if sep[k]<10 else np.nan,
                    wds_n_obs=best.n_obs if sep[k]<10 else np.nan, ra_j2000=ra0, dec_j2000=de0))
o = pd.DataFrame(out); o.to_csv('data/curated/dr4_new_pairs_wds_ids.csv', index=False)
print(o.drop(columns=['ra_j2000','dec_j2000']).to_string()); print('matched', (o.wds_id!='').sum(), 'of', len(o))
