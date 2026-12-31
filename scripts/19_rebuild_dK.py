"""Rebuild Mann+19 Delta Ks from the per-epoch K-band contrasts in Table 2, to (1) infer which colour
corrections Mann applied, filter by filter, and (2) produce Delta Ks under both signs of the correction."""
import numpy as np, pandas as pd
KF = {'BrG','H2','H2-1','H2v=2-1','IB2.12','IB2.18','K','K_cont_',"K'",'K2','Ks'}
rows = []
for l in open('data/raw/mann19_src/anc/Table2.mrt'):
    if len(l) < 88 or not l[81:87].strip() or l[73:80].strip() not in KF: continue
    src = l[94:140].strip(); inst = next((i for i in ['NIRC2','KIR','NaCo','NIRI'] if i.lower() in src.lower()), 'lit:'+src[:30])
    rows.append(dict(Name=l[:10].strip(), date=l[32:42], filt=l[73:80].strip(), inst=inst,
                     dm=float(l[81:87]), e_dm=float(l[88:93]) if l[88:93].strip() else np.nan))
t = pd.DataFrame(rows); t.to_csv('data/curated/mann19_table2_Kcontrasts.csv', index=False)
b = pd.read_csv('data/curated/mann19_binaries.csv')
print(t.groupby(['inst','filt']).size().to_string())
# systems whose K-band contrasts are a single instrument+filter combination
out = []
for n, g in t.groupby('Name'):
    combos = set(zip(g.inst, g.filt))
    e = np.hypot(g.e_dm.fillna(0.02), 0.0)  # weights from quoted errors
    w = 1/np.clip(e, 0.005, None)**2; m = np.sum(w*g.dm)/np.sum(w)
    pub = b.loc[b.Name == n, 'DeltaK']
    out.append(dict(Name=n, combos=';'.join(f'{i}/{f}' for i, f in sorted(combos)), n=len(g), single=len(combos)==1,
                    raw_wmean=m, raw_mean=g.dm.mean(), published=pub.iloc[0] if len(pub) else np.nan))
o = pd.DataFrame(out); o['diff'] = o.published - o.raw_wmean
for c, g in o[o.single].groupby('combos'):
    if len(g) >= 2:
        p = np.polyfit(g.raw_wmean, g['diff'], 1)
        print(f'{c:25s} N={len(g):2d}  published-raw = {p[0]:+.4f}*dm {p[1]:+.4f}   rms about fit {np.std(g["diff"]-np.polyval(p,g.raw_wmean)):.4f}')
    else:
        print(f'{c:25s} N=1  diff={g["diff"].iloc[0]:+.4f} at dm={g.raw_wmean.iloc[0]:.3f}')
o.to_csv('data/curated/mann19_dK_rebuild_diagnostics.csv', index=False)
print(o.sort_values('combos').round(3).to_string())
