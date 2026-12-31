"""Delta Ks for all 62 Mann+19 systems with the NIRC2 Kcont colour correction applied with the sign of Mann's
own appendix figure (+0.005+0.031x), instead of the subtracted sign that reproduces his Table 1.
Method: published value + [weighted mean with +corr - weighted mean with -corr], inverse-variance weights
(this weighting with -corr reproduces Table 1 to a robust sd of 0.006 mag; scripts/20_dK_sign_grid.py).
Dupuy & Liu systems (no Table 2 contrasts) are unchanged. Switch: column dK_use_flag chooses which to adopt."""
import numpy as np, pandas as pd
t = pd.read_csv('data/curated/mann19_table2_Kcontrasts.csv'); b = pd.read_csv('data/curated/mann19_binaries.csv')
c = lambda x: 0.005 + 0.031*x
out = []
for n, g in t.groupby('Name'):
    w = 1/np.clip(g.e_dm.fillna(0.02).values, 0.005, None)**2
    m = ((g.inst == 'NIRC2') & (g.filt == 'K_cont_')).values
    x = g.dm.values
    delta = (np.sum(w*np.where(m, x + c(x), x)) - np.sum(w*np.where(m, x - c(x), x)))/np.sum(w)
    out.append(dict(Name=n, kcont_weight_frac=np.sum(w[m])/np.sum(w), delta=delta))
d = b[['Name','DeltaK','e_DeltaK']].merge(pd.DataFrame(out), on='Name', how='left').fillna({'delta': 0, 'kcont_weight_frac': 0})
d['dK_published'] = d.DeltaK; d['dK_kcont_fixed'] = d.DeltaK + d.delta
d['e_dK_kcont_fixed'] = np.hypot(d.e_DeltaK, 0.5*d.delta)   # half the shift as extra systematic error
d['dK_use_flag'] = 'kcont_fixed'    # flip to 'published' if A. Mann says Table 1 is right
d.drop(columns=['DeltaK']).to_csv('data/curated/mann19_dK_corrected.csv', index=False)
print(d.sort_values('delta', ascending=False)[['Name','dK_published','kcont_weight_frac','delta','dK_kcont_fixed']].round(3).to_string())
print('systems shifted > 0.02 mag:', (d.delta > 0.02).sum(), ' > 0.05:', (d.delta > 0.05).sum(), ' unchanged:', (d.delta == 0).sum())
