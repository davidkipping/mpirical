"""Delta Ks for the Mann+19 systems, corrected following A. Mann's reply (email, 30 Dec 2026):
  * the sign flip affects ALL filter corrections, not only NIRC2 Kcont;
  * the appendix figures are correct (his re-derivation gives a Kcont slope nearer 0.036 than 0.031);
  * Mann's M-L fit used the correct magnitudes: only Table 1 is wrong;
  * some systems were entered by hand and are correct as published: GJ 570B (our "Gl 570" BC), GJ 22A ("Gl 22" AC),
    Gl 831, GJ 3412 (not in the final 62) and the 7 Dupuy & Liu systems (no Table 2 contrasts here).

Corrections (Delta Ks - Delta X as a function of Delta X, read off his appendix figures):
  NIRC2 Kcont +0.005 + 0.031x ; KIR K' -0.021x ; NaCo Ks -0.011x ; none for other filters.
Table 1 = inverse-variance mean with each correction SUBTRACTED; the corrected value adds it. So
  dK_corrected = published + 2 * sum(w * c(x)) / sum(w)   over the corrected filters.
Error: published error (+) the slope uncertainty Andrew mentions (0.005 per mag of contrast, on the Kcont share).
Outputs data/curated/mann19_dK_corrected_v2.csv (columns kept compatible with v1: dK_kcont_fixed = corrected value).
"""
import numpy as np, pandas as pd

t = pd.read_csv('data/curated/mann19_table2_Kcontrasts.csv')
b = pd.read_csv('data/curated/mann19_binaries.csv')
CORR = {('NIRC2', 'K_cont_'): lambda x: 0.005 + 0.031 * x,
        ('KIR', "K'"): lambda x: -0.021 * x,
        ('NaCo', 'Ks'): lambda x: -0.011 * x}
MANUAL_OK = {'Gl 570', 'Gl 22', 'Gl 831'}

rows = []
for n, g in t.groupby('Name'):
    w = 1 / np.clip(g.e_dm.fillna(0.02).values, 0.005, None) ** 2
    x = g.dm.values
    c = np.zeros_like(x)
    frac = {}
    for (inst, filt), f in CORR.items():
        m = ((g.inst == inst) & (g.filt == filt)).values
        c[m] = f(x[m])
        frac[f'w_{inst}_{filt}'.replace("'", 'p')] = np.sum(w[m]) / np.sum(w)
    delta = 2 * np.sum(w * c) / np.sum(w)
    kc = ((g.inst == 'NIRC2') & (g.filt == 'K_cont_')).values
    slope_sys = 0.005 * np.sum(w[kc] * x[kc]) / np.sum(w)
    rows.append(dict(Name=n, delta=delta, slope_sys=slope_sys, **frac))
d = b[['Name', 'DeltaK', 'e_DeltaK']].merge(pd.DataFrame(rows), on='Name', how='left').fillna(0.0)
d['manual_ok'] = d.Name.isin(MANUAL_OK)
d.loc[d.manual_ok, ['delta', 'slope_sys']] = 0.0
d['dK_published'] = d.DeltaK
d['dK_kcont_fixed'] = d.DeltaK + d.delta            # name kept for compatibility: = fully corrected value
d['e_dK_kcont_fixed'] = np.hypot(d.e_DeltaK, d.slope_sys)
d['dK_use_flag'] = 'corrected_all_filters'
v1 = pd.read_csv('data/curated/mann19_dK_corrected.csv').set_index('Name')
d['delta_v1'] = d.Name.map(v1.delta)
d.drop(columns=['DeltaK']).to_csv('data/curated/mann19_dK_corrected_v2.csv', index=False)
pd.set_option('display.width', 200)
print(d.assign(chg=d.delta - d.delta_v1).sort_values('chg', key=abs, ascending=False)
      [['Name', 'dK_published', 'delta_v1', 'delta', 'dK_kcont_fixed', 'e_dK_kcont_fixed', 'manual_ok']].head(15).round(3).to_string())
print('shift > 0.02:', (d.delta.abs() > 0.02).sum(), '> 0.05:', (d.delta.abs() > 0.05).sum(),
      'unchanged:', (d.delta == 0).sum(), 'max |v2 - v1|:', round((d.delta - d.delta_v1).abs().max(), 3))
