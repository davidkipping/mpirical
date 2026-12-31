"""Which combination of correction signs best reproduces Mann's published Delta Ks across all systems?
Corrections read off his appendix figures (Delta Ks - Delta X as a function of Delta X):
NIRC2 Kcont +0.005+0.031x ; KIR K' -0.021x ; NaCo Ks -0.011x. Others: none."""
import itertools, numpy as np, pandas as pd
t = pd.read_csv('data/curated/mann19_table2_Kcontrasts.csv'); b = pd.read_csv('data/curated/mann19_binaries.csv').set_index('Name')
corr = {('NIRC2','K_cont_'): lambda x: 0.005+0.031*x, ('KIR',"K'"): lambda x: -0.021*x, ('NaCo','Ks'): lambda x: -0.011*x}
def model(signs, weighting):
    res = {}
    for n, g in t.groupby('Name'):
        x = g.dm.values.copy()
        for (k, f), s in zip(corr.items(), signs):
            m = (g.inst.values == k[0]) & (g.filt.values == k[1]); x[m] = x[m] + s*f(x[m])
        w = 1/np.clip(g.e_dm.fillna(0.02).values, 0.005, None)**2 if weighting == 'ivar' else np.ones(len(x))
        res[n] = np.sum(w*x)/np.sum(w) if weighting != 'median' else np.median(x)
    r = pd.Series(res); return b.loc[r.index, 'DeltaK'] - r
for wt in ['ivar', 'mean', 'median']:
    print('weighting', wt)
    for signs in itertools.product([-1, 0, 1], repeat=3):
        d = model(signs, wt); print(f'  Kcont {signs[0]:+d}  KIR-Kp {signs[1]:+d}  NaCo-Ks {signs[2]:+d}   median {d.median():+.4f}  robust sd {1.4826*np.median(abs(d-d.median())):.4f}  rms {np.sqrt((d**2).mean()):.4f}')
