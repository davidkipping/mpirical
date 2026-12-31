"""For Mann+2019 systems whose K-band contrasts are ALL NIRC2 Kcont, compare the published Delta Ks
with the weighted mean of the per-epoch Kcont contrasts in Table 2, to infer the colour correction Mann applied."""
import pandas as pd, numpy as np
R='./'
b=pd.read_csv(R+'data/curated/mann19_binaries.csv')
rows=[l for l in open(R+'data/raw/mann19_src/anc/Table2.mrt') if len(l)>87 and l[81:87].strip()]
K={'K_cont_','BrG',"K'",'Ks','K','Kp','K2','IB2.12','H2','H2-1','H2v=2-1'}
out=[]
for _,r in b.iterrows():
    allk=[l for l in rows if l[:10].strip()==r.Name and l[73:80].strip() in K]
    kc=[l for l in allk if l[73:80].strip()=='K_cont_']
    if kc and len(allk)==len(kc):
        v=np.array([float(l[81:87]) for l in kc]); e=np.hypot(np.array([float(l[88:93]) for l in kc]),0.016)
        m=np.sum(v/e**2)/np.sum(1/e**2)
        out.append(dict(Name=r.Name,n=len(kc),Kcont_mean=m,Mann_final=r.DeltaK,diff=r.DeltaK-m,
                        expected_if_plus=m+0.005+0.031*m))
o=pd.DataFrame(out); print(o.round(3).to_string())
c=np.polyfit(o.Kcont_mean,o['diff'],1); print('fit: published - raw Kcont = %.4f*dKcont %+.4f'%tuple(c))
o.to_csv(R+'plans/dK_remeasure/out/mann_kcont_only_systems.csv',index=False)
