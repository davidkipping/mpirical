import pandas as pd, numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
S='scratch/'
R='./'
df=pd.read_pickle(S+'harvest_raw.pkl')
sel=pd.read_csv(S+'sel.csv',dtype=str)
b=pd.read_csv(R+'data/curated/mann19_binaries.csv')
sel=sel.merge(b[['Name','ra_j2000','dec_j2000']],on='Name')
# Mitrofanova coord match
m=df.wds.str.startswith('HIP')
cm=SkyCoord(df[m].ra.values*u.deg,df[m].de.values*u.deg); cs=SkyCoord(sel.ra_j2000.values*u.deg,sel.dec_j2000.values*u.deg)
mw=[]
for c in cm:
    d=c.separation(cs).arcsec; j=int(np.argmin(d)); mw.append(sel.wds_id.values[j] if d[j]<30 else None)
df.loc[m,'wds']=mw
df=df[df.wds.notna()]
print(df[df.source.str.startswith('Mitro')].groupby('wds').size())
t2=pd.read_csv(S+'t2.csv'); t2['ep']=pd.to_datetime(t2.Date,errors='coerce')
t2['dy']=t2.ep.dt.year+(t2.ep.dt.dayofyear-0.5)/365.25
t5=pd.read_csv(S+'t5.csv')
out=[]
for _,s in sel.iterrows():
    x=df[df.wds==s.wds_id].copy()
    x['Name']=s.Name
    out.append(x)
X=pd.concat(out)
X.to_pickle(S+'matched.pkl')
pd.set_option('display.width',250); pd.set_option('display.max_rows',2000); pd.set_option('display.max_colwidth',40)
for n,g in X.groupby('Name',sort=False):
    tt=t2[t2.Name.str.strip()==n]
    last=tt.dy.max() if len(tt) else np.nan
    print(f'#### {n} WDS {g.wds.iloc[0]} Mann last {last:.3f} nMann {len(tt)}; Mann last rho {tt.rho.iloc[-1] if len(tt) else np.nan}')
    print(g.sort_values('epoch')[['source','reference','label','epoch','rho','theta','e_rho','e_theta','filter']].to_string(index=False))
