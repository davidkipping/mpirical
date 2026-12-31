import pandas as pd, sys
from astroquery.mast import Observations
from astropy.coordinates import SkyCoord
import astropy.units as u
Observations.TIMEOUT=120
R='./'; S='scratch/'
b=pd.read_csv(R+'data/curated/mann19_binaries.csv')
out=[]
for _,r in b.iterrows():
    try:
        t=Observations.query_region(SkyCoord(r.ra_j2000*u.deg,r.dec_j2000*u.deg),radius=0.015*u.deg)
        d=t.to_pandas()
        d=d[d.obs_collection.isin(['HST','JWST'])&(d.t_min>58300)][['obs_collection','instrument_name','filters','target_name','t_min','t_exptime','proposal_id','proposal_pi','dataproduct_type','intentType']]
    except Exception as e:
        print(r.Name,'ERR',e,flush=True); continue
    d['Name']=r.Name; out.append(d); print(r.Name,len(d),flush=True)
pd.concat(out).to_csv(S+'mast_post2018.csv',index=False)
