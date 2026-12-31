import pandas as pd
from astroquery.mast import Observations
from astropy.coordinates import SkyCoord
import astropy.units as u
R='./'; S='scratch/'
b=pd.read_csv(R+'data/curated/mann19_binaries.csv')
out=[]
for _,r in b.iterrows():
    try:
        t=Observations.query_criteria(coordinates=SkyCoord(r.ra_j2000*u.deg,r.dec_j2000*u.deg),radius=0.02*u.deg,obs_collection=['HST','JWST'],t_min=[58300,70000])
        d=t.to_pandas()[['obs_collection','instrument_name','filters','target_name','t_min','t_exptime','proposal_id','proposal_pi','dataproduct_type','intentType']] if len(t) else pd.DataFrame()
    except Exception as e:
        print(r.Name,'ERR',e); continue
    d['Name']=r.Name; out.append(d); print(r.Name,len(d),flush=True)
pd.concat(out).to_csv(S+'mast_post2018.csv',index=False)
