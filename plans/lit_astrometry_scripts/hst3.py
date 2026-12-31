import pandas as pd, requests, io, urllib.parse
R='./'; S='scratch/'
b=pd.read_csv(R+'data/curated/mann19_binaries.csv'); out=[]
for _,r in b.iterrows():
    q=f"SELECT obs_collection,instrument_name,filters,target_name,t_min,t_exptime,proposal_id,proposal_pi,dataproduct_type,intentType FROM dbo.ObsPointing WHERE CONTAINS(POINT('ICRS',s_ra,s_dec),CIRCLE('ICRS',{r.ra_j2000},{r.dec_j2000},0.015))=1"
    t=requests.get('https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync?LANG=ADQL&FORMAT=csv&QUERY='+urllib.parse.quote(q),timeout=120).text
    try: d=pd.read_csv(io.StringIO(t))
    except Exception as e: print(r.Name,'ERR',t[:200],flush=True); continue
    d=d[d.obs_collection.isin(['HST','JWST'])&(d.t_min>58300)]
    d['Name']=r.Name; out.append(d); print(r.Name,len(d),flush=True)
pd.concat(out).to_csv(S+'mast_post2018.csv',index=False)
