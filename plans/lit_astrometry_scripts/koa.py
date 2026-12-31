import pandas as pd, requests, io, urllib.parse
R='./'; S='scratch/'
b=pd.read_csv(R+'data/curated/mann19_binaries.csv')
out=[]
for _,r in b.iterrows():
    q=f"select koaid,object,date_obs,ra,dec,filter,progid,progpi,koaimtyp,camname,itime,coadds,propint from koa_nirc2 where contains(point('ICRS',ra,dec),circle('ICRS',{r.ra_j2000},{r.dec_j2000},0.012))=1 and mjd_obs > 57388"
    u='https://koa.ipac.caltech.edu/TAP/sync?REQUEST=doQuery&LANG=ADQL&FORMAT=csv&QUERY='+urllib.parse.quote(q)
    t=requests.get(u,timeout=120).text
    d=pd.read_csv(io.StringIO(t))
    d['Name']=r.Name; out.append(d)
    print(r.Name,len(d),flush=True)
K=pd.concat(out); K.to_csv(S+'koa_nirc2_post2016.csv',index=False)
