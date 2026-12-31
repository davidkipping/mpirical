import pandas as pd, requests, io, urllib.parse
R='./'
b=pd.read_csv(R+'data/curated/mann19_binaries.csv')
b=b[b.Name.isin(['Gl 125','HIP 111685','HIP 86707','LSJ1735+26'])]
out=[]
for _,r in b.iterrows():
    q=f"select koaid,object,date_obs,ut,ra,dec,filter,progid,progpi,koaimtyp,camname,itime,coadds,multisam,sampmode,propint,el,airmass,naxis1,naxis2,frameno from koa_nirc2 where contains(point('ICRS',ra,dec),circle('ICRS',{r.ra_j2000},{r.dec_j2000},0.02))=1"
    u='https://koa.ipac.caltech.edu/TAP/sync?REQUEST=doQuery&LANG=ADQL&FORMAT=csv&QUERY='+urllib.parse.quote(q)
    t=requests.get(u,timeout=300).text
    try: d=pd.read_csv(io.StringIO(t))
    except Exception as e: print(t[:500]); continue
    d['Name']=r.Name; out.append(d)
    print(r.Name,len(d),flush=True)
K=pd.concat(out); K.to_csv(R+'plans/dK_remeasure/koa_nirc2_all.csv',index=False)
