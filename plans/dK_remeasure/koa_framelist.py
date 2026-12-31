import pandas as pd, requests, io, urllib.parse
R='./'
b=pd.read_csv(R+'data/curated/mann19_binaries.csv')
b=b[b.Name.isin(['Gl 125','HIP 111685','HIP 86707','LSJ1735+26'])]
cols="koaid,filehand,object,date_obs,ut,mjd_obs,ra,dec,filter,fwiname,fwoname,progid,progpi,koaimtyp,camname,itime,coadds,multisam,sampmode,propint,el,airmass,rotposn,instangl,rotmode,parantel,aodmstat,aolbfwhm,wxdomhum,qoffline"
def tap(q):
    u='https://koa.ipac.caltech.edu/TAP/sync?REQUEST=doQuery&LANG=ADQL&FORMAT=csv&QUERY='+urllib.parse.quote(q)
    return pd.read_csv(io.StringIO(requests.get(u,timeout=300).text))
out=[]
for _,r in b.iterrows():
    d=tap(f"select {cols} from koa_nirc2 where contains(point('ICRS',ra,dec),circle('ICRS',{r.ra_j2000},{r.dec_j2000},0.02))=1")
    d['Name']=r.Name; out.append(d)
K=pd.concat(out)
K['kband']=K['filter'].str.contains(r'\bK|Kp|Ks|Kcont|Brgamma|H2_|CO',regex=True) & ~K['filter'].str.contains('Lp|Ms|H \+|J \+')
K.to_csv(R+'plans/dK_remeasure/koa_nirc2_framelist.csv',index=False)
print(K.groupby(['Name','date_obs','filter','camname','object']).size())
# calibrations on the same nights
nights=sorted(K.loc[K.kband,'date_obs'].str[:10].unique())
cal=[]
for n in nights:
    d=tap(f"select koaid,filehand,object,date_obs,ut,filter,koaimtyp,camname,itime,coadds,multisam,sampmode from koa_nirc2 where date_obs='{n}' and koaimtyp in ('flatlamp','flatlampoff','dark','flatlampon')")
    cal.append(d); print(n,len(d),d.groupby(['koaimtyp','filter']).size().to_dict() if len(d) else '')
pd.concat(cal).to_csv(R+'plans/dK_remeasure/koa_nirc2_calibs.csv',index=False)
