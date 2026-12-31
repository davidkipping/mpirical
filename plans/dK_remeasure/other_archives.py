import requests, pandas as pd, io, urllib.parse, json
R='./'
b=pd.read_csv(R+'data/curated/mann19_binaries.csv')
b=b[b.Name.isin(['Gl 125','HIP 111685','HIP 86707','LSJ1735+26'])]
rows=[]
for _,r in b.iterrows():
    q=f"""select dp_id,instrument_name,obs_collection,filter,t_min,t_exptime,target_name,dataproduct_type,s_ra,s_dec,proposal_id,obstech,access_estsize,release_date
    from ivoa.ObsCore where intersects(s_region, circle('ICRS',{r.ra_j2000},{r.dec_j2000},0.01))=1"""
    t=requests.get('https://archive.eso.org/tap_obs/sync',params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q),timeout=200).text
    d=pd.read_csv(io.StringIO(t)); d['Name']=r.Name; d['archive']='ESO phase3 (ObsCore)'; rows.append(d)
    # ESO raw archive (dbo.raw)
    q2=f"""select dp_id,instrument,filter_path,ins_mode,exp_start,exposure,object,prog_id,dp_cat,dp_tech,release_date from dbo.raw
    where instrument in ('NACO','SPHERE','NAOS+CONICA','SINFONI','ERIS') and ra between {r.ra_j2000-0.02} and {r.ra_j2000+0.02} and dec between {r.dec_j2000-0.02} and {r.dec_j2000+0.02}"""
    t2=requests.get('https://archive.eso.org/tap_obs/sync',params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q2),timeout=200).text
    try: d2=pd.read_csv(io.StringIO(t2)); d2['Name']=r.Name; d2['archive']='ESO raw'; rows.append(d2); print(r.Name,'ESO raw',len(d2))
    except Exception as e: print(t2[:300])
    print(r.Name,'ESO obscore',len(d))
    # Gemini
    from astropy.coordinates import SkyCoord; import astropy.units as u
    c=SkyCoord(r.ra_j2000*u.deg,r.dec_j2000*u.deg)
    url=f"https://archive.gemini.edu/jsonsummary/notengineering/ra={r.ra_j2000:.5f}/dec={r.dec_j2000:+.5f}/sr=60"
    try:
        j=requests.get(url,timeout=200).json(); g=pd.DataFrame(j)
        if len(g): g=g[[c for c in ['name','instrument','filter_name','ut_datetime','exposure_time','object','program_id','observation_class','observation_type','release','adaptive_optics','camera'] if c in g]]
        g['Name']=r.Name; g['archive']='Gemini'; rows.append(g); print(r.Name,'Gemini',len(g), g.instrument.value_counts().to_dict() if len(g) else '')
    except Exception as e: print('gemini fail',e)
A=pd.concat(rows,ignore_index=True)
A.to_csv(R+'plans/dK_remeasure/out/eso_gemini_frames.csv',index=False)
