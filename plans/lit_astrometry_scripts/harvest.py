import pandas as pd, numpy as np, re, io
R='./'
D=R+'data/raw/lit_astrometry/downloads/'
S='scratch/'
sel=pd.read_csv(S+'sel.csv',dtype=str)
wdsset=set(sel.wds_id)
def readviz(path):
    lines=[l for l in open(path,encoding='utf-8',errors='replace') if not l.startswith('#') and l.strip()]
    hdr=lines[0].rstrip('\n').split('\t'); body=lines[3:]
    rows=[ [c.strip() for c in l.rstrip('\n').split('\t')] for l in body]
    return pd.DataFrame(rows,columns=hdr)
def num(x):
    try: return float(x)
    except: return np.nan
recs=[]
def add(src,ref,wds,label,ep,pa,epa,sep_mas,esep,filt,ra=np.nan,de=np.nan,extra=''):
    recs.append(dict(source=src,reference=ref,wds=wds,label=label,epoch=ep,theta=pa,e_theta=epa,rho=sep_mas,e_rho=esep,filter=filt,ra=ra,de=de,extra=extra))
# SOAR annual (VizieR)
soar={'vizier_J_AJ_155_235_table3':('Tokovinin+2018 SOAR 2016-17','2018AJ....155..235T','Disc','Comp','Epoch','err'),
'vizier_J_AJ_158_48_table2':('Tokovinin+2019 SOAR 2018','2019AJ....158...48T','Disc','Comp','Epoch','err'),
'vizier_J_AJ_160_7_table2':('Tokovinin+2020 SOAR 2019','2020AJ....160....7T','DesLet',None,'Epoch.Y','err'),
'vizier_J_AJ_162_41_table2':('Tokovinin+2021 SOAR 2020','2021AJ....162...41T','Design',None,'Tobs','err'),
'vizier_J_AJ_164_58_table2':('Tokovinin+2022 SOAR 2021','2022AJ....164...58T','Dis',None,'Epoch','err'),
'vizier_J_AJ_166_139_table2':('Mason+2023 SOAR 2022','2023AJ....166..139M','Design',None,'Epoch.Y','err'),
'vizier_J_AJ_168_28_table1':('Tokovinin+2024 SOAR 2023','2024AJ....168...28T','Disc',None,'Epoch','e_PA')}
for d,(src,ref,dc,cc,ec,errc) in soar.items():
    t=readviz(D+d+'/data.tsv')
    for _,r in t[t.WDS.isin(wdsset)].iterrows():
        sep=num(r.Sep)*1000; err=num(r[errc])
        lab=r[dc]+(' '+r[cc] if cc else '')
        add(src,ref,r.WDS,lab,num(r[ec]),num(r.PA),np.degrees(err/sep) if sep>0 else np.nan,sep,num(r.e_Sep),r.Filt)
# SOAR 2024-25 MRT
for l in open(D+'soar2024_25_mrt/ajae6cf5t1_mrt.txt',encoding='utf-8',errors='replace'):
    w=l[0:10]
    if w in wdsset and len(l)>100:
        sep=num(l[91:97])*1000; err=num(l[86:90])
        add('Tokovinin+2026 SOAR 2024-25','2026AJ....172....8T',w,l[11:27].strip(),num(l[65:74]),num(l[80:85]),np.degrees(err/sep) if sep>0 else np.nan,sep,num(l[98:102]),l[75:77].strip())
# Vrijmoet 2022
t=readviz(D+'vizier_J_AJ_163_178_table2/data.tsv')
for _,r in t.iterrows():
    w=r.WDS[:10]
    if w in wdsset and r['Res?'].strip()=='Y':
        add('Vrijmoet+2022 SOAR M dwarfs','2022AJ....163..178V',w,r.WDS[10:].strip(),num(r['Obs.Y']),num(r.PA),np.nan,num(r.Sep)*1000,np.nan,'I',extra=r.Flags)
# Vrijmoet 2026 t1 (compilation; keep all, tag refs)
for l in open(D+'vrijmoet2026_mrt/ajae3b40t1_mrt.txt',encoding='utf-8',errors='replace'):
    w=l[0:10]
    if w in wdsset and len(l)>80 and l[34]=='Y':
        add('Vrijmoet+2026 compilation','2026AJ....171..186V:'+l[74:84].strip(),w,l[10:16].strip(),num(l[24:33]),num(l[45:52]),np.nan,num(l[36:44])*1000,np.nan,'I',extra=l[72].strip())
# Horch DSSI
for d,src,ref in [('vizier_J_AJ_157_56_table2','Horch+2019 DSSI','2019AJ....157...56H'),('vizier_J_AJ_159_233_table5','Horch+2020 DSSI IX','2020AJ....159..233H'),('vizier_J_AJ_161_295_table3','Horch+2021 DSSI X','2021AJ....161..295H')]:
    t=readviz(D+d+'/data.tsv')
    for _,r in t[t.WDS.isin(wdsset)].iterrows():
        ep=num(r.Date); ep=ep+2000 if ep<100 else ep
        lab=' '.join(str(r.get(c,'')) for c in ['Disc','Comp','Design'] if c in r)
        add(src,ref,r.WDS,lab,ep,num(r.PA),np.nan,num(r.Sep)*1000,np.nan,str(r['lambda'])+'nm')
# Mitrofanova (HIP-keyed; match coords later)
for d,src,ref in [('vizier_J_AJ_159_266_table1','Mitrofanova+2020 BTA','2020AJ....159..266M'),('vizier_J_AJ_162_156_table1','Mitrofanova+2021 BTA','2021AJ....162..156M')]:
    t=readviz(D+d+'/data.tsv')
    for _,r in t.iterrows():
        add(src,ref+':'+r.Ref+':'+r.Tel,'HIP'+r.HIP,r.HIP,num(r.Epoch),num(r.PA),num(r.e_PA),num(r.Sep),num(r.e_Sep),r.Filt,num(r._RA),num(r._DE))
# POKEMON II (VizieR) and IV (MRT)
t=readviz(D+'vizier_J_AJ_167_56_table4/data.tsv')
for _,r in t[t.WDS.isin(wdsset)].iterrows():
    add('Clark+2024 POKEMON II','2024AJ....167...56C',r.WDS,r.Name,2000+num(r.Epoch),num(r.PA1),np.nan,num(r.Sep1)*1000,np.nan,r.Filt+'nm')
    if r.Sep2.strip(): add('Clark+2024 POKEMON II','2024AJ....167...56C',r.WDS,r.Name+' comp2',2000+num(r.Epoch),num(r.PA2),np.nan,num(r.Sep2)*1000,np.nan,r.Filt+'nm')
for l in open(D+'pokemon4_mrt/ajae63c2t5_mrt.txt',encoding='utf-8',errors='replace'):
    w=l[18:28]
    if w in wdsset:
        add('Clark+2026 POKEMON IV','2026AJ....172...40C',w,l[0:17].strip(),2000+num(l[29:36]),num(l[46:51]),np.nan,num(l[52:58])*1000,np.nan,l[39:42].strip()+'nm')
        if l[66:78].strip(): add('Clark+2026 POKEMON IV','2026AJ....172...40C',w,l[0:17].strip()+' comp2',2000+num(l[29:36]),num(l[66:71]),np.nan,num(l[72:78])*1000,np.nan,l[39:42].strip()+'nm')
df=pd.DataFrame(recs); df.to_pickle(S+'harvest_raw.pkl'); print(df.source.value_counts())
