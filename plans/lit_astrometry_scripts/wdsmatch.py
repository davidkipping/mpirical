import pandas as pd, numpy as np, sys
from astropy.coordinates import SkyCoord
import astropy.units as u
R='./'
D=R+'data/raw/lit_astrometry/downloads/'
rows=[]
for line in open(D+'wds_summ/wdsweb_summ2.txt',encoding='latin1'):
    if len(line)<130 or not line[:5].isdigit(): continue
    pc=line[112:130].strip()
    try:
        ra=int(pc[0:2])*15+int(pc[2:4])/4+float(pc[4:9])/240
        sg=-1 if pc[9]=='-' else 1
        de=sg*(int(pc[10:12])+int(pc[12:14])/60+float(pc[14:18])/3600)
    except Exception: 
        # fallback: WDS id arcmin coords
        w=line[:10]; ra=(int(w[0:2])+int(w[2:5])/600)*15; de=(1 if w[5]=='+' else -1)*(int(w[6:8])+int(w[8:10])/60)
    def f(a,b):
        s=line[a:b].strip(); 
        try: return float(s)
        except: return np.nan
    rows.append(dict(wds=line[:10],disc=line[10:17].strip(),comp=line[17:22].strip(),first=f(23,27),last=f(28,32),nobs=f(33,37),
        pa1=f(38,41),pa2=f(42,45),sep1=f(46,51),sep2=f(52,58),m1=f(58,63),m2=f(64,69),spt=line[70:79].strip(),notes=line[107:111].strip(),ra=ra,de=de,line=line.rstrip()))
w=pd.DataFrame(rows); w.to_pickle('scratch/wds.pkl')
b=pd.read_csv(R+'data/curated/mann19_binaries.csv')
cw=SkyCoord(w.ra.values*u.deg,w.de.values*u.deg); cb=SkyCoord(b.ra_j2000.values*u.deg,b.dec_j2000.values*u.deg)
for i,r in b.iterrows():
    sep=cb[i].separation(cw).arcsec
    m=w[sep<60].copy(); m['d']=sep[sep<60]
    print(f"=== {r.Name} {r.Comp}")
    for _,x in m.sort_values('d').iterrows():
        print(f"  {x.d:5.1f}\" {x.wds} {x.disc:8s} {x.comp:5s} {x['first']:.0f}-{x['last']:.0f} n={x.nobs:.0f} sep {x.sep1}-{x.sep2} m {x.m1} {x.m2} {x.spt} {x.notes}")
