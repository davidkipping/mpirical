import sys, numpy as np, pandas as pd
from astropy.io import fits
from scipy import ndimage
D='./data/raw/keck_dK/frames/'
S=pd.read_csv('./plans/dK_remeasure/science_frames.csv')
rows=[]
for _,r in S.iterrows():
    f=D+r.koaid.strip()
    with fits.open(f) as h:
        d=h[0].data.astype(float); H=h[0].header
    co=H.get('COADDS',1)
    med=np.nanmedian(d)
    sm=ndimage.median_filter(d,3)
    y,x=np.unravel_index(np.nanargmax(sm),d.shape)
    pk=d[y,x]
    rows.append(dict(koaid=r.koaid.strip(),Name=r.Name,date=r.date_obs[:10],filt=H.get('FILTER'),itime=H.get('ITIME'),coadds=co,
       sampmode=H.get('SAMPMODE'),multisam=H.get('MULTISAM'),nx=d.shape[1],ny=d.shape[0],sky=med,peak=pk,peak_per_coadd=(pk-med)/co,x=x,y=y,
       aolbfwhm=H.get('AOLBFWHM'),pa=H.get('ROTPOSN'),rotmode=H.get('ROTMODE'),instangl=H.get('INSTANGL'),parang=H.get('PARANG'),el=H.get('EL'),
       utc=H.get('UTC',H.get('UT')),mjd=H.get('MJD-OBS'),obj=H.get('OBJECT'),pupil=H.get('PMSNAME'),camname=H.get('CAMNAME')))
o=pd.DataFrame(rows); o.to_csv('./plans/dK_remeasure/out/frame_inspect.csv',index=False)
pd.set_option('display.width',250)
print(o.drop(columns=['koaid','rotmode','utc','obj']).to_string())
