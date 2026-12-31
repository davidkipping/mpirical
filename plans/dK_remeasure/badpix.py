"""Build a static NIRC2 bad-pixel map from the downloaded 1024x1024 science frames.
A pixel is 'bad' if it is a >8-sigma outlier from its 3x3 neighbourhood median in >=30% of frames
(regions within 120 px of the bright star excluded)."""
import numpy as np, pandas as pd, sys
from astropy.io import fits
from scipy import ndimage
D='./data/raw/keck_dK/frames/'
O='./plans/dK_remeasure/out/'
S=pd.read_csv(O+'frame_inspect.csv')
S=S[S.nx==1024]
cnt=np.zeros((1024,1024)); use=np.zeros((1024,1024))
yy,xx=np.mgrid[:1024,:1024]
for r in S.itertuples():
    d=fits.getdata(D+r.koaid).astype(float)
    sm=ndimage.gaussian_filter(d,2); sm[:20]=sm[-20:]=0; sm[:,:20]=sm[:,-20:]=0
    y,x=np.unravel_index(np.argmax(sm),sm.shape)
    m=ndimage.median_filter(d,3); res=d-m
    ok=(xx-x)**2+(yy-y)**2>120**2
    s=1.4826*np.median(np.abs(res[ok]-np.median(res[ok])))
    cnt+=ok&(np.abs(res)>8*s); use+=ok
frac=cnt/np.maximum(use,1)
bad=(frac>0.3)
fits.writeto(O+'badpix_1024.fits',bad.astype(np.uint8),overwrite=True)
print('bad pixels:',bad.sum(), 'frames used', len(S))
