"""Synthetic K-band colour terms: Delta(2MASS Ks) - Delta(NIRC2 filter X) for pairs of IRTF-library dwarfs."""
import numpy as np, glob, re, itertools, pandas as pd
from astropy.io.votable import parse
F='./data/raw/keck_dK/filters/'
SP='./data/raw/keck_dK/spectra/All_text_091201/'
def filt(n):
    t=parse(F+n).get_first_table().to_table(); return np.array(t['Wavelength'])/1e4, np.array(t['Transmission'])
FL={k:filt(v) for k,v in dict(Kcont='Keck_NIRC2.Kcont.xml',Kp='Keck_NIRC2.Kp.xml',Ks_N='Keck_NIRC2.Ks.xml',K_N='Keck_NIRC2.K.xml',Ks2M='2MASS_2MASS.Ks.xml').items()}
def mag(w,f,band):
    fw,ft=FL[band]; T=np.interp(w,fw,ft,left=0,right=0)
    return -2.5*np.log10(np.trapezoid(f*T*w,w)/np.trapezoid(T*w,w))   # photon-counting, arbitrary zero point
rows=[]
for p in sorted(glob.glob(SP+'*V_*.txt')):
    a=np.loadtxt(p,comments='#'); w,f=a[:,0],a[:,1]; ok=np.isfinite(f)&(w>1.9)&(w<2.5); w,f=w[ok],f[ok]
    st=re.match(r'([KM][0-9.]+)V',p.split('/')[-1]).group(1)
    num=(0 if st[0]=='K' else 10)+float(st[1:])
    if num<5: continue
    rows.append(dict(file=p.split('/')[-1],sptype=st,num=num,**{b:mag(w,f,b) for b in FL}))
S=pd.DataFrame(rows); S=S[~S.file.str.contains('AB|ABC|_ext')]
for b in ['Kcont','Kp','Ks_N','K_N']: S['c_'+b]=S.Ks2M-S[b]
pd.set_option('display.width',200); print(S[['file','num','c_Kcont','c_Kp','c_Ks_N','c_K_N']].round(3).to_string())
# pair corrections: Delta Ks2M - Delta X = c_X(B) - c_X(A)
P=[]
for i,j in itertools.permutations(range(len(S)),2):
    A,B=S.iloc[i],S.iloc[j]
    if B.num<=A.num: continue
    P.append(dict(A=A.sptype,B=B.sptype,nA=A.num,nB=B.num,**{'corr_'+b:B['c_'+b]-A['c_'+b] for b in ['Kcont','Kp','Ks_N','K_N']}))
P=pd.DataFrame(P); P.to_csv('./plans/dK_remeasure/out/synthetic_colour_terms_pairs.csv',index=False)
S.to_csv('./plans/dK_remeasure/out/synthetic_colour_terms_stars.csv',index=False)
sel=P[(P.nA.between(17,10.5+0.01)|P.nA.between(17,18))]
for lo,hi,lo2,hi2,lab in [(17,10.0,0,0,'')]: pass
# relevant cases: primary K7-M1, secondary M1.5-M3.5
r=P[(P.nA>=17)&(P.nA<=11)]
r=P[P.nA.between(10,11)&P.nB.between(11.5,13.5)]
k7=P[(P.A=='K7')&P.nB.between(11.5,13.5)]
print('\nPrimary M0-M1, secondary M1.5-M3.5:'); print(r.round(3).to_string())
print('\nPrimary K7, secondary M1.5-M3.5:'); print(k7.round(3).to_string())
print('\nAll-pairs correction (Ks2MASS - Kcont) median, by spectral-type gap:')
P['gap']=P.nB-P.nA
print(P[P.nA<=14].groupby(pd.cut(P.gap,[0,1,2,3,4,6]))['corr_Kcont'].describe().round(3))
