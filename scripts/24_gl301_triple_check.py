import sys, numpy as np, io, contextlib
R="./"
src=open(R+"scripts/17_validate_apply.py").read(); src=src[:src.index("out = {}")]
exec(src)
from scipy.optimize import brentq
plx=47.06; mu=5*np.log10(plx/100)
GA,GB=9.25326,9.83746; Ks=5.815; eKs=0.026
# 1) single-star colour test
mean,sd,*_=predict_dK(GA,GB,plx)
print(f"Predicted dK from G (two single stars): {mean[0]:.3f} +- {sd[0]:.3f}")
for lab,dk in [("Mann published",0.506),("Kcont-fixed",0.544),("NIRC2 Kcont raw",0.549),("NIRC2 K' raw",0.41)]:
    print(f"  measured {lab:16s} {dk:.3f}  -> residual {dk-mean[0]:+.3f} ({(dk-mean[0])/np.hypot(sd[0],0.02):+.1f} sigma)")
# each star's G-K vs single-star locus
for dk in (0.544,):
    KA=Ks+2.5*np.log10(1+10**(-0.4*dk)); KB=KA+dk
    for n,G,K in (("A",GA,KA),("B",GB,KB)):
        x=G+mu; pred=m.f(pmed,np.array([x]))[0]; s=np.sqrt(m.s(pmed,np.array([x]))[0]**2)
        print(f"  star {n}: M_G={x:.2f} G-K obs={G-K:.3f} single-star locus={pred:.3f} (scatter {s:.3f}) resid={G-K-pred:+.3f}")
# 2) triple consistency
A5=np.array([-0.642,-0.208,-8.43e-4,7.87e-3,1.42e-4,-2.13e-4])
logM=lambda mk: sum(A5[i]*(mk-7.5)**i for i in range(6))
_g=np.linspace(4.0,11.0,2000); _lm=logM(_g); assert np.all(np.diff(_lm)<0)
def MK_of(M):
    if not (10**_lm[-1] < M < 10**_lm[0]): raise ValueError
    return np.interp(np.log10(M), _lm[::-1], _g[::-1])
_mg=np.linspace(XLO,XHI,3000); _mk=_mg-m.f(pmed,_mg)
print('locus M_G range',XLO,XHI,'monotone M_K(M_G):',np.all(np.diff(_mk)>0))
def G_of_MK(MK):
    if not (_mk[0] <= MK <= _mk[-1]): raise ValueError
    return np.interp(MK,_mk,_mg)
flux=lambda mags: -2.5*np.log10(np.sum(10**(-0.4*np.array(mags))))
P_yr=195.2/365.25; i=np.radians(27); a0=7.511; fM=0.0039; Mtot=1.604
best=[]
for mAa in np.arange(0.30,0.72,0.01):
  for mAb in np.arange(0.08,0.60,0.01):
    if mAb>mAa: continue
    for mB in np.arange(0.30,0.72,0.01):
      try:
          kAa,kAb,kB=MK_of(mAa),MK_of(mAb),MK_of(mB)
          gAa,gAb,gB=G_of_MK(kAa),G_of_MK(kAb),G_of_MK(kB)
      except ValueError: continue
      KA=flux([kAa,kAb]); GAm=flux([gAa,gAb])
      Ksys=flux([KA,kB])-mu; dK=kB-KA
      beta=1/(1+10**(0.4*(gAb-gAa))); Bf=mAb/(mAa+mAb)
      arel=((mAa+mAb)*P_yr**2)**(1/3)*plx
      a0p=arel*(Bf-beta); fMp=(mAb*np.sin(i))**3/(mAa+mAb)**2
      c=((Ksys-Ks)/0.04)**2+((dK-0.544)/0.04)**2+((GAm-mu-GA)/0.05)**2+((gB-mu-GB)/0.05)**2 \
        +((a0p-a0)/0.3)**2+((fMp-fM)/(0.25*fM))**2+((mAa+mAb+mB-Mtot)/(0.05*Mtot))**2
      best.append((c,mAa,mAb,mB,Ksys,dK,GAm-mu,a0p,fMp))
print("n finite", sum(np.isfinite(b[0]) for b in best), "of", len(best)); best=[b for b in best if np.isfinite(b[0])]; best.sort()
print("\nTriple fit (chi2, mAa, mAb, mB, Ks_pred, dK_pred, G_A pred, a0 pred mas, f(M) pred):")
for b in best[:5]: print("  "+"  ".join(f"{v:.3f}" if j else f"{v:.1f}" for j,v in enumerate(b)))
# 3) the two-star alternative (no Ab): best chi2 with mAb ~ 0
two=[b for b in best if b[2]<=0.085]; print("  best with mAb<=0.085:", f"{two[0][0]:.1f}" if two else None)
