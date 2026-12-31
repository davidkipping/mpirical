import pandas as pd, numpy as np, re, os
S='scratch/'
R='./'
X=pd.read_pickle(S+'matched.pkl')
sel=pd.read_csv(S+'sel.csv',dtype=str)
t2=pd.read_csv(S+'t2.csv'); t2['Name']=t2.Name.str.strip()
ep=pd.to_datetime(t2.Date,errors='coerce'); t2['dy']=ep.dt.year+(ep.dt.day_of_year-0.5)/365.25
t5=pd.read_csv(S+'t5.csv'); t5['Name']=t5.Name.astype(str).str.strip()
def pred(r,t):
    P=r.P; a=r.alpha; e=r.e; i=np.radians(r.i); w=np.radians(r.omega); W=np.radians(r.Omega)
    T0=2000.0+(r.T0+2400000.5-2451544.5)/365.25
    M=2*np.pi*(t-T0)/P; E=M.copy()
    for _ in range(50): E=E-(E-e*np.sin(E)-M)/(1-e*np.cos(E))
    nu=2*np.arctan2(np.sqrt(1+e)*np.sin(E/2),np.sqrt(1-e)*np.cos(E/2)); rr=a*(1-e*np.cos(E))
    x=rr*(np.cos(W)*np.cos(w+nu)-np.sin(W)*np.sin(w+nu)*np.cos(i))  # north
    y=rr*(np.sin(W)*np.cos(w+nu)+np.cos(W)*np.sin(w+nu)*np.cos(i))  # east
    return np.hypot(x,y), np.degrees(np.arctan2(y,x))%360

TOK=['A,BC','Aa,Ab','Ba,Bb','Ca,Cb','AB','BC','AC','AD','CD']
eqv={'':None,'Aa,Ab':{'Aa,Ab'},'Ba,Bb':{'Ba,Bb'},'Ca,Cb':{'Ca,Cb'},'AB':{'AB'},'BC':{'BC'}}
def labtok(l):
    for t in TOK:
        if re.search(r'(^|[\s\d])'+re.escape(t)+r'($|\s)',l): return t
    return None
# drop Mann's own and Gaia/Hipparcos within compilations
X=X[~X.reference.str.contains(':Man19|Gaia|Hipparcos|:HIP97|ESA97',regex=True)]
prio={'Tokovinin':0,'Mason':0,'Horch':0,'Vrijmoet+2022':0,'Mitrofanova':1,'Clark+2026':2,'Clark+2024':3,'Vrijmoet+2026':4}
def pr(r):
    p=next(v for k,v in prio.items() if r.source.startswith(k))
    if r.source.startswith('Mitro') and ':This work:' not in r.reference: p=5
    if r.source.startswith('Vrijmoet+2026') and r.reference.endswith('This paper'): p=0
    return p
X['prio']=X.apply(pr,axis=1)
keep=[]
summ=[]
os.makedirs(R+'data/raw/lit_astrometry',exist_ok=True)
for _,s in sel.iterrows():
    n=s.Name; g=X[X.Name==n].copy()
    tt=t2[t2.Name==n]; last=tt.dy.max() if len(tt) else np.nan; nm=len(tt)
    r5=t5[t5.Name==n]
    a=r5.alpha.iloc[0] if len(r5) else np.nan; e=r5.e.iloc[0] if len(r5) else np.nan; P=r5.P.iloc[0] if len(r5) else np.nan
    # component filter
    tgt=s.wds_comp if isinstance(s.wds_comp,str) else ''
    def okc(l):
        t=labtok(str(l))
        if t is None: return True
        if tgt=='': return t=='AB'
        return t==tgt or (tgt=='Aa,Ab' and t=='AB' and False)
    if len(g): g=g[g.label.map(okc).astype(bool).values]
    if np.isfinite(a): g=g[g.rho<=1.6*a*(1+e)]
    else:
        g=g[g.rho<=1500]
    cut=last if np.isfinite(last) else 0
    g=g[g.epoch>cut+0.004].sort_values(['prio','epoch'])
    rows=[]
    for _,r in g.iterrows():
        dup=False
        for q in rows:
            if abs(q.epoch-r.epoch)<0.004 and abs(q.rho-r.rho)<0.05*r.rho+3 and (abs((q.theta-r.theta+180)%360-180)<4) and (q['filter']==r['filter'] or r.prio>=4 or q.prio>=4 or r.prio==5):
                dup=True;break
        if not dup: rows.append(r)
    g=pd.DataFrame(rows)
    if len(g):
        g=g.sort_values('epoch')
        out=pd.DataFrame(dict(epoch=g.epoch.round(4),rho=g.rho.round(2),e_rho=g.e_rho,theta=g.theta,e_theta=g.e_theta.round(3),filter=g['filter'],reference=g.reference,source=g.source))
        if len(r5):
            rn,tn=pred(r5.iloc[0],g.epoch.values)
            X1=g.rho.values*np.cos(np.radians(g.theta.values)); Y1=g.rho.values*np.sin(np.radians(g.theta.values))
            X0=rn*np.cos(np.radians(tn)); Y0=rn*np.sin(np.radians(tn))
            oc=np.hypot(X1-X0,Y1-Y0); ocf=np.hypot(-X1-X0,-Y1-Y0)
            out['mann19_orbit_pred_rho']=rn.round(1); out['mann19_orbit_pred_theta']=tn.round(2); out['oc_mas']=oc.round(1)
            fl=np.where(ocf<oc/3,'quadrant_flip_vs_Mann19_orbit',np.where(np.minimum(oc,ocf)>0.25*rn,'large_OC_vs_Mann19_orbit',''))
            out['flag']=fl
            nflip=int((fl=='quadrant_flip_vs_Mann19_orbit').sum()); nbad=int((fl=='large_OC_vs_Mann19_orbit').sum()); medoc=float(np.median(np.minimum(oc,ocf)))
        else:
            out['flag']=''; nflip=nbad=0; medoc=np.nan
        fn=n.replace(' ','_').replace('+','p')
        out.to_csv(R+f'data/raw/lit_astrometry/{fn}.csv',index=False)
        ne=len(np.unique(np.round(g.epoch.values/0.004)))
        rng=f'{g.epoch.min():.2f}-{g.epoch.max():.2f}'
        srcs=sorted(set(g.reference.str.split(':').str[0]))
    else:
        ne=0; rng=''; srcs=[]; nflip=nbad=0; medoc=np.nan
    summ.append(dict(Name=n,WDS_ID=s.wds_id+(' '+tgt if tgt else ''),WDS_disc=s.wds_disc,mann_last_epoch=round(last,3) if np.isfinite(last) else np.nan,n_mann_epochs=nm,
        P_yr=P,mann_last_to_newest_frac_P=round((g.epoch.max()-last)/P,2) if ne and np.isfinite(P) and np.isfinite(last) else np.nan,
        n_new_measures=len(g),n_new_epochs=ne,new_epoch_range=rng,new_sources=';'.join(srcs),
        n_quadrant_flips=nflip,n_large_OC=nbad,median_OC_mas_vs_Mann19_orbit=round(medoc,1) if np.isfinite(medoc) else np.nan,wds_last=int(float(s.wds_last)),wds_nobs=int(float(s.wds_nobs))))
Sm=pd.DataFrame(summ); Sm.to_csv(S+'summ_auto.csv',index=False)
pd.set_option('display.width',250); print(Sm.to_string())
