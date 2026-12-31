import pandas as pd, numpy as np, glob, os
S='scratch/'; R='./'
t5=pd.read_csv(S+'t5.csv'); t5['Name']=t5.Name.astype(str).str.strip()
t2=pd.read_csv(S+'t2.csv'); t2['Name']=t2.Name.str.strip()
ep=pd.to_datetime(t2.Date,errors='coerce'); t2['dy']=ep.dt.year+(ep.dt.day_of_year-0.5)/365.25
def pred(r,t):
    P=r.P; a=r.alpha; e=r.e; i=np.radians(r.i); w=np.radians(r.omega); W=np.radians(r.Omega)
    T0=2000.0+(r.T0+2400000.5-2451544.5)/365.25
    M=2*np.pi*(t-T0)/P; E=M.copy()
    for _ in range(50): E=E-(E-e*np.sin(E)-M)/(1-e*np.cos(E))
    nu=2*np.arctan2(np.sqrt(1+e)*np.sin(E/2),np.sqrt(1-e)*np.cos(E/2)); rr=a*(1-e*np.cos(E))
    x=rr*(np.cos(W)*np.cos(w+nu)-np.sin(W)*np.sin(w+nu)*np.cos(i))  # north
    y=rr*(np.sin(W)*np.cos(w+nu)+np.cos(W)*np.sin(w+nu)*np.cos(i))  # east
    return np.hypot(x,y), np.degrees(np.arctan2(y,x))%360
res=[]
for _,r in t5.dropna(subset=['P']).iterrows():
    n=r.Name; m=t2[t2.Name==n]
    rm,tm=pred(r,m.dy.values); dm=np.hypot(m.rho*np.sin(np.radians(m.theta))-rm*np.sin(np.radians(tm)), m.rho*np.cos(np.radians(m.theta))-rm*np.cos(np.radians(tm)))
    fn=R+'data/raw/lit_astrometry/'+n.replace(' ','_').replace('+','p')+'.csv'
    if os.path.exists(fn):
        x=pd.read_csv(fn); rn,tn=pred(r,x.epoch.values)
        dx=x.rho*np.sin(np.radians(x.theta))-rn*np.sin(np.radians(tn)); dy=x.rho*np.cos(np.radians(x.theta))-rn*np.cos(np.radians(tn))
        dn=np.hypot(dx,dy)
        # flip check (quadrant ambiguity)
        dflip=np.hypot(-x.rho*np.sin(np.radians(x.theta))-rn*np.sin(np.radians(tn)),-x.rho*np.cos(np.radians(x.theta))-rn*np.cos(np.radians(tn)))
        res.append(dict(Name=n,P=r.P,a=r.alpha,med_OC_mann=np.median(dm),med_OC_new=np.median(dn),max_OC_new=dn.max(),n_flip=int((dflip<dn/3).sum()),n_new=len(x),frac_rho_new=np.median(dn/rn)))
        if n in ['Gl 667','Gl 22','Gl 473','Gl 661']: print(n,'\n',pd.DataFrame(dict(ep=x.epoch,rho=x.rho,th=x.theta,prho=rn.round(0),pth=tn.round(1),oc=dn.round(1),src=x.source)).to_string())
    else:
        res.append(dict(Name=n,P=r.P,a=r.alpha,med_OC_mann=np.median(dm)))
pd.set_option('display.width',200); print(pd.DataFrame(res).round(2).to_string())
