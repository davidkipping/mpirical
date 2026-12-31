import numpy as np, pandas as pd, json, itertools
B='./plans/orbit_refits/inputs/'
def kepler(M,e):
    E=M.copy()
    for _ in range(50): E=E-(E-e*np.sin(E)-M)/(1-e*np.cos(E))
    return E
def pred(t_yr,P,T0,a,e,i,O,w):
    M=2*np.pi*(t_yr-T0)/P; E=kepler(np.mod(M,2*np.pi),e)
    nu=2*np.arctan2(np.sqrt(1+e)*np.sin(E/2),np.sqrt(1-e)*np.cos(E/2)); r=a*(1-e*np.cos(E))
    i,O,w=np.radians([i,O,w])
    x=r*(np.cos(O)*np.cos(w+nu)-np.sin(O)*np.sin(w+nu)*np.cos(i))  # north
    y=r*(np.sin(O)*np.cos(w+nu)+np.cos(O)*np.sin(w+nu)*np.cos(i))  # east
    return x,y
def mjd2yr(m): return 2000.0+(m-51544.5)/365.25
orbits={ # P yr, T0 yr, a mas, e, i, Omega, omega
 '2M0736p07':{'Kervella':(19.793,2016.0905,576.7,0.5421,19.72,106.60,30.56)},
 'Gl_473':{'Kervella':(19.51,2004.59,1063.0,0.1567,101.670,141.997,321.7)},
 'HD_239960':{'Kervella':(43.275,2014.779,2391.0,0.4003,165.71,149.29,204.70)}}
summ=pd.read_csv('./plans/orbit_refits/diagnostics/pass1/summary_pass1.csv').set_index('name')
for d,nm in [('2M0736p07','2M0736+07'),('Gl_473','Gl 473'),('HD_239960','HD 239960')]:
    g=pd.read_csv(B+d+'/ground.csv'); m=json.load(open(B+d+'/meta.json'))['mann']['elements']
    orbits[d]['Mann19']=(m['P'],mjd2yr(m['T0']),m['a'],m['e'],m['i'],m['Omega'],m['omega'])
    s=summ.loc[nm]; orbits[d]['ours']=(s.P_yr_med,mjd2yr(s.tp_mjd_med),s.a_mas_med,s.e_med,s.i_deg_med,s.Omega_deg_med,s.omega_deg_med)
    t=mjd2yr(g.epoch.values); pa=np.radians(g.pa.values)
    xo,yo=g.sep*np.cos(pa),g.sep*np.sin(pa)
    err=np.hypot(g.e_sep, g.sep*np.radians(g.e_pa)).values
    late=t>2017.5
    print('=====',nm,'N ground',len(g),' (since 2017.5:',late.sum(),')')
    for k,el in orbits[d].items():
        best=None
        for dO,dw in itertools.product([0,180],[0,180]):
            P,T0,a,e,i,O,w=el
            x,y=pred(t,P,T0,a,e,i,O+dO,w+dw)
            # allow 180-deg ambiguity per point (speckle quadrant flips)
            r1=np.hypot(x-xo,y-yo); r2=np.hypot(x+xo,y+yo); r=np.minimum(r1,r2)
            res=np.median(r)
            if best is None or res<best[0]: best=(res,dO,dw,r)
        res,dO,dw,r=best
        print(f'  {k:9s} P={el[0]:7.3f} a={el[2]:7.1f} e={el[3]:.3f}  median |O-C| all={np.median(r):7.1f} mas  since2017.5={np.median(r[late]):7.1f} mas  max={r.max():7.1f}  (dOmega={dO},domega={dw})')
print()
for d,nm,cfg in [('2M0736p07','2M0736+07',{'Kervella':(0,180),'ours':(0,180)}),('Gl_473','Gl 473',{'Kervella':(0,0),'ours':(0,0)})]:
    g=pd.read_csv(B+d+'/ground.csv'); t=mjd2yr(g.epoch.values); pa=np.radians(g.pa.values)
    xo,yo=g.sep*np.cos(pa),g.sep*np.sin(pa); err=np.hypot(g.e_sep, g.sep*np.radians(g.e_pa)).values
    out=pd.DataFrame({'yr':t.round(2),'sep':g.sep,'src':g.source.str[:22],'err':err.round(1)})
    for k,(dO,dw) in cfg.items():
        P,T0,a,e,i,O,w=orbits[d][k]; x,y=pred(t,P,T0,a,e,i,O+dO,w+dw)
        out[k+'_OC']=np.minimum(np.hypot(x-xo,y-yo),np.hypot(x+xo,y+yo)).round(1)
        out[k+'_sep']=np.hypot(x,y).round(0)
    for k in cfg: print(nm,k,'chi2/N =',round(float(np.mean((out[k+'_OC']/np.maximum(err,1))**2)),1))
    print(out.to_string())
