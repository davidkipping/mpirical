"""Mass ratio implied by the Mann+2019 n=5 M_K-mass relation for different Delta Ks, vs Gaia DR4 mass ratio."""
import numpy as np, pandas as pd
R='./'
a=[-0.642,-0.208,-8.43e-4,7.87e-3,1.42e-4,-2.13e-4]
M=lambda mk: 10**sum(c*(mk-7.5)**i for i,c in enumerate(a))
rev=pd.read_csv(R+'data/curated/mann19_revised_dr4.csv').set_index('Name')
F=pd.read_csv(R+'data/curated/dK_remeasured_outliers.csv')
F=F[F.band.isin(['Kcont','K'])].set_index('Name')
G=pd.read_csv(R+'data/curated/mann19_dG_vs_dK_test.csv').set_index('Name')
rows=[]
for n in F.index:
    r=rev.loc[n]; plx=r.plx_new if np.isfinite(r.plx_new) else r.plx
    MK=r.Kmag+5*np.log10(plx/100)
    def q(dk):
        A=MK+2.5*np.log10(1+10**(-0.4*dk)); return M(A+dk)/M(A)
    for lab,dk,e in [('Mann',r.DeltaK,r.e_DeltaK),('new_MannLine',F.loc[n,'dKs_mann_corr'],F.loc[n,'e_dKs']),('new_IRTF',F.loc[n,'dKs_irtf'],F.loc[n,'e_dKs']),('G_pred',G.loc[n,'dK_pred'],G.loc[n,'dK_pred_err'])]:
        qq=q(dk); eq=abs(q(dk+e)-q(dk-e))/2
        sig=np.hypot(eq,np.hypot(0.02,0.02)*qq)  # +2% relation scatter on each mass
        rows.append(dict(Name=n,dK_source=lab,dK=dk,q_from_dK=qq,e_q=sig,q_DR4=r.dr4_q,e_qDR4=r.dr4_e_q,pull=(qq-r.dr4_q)/np.hypot(sig,r.dr4_e_q)))
o=pd.DataFrame(rows); print(o.round(3).to_string()); o.to_csv(R+'plans/dK_remeasure/out/q_check.csv',index=False)
