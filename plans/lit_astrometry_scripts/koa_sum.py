import pandas as pd, numpy as np
S='scratch/'
K=pd.read_csv(S+'koa_nirc2_post2016.csv'); K=K[K.koaimtyp.astype(str).str.contains('object')]
K['night']=K.date_obs.str[:10]; K['dy']=pd.to_datetime(K.night).dt.year+(pd.to_datetime(K.night).dt.day_of_year-0.5)/365.25
sm=pd.read_csv(S+'summ_auto.csv')
out={}
for _,s in sm.iterrows():
    k=K[(K.Name==s.Name)]
    if np.isfinite(s.mann_last_epoch): k=k[k.dy>s.mann_last_epoch+0.01]
    else: k=k[k.dy>2016.9]   # Dupuy & Liu 2017 data end ~2016
    if len(k)==0: out[s.Name]=(0,0,''); continue
    g=k.groupby('night').agg(n=('koaid','size'),prog=('progid','first'),pi=('progpi','first'),f=('filter',lambda x:'/'.join(sorted(set(str(v).split(' + ')[-1] if 'Msk' in str(v) else str(v).split(' + ')[0] for v in x)))))
    out[s.Name]=(len(g),int(g.n.sum()),'; '.join(f"{d} ({r.n} fr, {r.prog}/{r.pi}, {r.f})" for d,r in g.iterrows()))
pd.DataFrame([(k,)+v for k,v in out.items()],columns=['Name','koa_nights','koa_frames','koa_detail']).to_csv(S+'koa_sum.csv',index=False)
print(pd.read_csv(S+'koa_sum.csv').query('koa_nights>0').to_string())
