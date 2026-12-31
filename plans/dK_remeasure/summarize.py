import pandas as pd, numpy as np, glob, sys, warnings
warnings.filterwarnings('ignore')
O='./plans/dK_remeasure/out/'
pd.set_option('display.width',260); pd.set_option('display.max_rows',500)
SAT=11000.
def load(fs):
    X=pd.concat([pd.read_csv(f) for f in fs]); X=X[X.status=='ok'].copy()
    meth=[c for c in ['A3','A5','A8','A12','E4','E6','E9','M'] if c in X]
    for c in meth: X['dm_'+c]=-2.5*np.log10(X[c].where(X[c]>0))
    X['setup']=X.itime.astype(str)+'s x'+X.coadds.astype(str)
    # quality cuts
    X['q']='ok'
    for k,g in X.groupby(['Name','date','lin']):
        ms=g.sep_px.median(); mp=g.peak1_per_coadd/g.itime
        bad=(abs(g.sep_px-ms)>1.5)|(mp<0.3*mp.median())
        X.loc[g.index[bad.values],'q']='lost star / wrong source'
    X.loc[(X.q=='ok')&(X.peak1_per_coadd>SAT),'q']='near saturation'
    return X,meth
if __name__=='__main__':
    X,meth=load(sys.argv[1:])
    print(X.groupby(['Name','q']).size())
    Y=X[X.q=='ok']
    g=Y.groupby(['Name','date','lin','setup'])
    t=g.agg(n=('koaid','size'),sep=('sep_px','median'),pk=('peak1_per_coadd','median'),pf=('peakfrac','median'),**{c:('dm_'+c,'median') for c in meth}).round(3)
    t['sdE6']=g['dm_E6'].std().round(3)
    print(t.to_string())
