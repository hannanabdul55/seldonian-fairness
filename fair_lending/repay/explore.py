"""Exploration after the seal was opened: a signal that may not reward a worse application.   python explore.py DIR"""
import sys
from choose import *
B=sys.argv[1]+'/';cfg=json.load(open(B+'settings.json'))
o=pd.concat([pd.read_parquet(B+'open.parquet'),pd.read_parquet(B+'sealed_inputs.parquet').join(pd.read_parquet(B+'sealed_labels.parquet'))])
x,y,g,w=o[FEATURES],o.y.to_numpy(),o.g.to_numpy(),o.w.to_numpy()
def one(a,b):
    X,Z=x.iloc[a],x.iloc[b];pB,pW=[np.average(g[a]==k,weights=w[a]) for k in(1,0)]
    t=(g[a]==1)/pB-(g[a]==0)/pW
    m=lgb.LGBMRegressor(num_leaves=8,n_estimators=300,learning_rate=.03,min_child_samples=100,subsample=.7,subsample_freq=1,colsample_bytree=.6,reg_lambda=10,monotone_constraints=[-v for v in MONO],n_jobs=1,verbose=-1).fit(X,t,sample_weight=w[a])
    q=boost(cfg['risk']['leaves'],cfg['risk']['rounds'],MONO).fit(X,y[a],sample_weight=w[a])
    return fit_risk(X,y[a],w[a],cfg['risk'])(Z),q.predict_proba(Z)[:,1],m.predict(Z)
fo=folds(y*10+g);P,Q,R=[np.empty(len(y)) for _ in range(3)]
for (a,b),v in zip(fo,Parallel(4)(delayed(one)(a,b) for a,b in fo)):P[b],Q[b],R[b]=v
kS=keep(-P,w,.9);c=o.score_min.to_numpy()+np.random.default_rng(0).random(len(o))*.5;kC=keep(c,w,.9)
for m in(0,.002,.004,.006,.008,.012,.016,.02,.03):
    k=keep(-Q+m*R,w,.9);a,b=measure(kS,k,y,g,w),measure(kC,k,y,g,w);print('m %.3f gap %.1f: against S cut %.0f%% defaults %.3f; against score only cut %.0f%% defaults %.3f'%(m,100*a[1],100*a[2],a[3],100*b[2],b[3]))
