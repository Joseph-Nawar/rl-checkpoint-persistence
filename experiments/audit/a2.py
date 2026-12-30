"""predictor-fitting uncertainty: half-sample (delete-60) jackknife over the 120 training runs, reselecting and refitting the model each time.
for delete-half, spread across halves estimates the training-sample sd at the full size. Combined with the parent bootstrap by adding independent deviations."""
import sys; sys.path.insert(0,'.'); from analyse import *
from joblib import Parallel,delayed
f=sys.argv[1]; z=np.load(f+'.npz'); tele=int(sys.argv[2]); Xt,Xp=feats(z['Lt'],40,tele),feats(z['Lp'],40,tele); Y,V=z['Y'][1],z['V'][1]; y=z['Yt']
k,e=pick(Xt,y); p=MODELS[k]().fit(Xt,y).predict(Xp); F,H=FH(Y,V,p); B=boot(Y,V,p)
def one(s):
    i=np.random.default_rng(s).permutation(120)[:60]; k,_=pick(Xt[i],y[i]); q=MODELS[k]().fit(Xt[i],y[i]).predict(Xp); return (k,*FH(Y,V,q))
R=Parallel(5)(delayed(one)(s) for s in range(60)); h=np.array([r[2] for r in R]); ks=[r[0] for r in R]
r=np.random.default_rng(0); d=r.choice(h-h.mean(),4000); Hc=B[:,1]+d; Vc=B[:,0]-Hc; ok=(B[:,0]>.4)&(Vc<B[:,0]/2); lo=np.percentile(Hc,2.5)
c=np.array([FH(Y,V,MODELS[m]().fit(Xt,y).predict(Xp)) for m in MODELS]); print(f"{f:11s} {'logs' if tele else 'returns'} F={F:.2f} H={H:.2f} parents only {ci(B[:,1])} | fitting sd {h.std(ddof=1):.3f} vs parent sd {B[:,1].std():.3f} | both {ci(Hc)} V {ci(Vc)} | lower>0.10 {lo>.1} | F>.4 & V<F/2 holds in {(( B[:,0]>.4)&(B[:,0]-B[:,1]<B[:,0]/2)).mean():.2f} / with fitting {ok.mean():.2f} | H by model "+' '.join(f"{m}:{x[1]:.2f}" for m,x in zip(MODELS,c))+f" | half-sample picks { {q:ks.count(q) for q in set(ks)} }")
