"""reads the extra-runs check exactly as fixed in RL_FATE_AUDIT.md"""
import sys; sys.path.insert(0,'.'); from analyse import *; from joblib import Parallel,delayed
f=sys.argv[1]; z=np.load(f+'.npz'); m=np.load(f'../audit/more_{f}.npz'); L=np.concatenate([z['Lt'],m['Lt']]); y=np.concatenate([z['Yt'],m['Yt']]); Y,V=z['Y'][1],z['V'][1]
for t in (int(sys.argv[2]),):
    X,Xp=feats(L,40,t),feats(z['Lp'],40,t)
    def go(i): k,_=pick(X[i],y[i]); return k,*FH(Y,V,MODELS[k]().fit(X[i],y[i]).predict(Xp))
    for n in (120,240,480,len(y)):
        R=[go(np.arange(n))] if n==len(y) else Parallel(5)(delayed(go)(np.random.default_rng(q).permutation(len(y))[:n]) for q in range(10)); H=np.array([r[2] for r in R]); print(f,'logs' if t else 'returns',f"runs {n:4d} H={H.mean():.3f} (sd {H.std():.3f}) V={R[0][1]-H.mean():.3f}",flush=True)
    k,_=pick(X,y); p=MODELS[k]().fit(X,y).predict(Xp); F,H=FH(Y,V,p); B=boot(Y,V,p); lo=np.percentile(B[:,1],2.5); print(f"   full set: model {k} F={F:.2f} V={F-H:.2f} H={H:.2f} {ci(B[:,1])} meets criteria {F>.4 and F-H<F/2 and lo>.1}",flush=True)
