"""full pipeline on REAL curves with invented fates: g(curve) visible part + hidden part. How often does the frozen rule falsely support when hidden=0? How good is coverage?"""
import sys; sys.path.insert(0,'.'); from analyse import *; from joblib import Parallel,delayed
MODELS.pop('gp'); MODELS['forest']=lambda:RandomForestRegressor(60,min_samples_leaf=4,random_state=0)
f,kind,fv,fh=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]); z=np.load(f+'.npz'); L=np.concatenate([z['Lt'],z['Lp']]); X=feats(L,40,0); U=(X-X.mean(0))/(X.std(0)+1e-9); u,s,_=np.linalg.svd(U-U.mean(0),full_matrices=False); PC=u[:,:4]*len(U)**.5
ew=z['V'][1].mean()/(z['Y'][1].mean(1).var())
def one(q):
    r=np.random.default_rng(q); a=r.normal(size=4)*[1,.7,.5,.3]; g=PC@a if kind=='linear' else np.sin(1.5*PC@a)+PC[:,0]*PC[:,1]*r.normal(); g=(g-g.mean())/g.std(); i=r.permutation(160); T,Pa=i[:120],i[120:]
    m=g*fv**.5+r.normal(size=160)*fh**.5; s=(1-fv-fh)**.5; ev=.05; Yt=m[T]+r.normal(size=120)*(s*s+ev)**.5; Y=m[Pa][:,None]+r.normal(size=(40,5))*(s*s+ev)**.5; V=np.full((40,5),ev)
    def go(j): k=min(MODELS,key=lambda k:np.mean((cross_val_predict(MODELS[k](),X[T][j],Yt[j],cv=KFold(5,shuffle=True,random_state=0))-Yt[j])**2)); return MODELS[k]().fit(X[T][j],Yt[j]).predict(X[Pa])
    p=go(np.arange(120)); F,H=FH(Y,V,p); B=boot(Y,V,p,500,q); h=np.array([FH(Y,V,go(r.permutation(120)[:60]))[1] for _ in range(8)]); d=r.normal(size=500)*h.std(ddof=1); lo,hi=np.percentile(B[:,1],[2.5,97.5]); l2,h2=np.percentile(B[:,1]+d,[2.5,97.5]); l3,h3=np.percentile(B[:,0],[2.5,97.5])
    return F,H,lo<=fh<=hi,l2<=fh<=h2,l3<=fv+fh<=h3,F>.4 and F-H<F/2 and lo>.1,F>.4 and F-H<F/2 and l2>.1
A=np.mean(np.array(Parallel(5)(delayed(one)(q) for q in range(100)),float),0); print(f"{f:9s} {kind:7s} true F={fv+fh:.2f} H={fh:.2f} | est F={A[0]:.2f} H={A[1]:.2f} | covers truth: H frozen {A[2]:.2f}, H with fitting {A[3]:.2f}, F {A[4]:.2f} | rule supports: frozen {A[5]:.2f}, with fitting {A[6]:.2f}",flush=True)
