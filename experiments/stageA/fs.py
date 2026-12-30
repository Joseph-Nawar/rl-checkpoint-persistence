"""false 'supports' when everything IS a function of the observed curve, by number of training runs. Real PPO curves (760 per game), invented fates of rising difficulty. Returns-only features; frozen rule with fitting left out (as in the first audit)"""
import sys; from analyse import *; from joblib import Parallel,delayed
MODELS.pop('gp'); MODELS['forest']=lambda:RandomForestRegressor(60,min_samples_leaf=4,random_state=0); f=sys.argv[1]; Ftrue=float(sys.argv[2])
z=np.load(f'../v2/{f}.npz'); m=np.load(f'../audit/more_{f}.npz'); L=np.concatenate([z['Lt'],z['Lp'],m['Lt']]); X=feats(L,40,0); U=(X-X.mean(0))/(X.std(0)+1e-9); u,s,_=np.linalg.svd(U,full_matrices=False); n=len(X); PC=u[:,:4]*n**.5
def one(q,kind,NT):
    r=np.random.default_rng(q); a=r.normal(size=4)*[1,.7,.5,.3]; g={'simple':PC@a,'curved':PC@a+.7*PC[:,0]**2*r.choice([-1,1]),'complicated':np.sin(1.5*PC@a)+PC[:,0]*PC[:,1]*r.normal()}[kind]; g=(g-g.mean())/g.std(); i=r.permutation(n); T,P_=i[:NT],i[-80:]; s=(1-Ftrue+.05)**.5
    y=g[T]*Ftrue**.5+r.normal(size=NT)*s; Y=(g[P_]*Ftrue**.5)[:,None]+r.normal(size=(80,4))*s; V=np.full((80,4),.05); e={k:np.mean((cross_val_predict(MODELS[k](),X[T],y,cv=KFold(5,shuffle=True,random_state=0))-y)**2) for k in MODELS}
    k=min(e,key=e.get); p=MODELS[k]().fit(X[T],y).predict(X[P_]); F,H=FH(Y,V,p); lo=np.percentile(boot(Y,V,p,300,q)[:,1],2.5); return F,H,F>.4 and F-H<F/2 and lo>.1
for kind in ('simple','curved','complicated'):
    for NT in (120,320,640): A=np.mean(np.array(Parallel(4)(delayed(one)(q,kind,NT) for q in range(80)),float),0); print(f"{f} {kind:11s} true F={Ftrue} gap=0 | training runs {NT} | estimated gap {A[1]:.2f} | false supports {A[2]:.2f}",flush=True)
