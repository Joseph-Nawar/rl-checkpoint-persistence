import sys,os,warnings; warnings.filterwarnings('ignore'); os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
from sklearn.linear_model import RidgeCV; from sklearn.neighbors import KNeighborsRegressor; from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor as GP; from sklearn.gaussian_process.kernels import RBF,WhiteKernel,ConstantKernel as Ck
from sklearn.pipeline import make_pipeline as P; from sklearn.preprocessing import StandardScaler as Z; from sklearn.dummy import DummyRegressor; from sklearn.model_selection import RepeatedKFold,cross_val_predict,KFold
MODELS={'mean':lambda:DummyRegressor(),'ridge':lambda:P(Z(),RidgeCV(np.logspace(-1,4,16))),'knn':lambda:P(Z(),KNeighborsRegressor(12)),'forest':lambda:RandomForestRegressor(200,min_samples_leaf=4,random_state=0,n_jobs=2),
 'boost':lambda:GradientBoostingRegressor(n_estimators=80,max_depth=2,learning_rate=.05,subsample=.7,random_state=0),'gp':lambda:P(Z(),GP(Ck(1.)*RBF(5.,(.5,1e3))+WhiteKernel(1.),normalize_y=True,random_state=0))}
def feats(L,t,tele):            # L runs x updates x channels; t updates observed
    out=[]
    for c in (range(L.shape[2]) if tele else [0]):
        x=np.nan_to_num(L[:,:t,c]); nb=10 if c==0 else 4; w=x[:,-10:]; g=np.arange(10)-4.5
        out+=[np.stack([b.mean(1) for b in np.array_split(x,nb,1)],1),w@g[:,None]/(g@g),x[:,-1:]]+([x.max(1,keepdims=True),x.mean(1,keepdims=True)] if c==0 else [])
    return np.concatenate(out,1)
def pick(X,y):
    e={}
    for k,m in MODELS.items(): e[k]=np.mean([np.mean((cross_val_predict(m(),X,y,cv=KFold(5,shuffle=True,random_state=r))-y)**2) for r in range(3)])
    return min(e,key=e.get),e
def FH(Y,V,p):                   # unbiased components; H from squared error about parents' true means
    M=Y.shape[1]; w=Y.var(1,ddof=1).mean(); mu=Y.mean(1); b=mu.var(ddof=1)-w/M; tot=b+w-V.mean(); return b/tot,(((mu-p)**2).mean()-w/M)/tot
def boot(Y,V,p,n=4000,seed=0):
    r=np.random.default_rng(seed); N=len(p); B=[]
    for _ in range(n): i=r.integers(N,size=N); B.append(FH(Y[i],V[i],p[i]))
    B=np.array(B); return B
ci=lambda x:'[%5.2f,%5.2f]'%tuple(np.percentile(x,[2.5,97.5]))
def task(z,name,say=True):
    res={}
    for i,t in ((1,40),(0,20)):
        for tele in (0,1):
            Xt,Xp=feats(z['Lt'],t,tele),feats(z['Lp'],t,tele); k,e=pick(Xt,z['Yt']); p=MODELS[k]().fit(Xt,z['Yt']).predict(Xp)
            F,H=FH(z['Y'][i],z['V'][i],p); B=boot(z['Y'][i],z['V'][i],p); lo=np.percentile(B[:,1],2.5); res[t,tele]=(F,H,lo)
            if say: print(f"{name:9s} t={'1/3' if t==40 else '1/6'} {'all logs ' if tele else 'returns  '} F={F:5.2f} {ci(B[:,0])}  V={F-H:5.2f} {ci(B[:,0]-B[:,1])}  H={H:5.2f} {ci(B[:,1])}  model={k:6s} cvR2={1-e[k]/e['mean']:5.2f}"+(f"  SUPPORTS={F>.4 and F-H<F/2 and lo>.10}" if t==40 and not tele else ''))
    return res
if __name__=='__main__':
    for f in sys.argv[1:]: z=np.load(f); print(f"## {f}: parents {z['Y'].shape[1]}, final mean {z['Yp'].mean():.2f} sd {z['Yp'].std(ddof=1):.2f}, eval se {z['V'].mean()**.5:.2f}, total sd from copies {z['Y'][1].std():.2f}"); task(z,f[:-4])
