"""pooled replication test: fixed share, and how much of the fixed part ordinary learning curves reveal."""
import sys,numpy as np
Z=[np.load(f) for f in sys.argv[1:]]; Y=np.concatenate([z['Y'] for z in Z],1); V=np.concatenate([z['Vn'] for z in Z],1); den=np.concatenate([z['den'] for z in Z],1)
K,N,M=Y.shape; DN=den.shape[0]//K; rng=np.random.default_rng(0); print('trunks',N)
def feats(t,i):
    h=den[max(0,t*DN-10):t*DN][:,i]; x=np.arange(len(h))-len(h)/2
    return np.c_[h.mean(0),h[-1],(x[:,None]*h).sum(0)/(x**2).sum(),den[:t*DN][:,i].mean(0)]
def cvcov(X,y,lam=1.):  # leave-one-out ridge prediction
    p=np.empty(len(y))
    for k in range(len(y)):
        m=np.arange(len(y))!=k; mu,s=X[m].mean(0),X[m].std(0)+1e-9; A=(X[m]-mu)/s; b=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@(y[m]-y[m].mean())); p[k]=y[m].mean()+(X[k]-mu)/s@b
    return p
for t in range(K):
    def one(i,cv=True):
        y=Y[t][i]; w=y.var(1,ddof=1).mean(); mu=y.mean(1); b=mu.var(ddof=1)-w/M; F=b/(b+w-V[t][i].mean())
        if t==0: return F,np.nan
        X=feats(t,i)
        if cv: p=cvcov(X,mu); expl=mu.var(ddof=1)-((mu-p)**2).mean()
        else:
            A=np.c_[X,np.ones(len(i))]; r=mu-A@np.linalg.lstsq(A,mu,rcond=None)[0]; expl=mu.var(ddof=1)-(r@r)/(len(i)-5)
        return F,expl/b
    a=one(np.arange(N)); ols=one(np.arange(N),False)[1]
    B=np.array([one(rng.integers(N,size=N),False) for _ in range(500)]); lo,hi=np.nanpercentile(B,[2.5,97.5],0) if t else (np.nanpercentile(B[:,0],[2.5]),np.nanpercentile(B[:,0],[97.5]))
    print(f"t={t}/{K} fixed {a[0]:5.2f} [{lo[0]:5.2f},{hi[0]:5.2f}]  share of fixed part seen in curves: loo {a[1]:5.2f}, adjusted {ols:5.2f}"+(f" [{lo[1]:5.2f},{hi[1]:5.2f}]" if t else ''))
