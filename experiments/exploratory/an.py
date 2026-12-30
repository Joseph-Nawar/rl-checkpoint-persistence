"""bootstrap over trunks: fixed share F(t); share of fixed part visible in current score; and curve-only persistence."""
import sys,numpy as np
rng=np.random.default_rng(1)
def est(Y,V,c):
    M=Y.shape[1]; w=Y.var(1,ddof=1).mean(); b=Y.mean(1).var(ddof=1)-w/M; tot=b+w-V.mean()
    vc=c[0].var(ddof=1)-c[1].mean()
    cv=np.cov(c[0],Y.mean(1))[0,1]; vis=cv**2/(vc*tot) if vc>1e-9 else 0   # variance of outcome explained by true current score
    return b/tot,vis
for f in sys.argv[1:]:
    z=np.load(f); Y,V,c=z['Y'],z['Vn'],z['cur']; K,N,M=Y.shape; print('##',f,'trunks',N,'forks',M)
    for t in range(K):
        e=np.array(est(Y[t],V[t],c[t])); B=[]
        for _ in range(1000):
            i=rng.integers(N,size=N); B.append(est(Y[t][i],V[t][i],c[t][:,i]))
        lo,hi=np.nanpercentile(B,[2.5,97.5],0)
        r=np.corrcoef(c[t,0],c[-1,0])[0,1] if c[t,0].std()>0 else 0
        print(f"t={t}/{K} fixed {e[0]:5.2f} [{lo[0]:5.2f},{hi[0]:5.2f}]  visible-in-score {e[1]:5.2f} [{lo[1]:5.2f},{hi[1]:5.2f}]  trunk-only r2={r*r:4.2f}")
