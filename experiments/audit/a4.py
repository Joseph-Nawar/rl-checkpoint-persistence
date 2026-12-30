import sys; sys.path.insert(0,'.'); from analyse import *
r=np.random.default_rng(0)
# 1. swap regression: each run appears twice (as i and as j) -> node bootstrap/jackknife instead of row bootstrap
for f in ('breakout','seaquest'):
    s=np.load('sw_'+f+'.npz'); Y=np.load(f+'.npz')['Y'][1]; mu=Y.mean(1); w=Y.var(1,ddof=1).mean()/5; m=mu.mean()+(1-w/mu.var(ddof=1))*(mu-mu.mean())
    for k in ('actor weights','actor weights+Adam','critic weights+Adam'):
        y,j=s[k].mean(0),s[k+'|j']; fit=lambda q:np.linalg.lstsq(np.c_[m[q],m[j[q]],np.ones(len(q))],y[q],rcond=None)[0][:2]; a=np.arange(40); c=fit(a); J=np.array([fit(a[(a!=n)&(j!=n)]) for n in range(40)]); se=((J-J.mean(0))**2).sum(0)**.5*(39/40)**.5; print(f"swap {f:9s} {k:20s} part {c[0]:.2f}+-{1.96*se[0]:.2f} rest {c[1]:.2f}+-{1.96*se[1]:.2f}")
# 2. persistence: exact-style check of interval coverage at N=24, M=4 with observed components
def st(Y,V): M=Y.shape[1]; w=Y.var(1,ddof=1).mean(); b=Y.mean(1).var(ddof=1)-w/M; return b/(b+w-V)
for F in (.28,.46,.74,.92):
    c=0
    for _ in range(400):
        Y=(r.normal(size=(24,1))*F**.5+r.normal(size=(24,4))*(1-F+.05)**.5); B=[st(Y[i],.05) for i in r.integers(24,size=(300,24))]; lo,hi=np.percentile(B,[2.5,97.5]); c+=lo<=F<=hi
    print('persistence design, true F',F,'95% interval covers',c/400)
# 3. is DQN's evaluation gap due to greedy play?
for f in ('dq_snake','dq_breakout'):
    z=np.load(f+'.npz'); print(f,'training return, last 5 updates',z['Lt'][:,-5:,0].mean().round(2),'by sixth of training',z['Lt'][:,19::20,0].mean(0).round(2),'greedy evaluation',z['Yt'].mean().round(2))
