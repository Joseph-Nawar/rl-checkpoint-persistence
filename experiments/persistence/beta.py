"""between-parent covariance across times uses DIFFERENT copies at the two times, so copy and evaluation noise cancel"""
import numpy as np
def bvar(Y): M=Y.shape[1]; return Y.mean(1).var(ddof=1)-Y.var(1,ddof=1).mean()/M
def bcov(A,B):
    M=A.shape[1]; a,b=A-A.mean(),B-B.mean(); w=((A-A.mean(1,keepdims=True))*(B-B.mean(1,keepdims=True))).sum(1).mean()/(M-1); return np.cov(A.mean(1),B.mean(1))[0,1]-w/M
if __name__=='__main__':
    r=np.random.default_rng(0)
    for n in ('breakout_const','breakout_low','seaquest_const','lava_const','breakout_decay'):
        Y=np.load(f'../v2/pe_{n}.npz')['Y']; f=lambda i:(bcov(Y[0][i],Y[2][i])/bvar(Y[0][i]),bcov(Y[0][i],Y[2][i])/bvar(Y[0][i])*Y[0][i].mean()/Y[2][i].mean(),max(bvar(Y[2][i]),0)**.5)
        B=np.array([f(r.integers(24,size=24)) for _ in range(3000)]); q=np.percentile(B,[2.5,97.5],0); v=f(np.arange(24)); print(n,' | '.join(f"{a} {x:.2f} [{l:.2f},{h:.2f}]" for a,x,l,h in zip(('slope','proportional slope','sd 3x'),v,*q)),'mean',Y.mean((1,2)).round(2),'within sd',[round(Y[h].var(1,ddof=1).mean()**.5,2) for h in range(3)])
