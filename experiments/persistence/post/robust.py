# POST HOC, not preregistered. usage: robust.py GAME
import sys; sys.path.insert(0,'.')
import numpy as np
from confirm import *
g=sys.argv[1]; f,q=[np.load(f'conf/{g}_{a}.npz')['Y'] for a in ('full','quarter')]
n=f.shape[1]; r=np.random.default_rng(1)
out=[]
def at(Y,m): ms=np.maximum.accumulate(Y.mean((1,2))); return np.interp(m,ms+np.arange(8)*1e-9,[sd(y) for y in Y])
# 1 bootstrap seed sensitivity
los=[]
for s in range(6):
    b=np.array([matched(f[:,i],q[:,i]) for i in np.random.default_rng(100+s).integers(n,size=(4000,n))]); los.append(np.percentile(b,2.5))
out.append(f'matched lower bound over 6 bootstrap seeds: {np.round(los,4)}  P(boot<=0)={np.mean(b<=0):.4f}')
# 2 other matching levels
top=min(f.mean((1,2)).max(),q.mean((1,2)).max()); base=f[0].mean()
for w in (.4,.6,.8,.9,1.):
    m=base+w*(top-base); e=lambda F_,Q_:(at(Q_,m)-at(F_,m))/m
    b=[e(f[:,i],q[:,i]) for i in r.integers(n,size=(1500,n))]; out.append(f'level {w:.1f} of the way ({m:.2f}): {e(f,q):.3f} [{np.percentile(b,2.5):.3f},{np.percentile(b,97.5):.3f}]')
# 3 leave one copy out
out.append('two copies only: '+str([round(matched(np.delete(f,k,2),np.delete(q,k,2)),3) for k in range(3)]))
# 4 false positive rate when the TRUE matched spread is equal, with this game's own noise
Z=np.concatenate([f,q]); T=len(Z); P=Z.mean(2); W=sum(np.cov(Z[:,:,k]-P) for k in range(3))*(1/2)*1.0
W=np.einsum('tik,sik->ts',Z-P[:,:,None],Z-P[:,:,None])/(n*2); B=np.cov(P)-W/3
ev,U=np.linalg.eigh(B); L=U*np.sqrt(np.clip(ev,0,None)); ew,Uw=np.linalg.eigh(W); Lw=Uw*np.sqrt(np.clip(ew,0,None)); mu=Z.mean((1,2))
tsd=np.sqrt((L**2).sum(1)); mm=lambda x:np.maximum.accumulate(x); m=min(mm(mu[:8])[-1],mm(mu[8:])[-1])
sf,sq=[np.interp(m,mm(x)+np.arange(8)*1e-9,s) for x,s in ((mu[:8],tsd[:8]),(mu[8:],tsd[8:]))]
c=np.ones(T); c[8:]=sf/sq
fp=[];est=[]
for s in range(300):
    X=mu[:,None,None]+((c[:,None]*L)@r.normal(size=(T,n)))[:,:,None]+np.einsum('ts,sik->tik',Lw,r.normal(size=(T,n,3)))
    a,b_=X[:8],X[8:]; est.append(matched(a,b_)); b=[matched(a[:,i],b_[:,i]) for i in r.integers(n,size=(300,n))]; fp.append(np.percentile(b,2.5)>0)
out.append(f'under equal true spread: mean estimate {np.mean(est):+.4f}, false positive rate {np.mean(fp):.3f} (nominal .025); P(estimate>=observed)={np.mean(np.array(est)>=matched(f,q)):.3f}')
# 5 time to reach matched level
tt=lambda Y:np.interp(m,mm(Y.mean((1,2)))+np.arange(8)*1e-9,G); out.append(f'updates to reach matched level: full {tt(f):.0f}, quarter {tt(q):.0f}')
# 6 'ahead by a fixed time' model: gap(t)=mean'(t)*delta -> slope = m'(320)/m'(80)
def pred(Y):
    y=Y.mean((1,2)); d=lambda t:np.polyval(np.polyder(np.polyfit(G,y,3)),t); return d(320)/d(80),((y[7]-y[5])/120)/((y[4]-y[2])/90)
for nme,Y in (('full',f),('quarter',q)): out.append(f'{nme}: observed slope {slope(Y):.2f}; "ahead in time" predicts {pred(Y)[0]:.2f} (cubic), {pred(Y)[1]:.2f} (differences)')
print('##',g,*out,sep='\n  ')
