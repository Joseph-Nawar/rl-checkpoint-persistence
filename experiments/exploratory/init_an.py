import numpy as np
rng=np.random.default_rng(0); L=lambda p,k:np.concatenate([np.load(f'{p}_{s}.npz')[k] for s in (500,600)],1)
Yi,Vi=L('init','Y')[0],L('init','Vn')[0]; Y,V=L('k_Breakout-MinAtar','Y'),L('k_Breakout-MinAtar','Vn')
def F(y,v): w=y.var(1,ddof=1).mean(); b=y.mean(1).var(ddof=1)-w/y.shape[1]; return b/(b+w-v.mean())
A=[(Yi,Vi),(Y[1],V[1]),(Y[2],V[2])]; B=[]
for _ in range(4000):
    i=rng.integers(24,size=24); B.append([F(y[i],v[i]) for y,v in A])
B=np.array(B); 
for n,(y,v),b in zip('t=0 t=1 t=2'.split(),A,B.T): print(n,'fixed %.2f [%.2f,%.2f]'%(F(y,v),*np.percentile(b,[2.5,97.5])))
print('P(t0 share > half of t1 share)=%.2f'%np.mean(B[:,0]>.5*B[:,1]),' t1-t0 diff CI',np.percentile(B[:,1]-B[:,0],[2.5,97.5]).round(2))
print('init fate vs t=1 fate r=%.2f, vs t=2 fate r=%.2f'%(np.corrcoef(Yi.mean(1),Y[1].mean(1))[0,1],np.corrcoef(Yi.mean(1),Y[2].mean(1))[0,1]))
