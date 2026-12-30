"""state preservation: (a) copy with the ORIGINAL key reproduces the parent exactly; (b) fresh keys diverge; (c) every state entry is copied unchanged except the key."""
from fate import *
S0=vinit(keys(1,n=4)); S,_=advance(S0,2); ix=np.array([0,1,2,3]); same=fork(S,ix,2,jnp.repeat(S['k'],2,0)); new=fork(S,ix,2,keys(9,n=8))
A=jax.tree.leaves({k:v for k,v in new.items() if k!='k'}); B=jax.tree.leaves({k:v for k,v in S.items() if k!='k'}); print('c copied exactly:',all(bool((a[::2]==b).all()&(a[1::2]==b).all()) for a,b in zip(A,B)),'| distinct keys:',len({tuple(np.asarray(k).ravel()) for k in new['k']}))
P,_=advance(S,2); X,_=advance(same,2); Y,_=advance(new,2); w=lambda Q:np.asarray(Q['p']['pi'][0][0])
print('a same key identical:',bool((w(X)[::2]==w(P)).all() and (w(X)[1::2]==w(P)).all()),'max diff',float(np.abs(w(X)[::2]-w(P)).max())); print('b fresh keys: siblings differ by',float(np.abs(w(Y)[::2]-w(Y)[1::2]).mean()),'vs parents',float(np.abs(w(Y)[::2]-w(Y)[::2][::-1]).mean()))
print('clock/adam kept:',np.asarray(new['t'])[:3],np.asarray(S['t'])[:2])
