from fate_dqn import *
w=lambda Q:np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(Q['p'])])
S,_=advance(vinit(keys(1,n=8)),2); P,_=advance(S,3); X,_=advance(fork(S,np.arange(8),1,S['k']),3); print('equal batch, original keys, identical:',bool((w(P)==w(X)).all()))
F,_=advance(fork(S,np.arange(4),2,jnp.repeat(S['k'][:4],2,0)),3); q=np.asarray(F['p']['pi'][0][0]); print('siblings sharing a key identical:',bool((q[::2]==q[1::2]).all()))
