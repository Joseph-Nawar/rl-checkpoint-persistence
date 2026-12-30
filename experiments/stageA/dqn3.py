"""DQN stage library. Training code is fate_dqn.py unchanged. New: scoring with the 2% training exploration AND greedily, share of games at the step cap, and copying that refreshes simulator keys."""
import fate_dqn as _f; from fate_dqn import *
def evl2(p,k,eps):
    a,b=jax.random.split(k); o,e=jax.vmap(reset)(jax.random.split(a,EV))
    def bd(c):
        o,e,al,R,k,t=c; k,x,y,u=jax.random.split(k,4); q=net(p,o).argmax(-1); ac=jnp.where(jax.random.uniform(x,(EV,))<eps,jax.random.randint(u,(EV,),0,nA),q)
        o,e,r,d=jax.vmap(step)(jax.random.split(y,EV),e,ac); return o,e,al*(1-d),R+al*r,k,t+1
    c=jax.lax.while_loop(lambda c:(c[2].sum()>0)&(c[5]<CAP),bd,(o,e,jnp.ones(EV),jnp.zeros(EV),b,0)); R=c[3]; return R.mean(),R.var(ddof=1)/EV,c[2].mean()
_e2=jax.jit(jax.vmap(evl2,(0,0,None)))
def score(S,key,eps=.02): return [np.asarray(x) for x in _e2(S['p']['pi'],key,eps)]      # mean, variance of mean, share at cap
def haskey(es): return hasattr(es,'key')
def copies(snap,ix,akeys,ekeys):      # snap: numpy tree; returns states with fresh agent keys and fresh simulator keys
    F=jax.tree.map(lambda x:jnp.asarray(x[ix]),snap); F['k']=akeys
    if haskey(F['es']):
        nk=jax.vmap(lambda k:jax.random.split(k,DE))(ekeys); import dataclasses; F['es']=dataclasses.replace(F['es'],key=nk); a=np.asarray(nk).reshape(-1,nk.shape[-1]); assert len(np.unique(a,axis=0))==len(a),'shared simulator keys'
    assert len(np.unique(np.asarray(akeys),axis=0))==len(akeys); return F
