from fate_dqn import *
# short DQN Snake runs: same trained network scored greedily and with the 2% exploration used in training
S,l=advance(vinit(keys(901,n=8)),3)
def ev2(p,k,eps):
    a,b=jax.random.split(k); o,e=jax.vmap(reset)(jax.random.split(a,EV))
    def bd(c):
        o,e,al,R,k,t=c; k,x,y,u=jax.random.split(k,4); q=net(p,o).argmax(-1); ac=jnp.where(jax.random.uniform(x,(EV,))<eps,jax.random.randint(u,(EV,),0,nA),q); o,e,r,d=jax.vmap(step)(jax.random.split(y,EV),e,ac); return o,e,al*(1-d),R+al*r,k,t+1
    c=jax.lax.while_loop(lambda c:(c[2].sum()>0)&(c[5]<CAP),bd,(o,e,jnp.ones(EV),jnp.zeros(EV),b,0)); return c[3].mean(),c[2].mean()
for eps in (0.,.02,.05): y,u=jax.vmap(lambda p,k:ev2(p,k,eps))(S['p']['pi'],keys(902,n=8)); print('exploration',eps,'score',np.asarray(y).mean().round(2),'games still looping at the step cap',np.asarray(u).mean().round(2),flush=True)
print('training return',l[:,-3:,0].mean().round(2))
