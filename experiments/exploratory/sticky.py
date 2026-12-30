"""PPO with exact state snapshots and forks. usage: ppo.py ENV N_TRUNK N_FORK K CHUNK_UPDATES OUT [LR] [ENT] [SEED]"""
import sys,time,functools as ft,numpy as np,jax,jax.numpy as jnp,gymnax
name,N,M,K,C,out=sys.argv[1],*map(int,sys.argv[2:6]),sys.argv[6]
LR=float(sys.argv[7]) if len(sys.argv)>7 else 2.5e-3
ENT=float(sys.argv[8]) if len(sys.argv)>8 else 0.01
SEED=int(sys.argv[9]) if len(sys.argv)>9 else 0
NE,NS,EP,MB,G,L,CL=64,128,4,8,0.99,0.95,0.2
env0,P=gymnax.make(name)
class Sticky:
    num_actions=env0.num_actions
    def reset(self,k,P): o,s=env0.reset(k,P); return o,(s,jnp.zeros((),jnp.int32))
    def step(self,k,s,a,P):
        k,q=jax.random.split(k); a=jnp.where(jax.random.uniform(q)<.1,s[1],a).astype(jnp.int32)
        r=env0.step(k,s[0],a,P); return (r[0],(r[1],a),r[2],r[3])
env=Sticky()
nA=env.num_actions; H=64
k0=jax.random.PRNGKey(0); o0,_=env.reset(k0,P); D=int(np.prod(o0.shape))
def orth(k,s,g): return g*jax.nn.initializers.orthogonal()(k,s)
def init_net(k,o,g):
    a,b,c=jax.random.split(k,3); r=2**.5
    return [(orth(a,(D,H),r),jnp.zeros(H)),(orth(b,(H,H),r),jnp.zeros(H)),(orth(c,(H,o),g),jnp.zeros(o))]
def net(p,x):
    x=x.reshape(x.shape[:-len(o0.shape)]+(D,)).astype(jnp.float32)
    for W,b in p[:-1]: x=jnp.tanh(x@W+b)
    return x@p[-1][0]+p[-1][1]
def init(k):
    a,b,c,d=jax.random.split(k,4)
    p=dict(pi=init_net(a,nA,.01),v=init_net(b,1,1.)); z=jax.tree.map(jnp.zeros_like,p)
    obs,es=jax.vmap(env.reset,(0,None))(jax.random.split(c,NE),P)
    return dict(p=p,m=z,n=z,t=jnp.zeros(()),obs=obs,es=es,k=d)
def loss(p,b):
    lp=jax.nn.log_softmax(net(p['pi'],b['o'])); l=jnp.take_along_axis(lp,b['a'][:,None],1)[:,0]
    r=jnp.exp(l-b['l']); A=(b['A']-b['A'].mean())/(b['A'].std()+1e-8)
    v=net(p['v'],b['o'])[:,0]
    return -jnp.minimum(r*A,jnp.clip(r,1-CL,1+CL)*A).mean()+.5*((v-b['R'])**2).mean()-ENT*(-(jnp.exp(lp)*lp).sum(-1).mean())
def adam(s,g):
    n=jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(g))); g=jax.tree.map(lambda x:x*jnp.minimum(1,.5/(n+1e-6)),g)
    t=s['t']+1; m=jax.tree.map(lambda a,b:.9*a+.1*b,s['m'],g); v=jax.tree.map(lambda a,b:.999*a+.001*b*b,s['n'],g)
    lr=LR*jnp.maximum(1-(t-1)/(K*C*EP*MB),0); p=jax.tree.map(lambda p,a,b:p-lr*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-5),s['p'],m,v)
    return {**s,'p':p,'m':m,'n':v,'t':t}
def update(s,_):
    def st(c,_):
        obs,es,k=c; k,a,b=jax.random.split(k,3); lg=net(s['p']['pi'],obs); v=net(s['p']['v'],obs)[:,0]
        ac=jax.random.categorical(a,lg); l=jnp.take_along_axis(jax.nn.log_softmax(lg),ac[:,None],1)[:,0]
        r=jax.vmap(env.step,(0,0,0,None))(jax.random.split(b,NE),es,ac,P); o2,e2,rw,dn=r[0],r[1],r[2],r[3]
        return (o2,e2,k),dict(o=obs,a=ac,l=l,v=v,r=rw,d=dn.astype(jnp.float32))
    (obs,es,k),T=jax.lax.scan(st,(s['obs'],s['es'],s['k']),None,NS)
    lv=net(s['p']['v'],obs)[:,0]
    def gae(c,x):
        a,nv=c; d=x['r']+G*nv*(1-x['d'])-x['v']; a=d+G*L*(1-x['d'])*a; return (a,x['v']),a
    _,A=jax.lax.scan(gae,(jnp.zeros(NE),lv),T,reverse=True)
    B=dict(o=T['o'],a=T['a'],l=T['l'],A=A,R=A+T['v']); B=jax.tree.map(lambda x:x.reshape((NE*NS,)+x.shape[2:]),B)
    s={**s,'obs':obs,'es':es}
    def ep(s,k):
        ix=jax.random.permutation(k,NE*NS).reshape(MB,-1)
        return jax.lax.scan(lambda s,i:(adam(s,jax.grad(loss)(s['p'],jax.tree.map(lambda x:x[i],B))),None),s,ix)[0],None
    k,kk=jax.random.split(k); s,_=jax.lax.scan(ep,{**s,'k':k},jax.random.split(kk,EP)); return s,None
EV,ES=32,int(min(P.max_steps_in_episode,500))
def evl(p,k):
    a,b=jax.random.split(k); o,e=jax.vmap(env.reset,(0,None))(jax.random.split(a,EV),P)
    def st(c,k):
        o,e,al,R=c; x,y=jax.random.split(k); ac=jax.random.categorical(x,net(p,o))
        r=jax.vmap(env.step,(0,0,0,None))(jax.random.split(y,EV),e,ac,P)
        return (r[0],r[1],al*(1-r[3]),R+al*r[2]),None
    (_,_,_,R),_=jax.lax.scan(st,(o,e,jnp.ones(EV),jnp.zeros(EV)),jax.random.split(b,ES)); return R.mean(),R.var()/EV
adv=jax.jit(jax.vmap(lambda s:jax.lax.scan(update,s,None,C)[0])); ev=jax.jit(jax.vmap(evl)); DN=10; advs=jax.jit(jax.vmap(lambda s:jax.lax.scan(update,s,None,C//DN)[0])); den=[]
ks=lambda i,n:jax.random.split(jax.random.fold_in(jax.random.PRNGKey(SEED+1),i),n)
t0=time.time(); S=jax.vmap(init)(ks(1,N)); snap=[S]; cur=[ev(S['p']['pi'],ks(2,N))]
for i in range(K):
  for q in range(DN): S=advs(S); den.append(np.asarray(ev(S['p']['pi'],ks(5000+i*DN+q,N))[0]))
  snap.append(S); cur.append(ev(S['p']['pi'],ks(3+i,N)))
cur=np.array([[np.asarray(a) for a in c] for c in cur]); print(name,'trunks',round(time.time()-t0,1),'s; final sorted',np.sort(cur[-1,0]).round(1),flush=True)
Y=np.full((K,N,M),np.nan); Vn=Y.copy()
if M:
  for t in [int(q) for q in __import__('os').environ['FT'].split(',')]:
    F=jax.tree.map(lambda x:jnp.repeat(x,M,0),snap[t]); F['k']=ks(100+t,N*M)
    for i in range(K-t): F=adv(F)
    y,v=ev(F['p']['pi'],ks(200+t,N*M)); Y[t]=np.asarray(y).reshape(N,M); Vn[t]=np.asarray(v).reshape(N,M)
  
  for t in [int(q) for q in __import__('os').environ['FT'].split(',')]:
    w=Y[t].var(1,ddof=1).mean(); b=Y[t].mean(1).var(ddof=1)-w/M; e=Vn[t].mean()
    r=np.corrcoef(cur[t,0],Y[t].mean(1))[0,1]**2 if cur[t,0].std()>0 else 0
    print(f"t={t}/{K} between={b:9.2f} within={w:9.2f} evalnoise={e:7.2f} fixed={b/(b+w-e):6.2f} r2_score={r:5.2f}",flush=True)
np.savez(out,Y=Y,Vn=Vn,cur=cur,den=np.array(den))
print('done',round(time.time()-t0,1))
