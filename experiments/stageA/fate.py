"""PPO with exact state copies. Library: import after setting env vars TASK, UPD (total updates), SCHED (decay|const), LR, ENT."""
import os,time,numpy as np,jax,jax.numpy as jnp
TASK=os.environ['TASK']; T=int(os.environ.get('UPD',120)); SCHED=os.environ.get('SCHED','decay'); LR=float(os.environ.get('LR',5e-3)); ENT=float(os.environ.get('ENT',.01))
NE,NS,EP,MB,G,L,CL,H=64,128,4,8,.99,.95,.2,64; CH=int(os.environ.get('CH',T//12))
if TASK.startswith('minatar'):
    import pgx; _e=pgx.make(TASK); nA=_e.num_actions
    def reset(k): s=_e.init(k); return s.observation,s
    def step(k,s,a):
        k1,k2=jax.random.split(k); n=_e.step(s,a,k1); d=n.terminated|n.truncated; f=_e.init(k2)
        s2=jax.tree.map(lambda x,y:jnp.where(d,x,y),f,n); return s2.observation,s2,n.rewards[0].astype(jnp.float32),d
elif TASK=='Snake-v1':
    import jumanji; _e=jumanji.make(TASK); nA=4
    def reset(k): s,t=_e.reset(k); return t.observation.grid,s
    def step(k,s,a):
        n,t=_e.step(s,a); d=t.last(); f,g=_e.reset(k); return jnp.where(d,g.observation.grid,t.observation.grid),jax.tree.map(lambda x,y:jnp.where(d,x,y),f,n),t.reward.astype(jnp.float32),d
elif TASK.startswith('Navix'):
    import navix; _e=navix.make(TASK,observation_fn=navix.observations.symbolic_first_person); nA=len(_e.action_set)
    def _ob(t): o=t.observation.astype(jnp.int32); return jnp.concatenate([jax.nn.one_hot(o[...,0],11),jax.nn.one_hot(o[...,1],6),jax.nn.one_hot(o[...,2],4)],-1)
    def reset(k): t=_e.reset(k); return _ob(t),t
    def step(k,s,a):
        n=_e.step(s,a); d=n.is_done(); f=_e.reset(k); s2=jax.tree.map(lambda x,y:jnp.where(d,x,y),f,n); return _ob(s2),s2,n.reward.astype(jnp.float32),d
elif TASK.startswith('Craftax'):
    from craftax.craftax_env import make_craftax_env_from_name; _e=make_craftax_env_from_name(TASK,auto_reset=False); _P=_e.default_params; nA=_e.action_space(_P).n
    def reset(k): return _e.reset(k,_P)
    def step(k,s,a):
        k1,k2=jax.random.split(k); o,n,r,d,_=_e.step(k1,s,a,_P); g,f=_e.reset(k2,_P); return jnp.where(d,g,o),jax.tree.map(lambda x,y:jnp.where(d,x,y),f,n),r.astype(jnp.float32),d
else:
    import gymnax; _e,_P=gymnax.make(TASK); nA=_e.num_actions
    def reset(k): return _e.reset(k,_P)
    def step(k,s,a): r=_e.step(k,s,a,_P); return r[0],r[1],r[2],r[3]
_o,_=reset(jax.random.PRNGKey(0)); D=int(np.prod(_o.shape))
def orth(k,s,g): return g*jax.nn.initializers.orthogonal()(k,s)
def init_net(k,o,g):
    a,b,c=jax.random.split(k,3); r=2**.5
    return [(orth(a,(D,H),r),jnp.zeros(H)),(orth(b,(H,H),r),jnp.zeros(H)),(orth(c,(H,o),g),jnp.zeros(o))]
def net(p,x):
    x=x.reshape(x.shape[:-_o.ndim]+(D,)).astype(jnp.float32)
    for W,b in p[:-1]: x=jnp.tanh(x@W+b)
    return x@p[-1][0]+p[-1][1]
def init(k):
    a,b,c,d=jax.random.split(k,4); p=dict(pi=init_net(a,nA,.01),v=init_net(b,1,1.)); z=jax.tree.map(jnp.zeros_like,p)
    obs,es=jax.vmap(reset)(jax.random.split(c,NE)); return dict(p=p,m=z,n=z,t=jnp.zeros(()),obs=obs,es=es,er=jnp.zeros(NE),last=jnp.zeros(()),k=d)
def loss(p,b):
    lp=jax.nn.log_softmax(net(p['pi'],b['o'])); l=jnp.take_along_axis(lp,b['a'][:,None],1)[:,0]; r=jnp.exp(l-b['l'])
    A=(b['A']-b['A'].mean())/(b['A'].std()+1e-8); v=net(p['v'],b['o'])[:,0]; H_=-(jnp.exp(lp)*lp).sum(-1).mean(); vl=((v-b['R'])**2).mean()
    return -jnp.minimum(r*A,jnp.clip(r,1-CL,1+CL)*A).mean()+.5*vl-ENT*H_,(H_,vl,(b['l']-l).mean())
def adam(s,g):
    n=jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(g))); g=jax.tree.map(lambda x:x*jnp.minimum(1,.5/(n+1e-6)),g)
    lr=LR*(jnp.maximum(1-s['t']/(T*EP*MB),0) if SCHED=='decay' else (jnp.where(s['t']>=40*EP*MB,float(os.environ.get('LR2F',1.)),1.))); t=s['t']+1
    m=jax.tree.map(lambda a,b:.9*a+.1*b,s['m'],g); v=jax.tree.map(lambda a,b:.999*a+.001*b*b,s['n'],g)
    return {**s,'p':jax.tree.map(lambda p,a,b:p-lr*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-5),s['p'],m,v),'m':m,'n':v,'t':t},n
def update(s,_):
    def st(c,_):
        obs,es,er,k=c; k,a,b=jax.random.split(k,3); lg=net(s['p']['pi'],obs); v=net(s['p']['v'],obs)[:,0]
        ac=jax.random.categorical(a,lg); l=jnp.take_along_axis(jax.nn.log_softmax(lg),ac[:,None],1)[:,0]
        o2,e2,rw,dn=jax.vmap(step)(jax.random.split(b,NE),es,ac); er=er+rw; f=dn.astype(jnp.float32)
        return (o2,e2,er*(1-f),k),dict(o=obs,a=ac,l=l,v=v,r=rw,d=f,ret=er*f)
    (obs,es,er,k),X=jax.lax.scan(st,(s['obs'],s['es'],s['er'],s['k']),None,NS)
    ne=X['d'].sum(); last=jnp.where(ne>0,X['ret'].sum()/jnp.maximum(ne,1),s['last']); lv=net(s['p']['v'],obs)[:,0]
    def gae(c,x): a,nv=c; d=x['r']+G*nv*(1-x['d'])-x['v']; a=d+G*L*(1-x['d'])*a; return (a,x['v']),a
    _,A=jax.lax.scan(gae,(jnp.zeros(NE),lv),X,reverse=True); R=A+X['v']
    B=jax.tree.map(lambda x:x.reshape((NE*NS,)+x.shape[2:]),dict(o=X['o'],a=X['a'],l=X['l'],A=A,R=R)); s={**s,'obs':obs,'es':es,'er':er,'last':last}
    def ep(s,k):
        ix=jax.random.permutation(k,NE*NS).reshape(MB,-1)
        def f(s,i): g,x=jax.grad(loss,has_aux=True)(s['p'],jax.tree.map(lambda x:x[i],B)); s,n=adam(s,g); return s,jnp.array([*x,n])
        return jax.lax.scan(f,s,ix)
    k,kk=jax.random.split(k); s,q=jax.lax.scan(ep,{**s,'k':k},jax.random.split(kk,EP)); q=q.mean((0,1))
    # log: train return, episodes, reward rate, entropy, value loss, kl, grad norm, mean value, explained variance
    return s,jnp.array([last,ne,X['r'].mean(),q[0],q[1],q[2],q[3],X['v'].mean(),1-(R-X['v']).var()/(R.var()+1e-8)])
EV,CAP=128,1000
def evl(p,k):
    a,b=jax.random.split(k); o,e=jax.vmap(reset)(jax.random.split(a,EV))
    def bd(c):
        o,e,al,R,k,t=c; k,x,y=jax.random.split(k,3); o,e,r,d=jax.vmap(step)(jax.random.split(y,EV),e,jax.random.categorical(x,net(p,o))); return o,e,al*(1-d),R+al*r,k,t+1
    R=jax.lax.while_loop(lambda c:(c[2].sum()>0)&(c[5]<CAP),bd,(o,e,jnp.ones(EV),jnp.zeros(EV),b,0))[3]; return R.mean(),R.var(ddof=1)/EV
chunk=jax.jit(jax.vmap(lambda s:jax.lax.scan(update,s,None,CH))); ev=jax.jit(jax.vmap(evl)); vinit=jax.jit(jax.vmap(init))
def keys(*tag,n):
    k=jax.random.PRNGKey(tag[0])
    for q in tag[1:]: k=jax.random.fold_in(k,q)
    return jax.random.split(k,n)
def advance(S,n):
    lg=[]
    for _ in range(n): S,l=chunk(S); lg.append(np.asarray(l))
    return S,np.concatenate(lg,1) if lg else None
def fork(S,ix,M,key): F=jax.tree.map(lambda x:jnp.repeat(x[ix],M,0),S); F['k']=key; return F
def final(S,key): y,v=ev(S['p']['pi'],key); return np.asarray(y),np.asarray(v)
