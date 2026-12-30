"""Double DQN with exact state copies. Library: import after setting env vars TASK, UPD (total updates), SCHED (decay|const), LR, ENT."""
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
DE,BUF,BS,GR,TU,WARM=32,int(os.environ.get('BUF',50000))//32,64,int(os.environ.get('GR',2)),int(os.environ.get('TU',250)),100   # envs, rows, batch, grads/iter, target period (iters), warm-up iters
LRD=float(os.environ.get('LR',5e-4)); IT=T*8192//DE; EPSI=.1*IT
def net(p,x):
    x=x.reshape(x.shape[:-_o.ndim]+(D,)).astype(jnp.float32)
    for W,b in p[:-1]: x=jax.nn.relu(x@W+b)
    return x@p[-1][0]+p[-1][1]
def init(k):
    a,b,c,d=jax.random.split(k,4); p=dict(pi=init_net(a,nA,.1)); z=jax.tree.map(jnp.zeros_like,p); obs,es=jax.vmap(reset)(jax.random.split(c,DE))
    bf=dict(o=jnp.zeros((BUF,DE)+_o.shape,_o.dtype),a=jnp.zeros((BUF,DE),jnp.int8),r=jnp.zeros((BUF,DE)),d=jnp.zeros((BUF,DE),bool))
    return dict(p=p,m=z,n=z,t=jnp.zeros(()),tg=p['pi'],bf=bf,c=jnp.zeros((),jnp.int32),obs=obs,es=es,er=jnp.zeros(DE),last=jnp.zeros(()),k=d)
def loss(p,b,tg):
    q=jnp.take_along_axis(net(p['pi'],b['o']),b['a'][:,None].astype(int),1)[:,0]; best=net(p['pi'],b['o2']).argmax(-1)     # double DQN
    y=b['r']+G*(1-b['d'])*jnp.take_along_axis(net(tg,b['o2']),best[:,None],1)[:,0]; e=q-jax.lax.stop_gradient(y); return jnp.where(jnp.abs(e)<1,.5*e*e,jnp.abs(e)-.5).mean(),q.mean()
def adam(s,g):
    n=jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(g))); g=jax.tree.map(lambda x:x*jnp.minimum(1,10./(n+1e-6)),g)
    lr=LRD*(jnp.maximum(1-s['t']/(IT*GR),0) if SCHED=='decay' else 1.); t=s['t']+1
    m=jax.tree.map(lambda a,b:.9*a+.1*b,s['m'],g); v=jax.tree.map(lambda a,b:.999*a+.001*b*b,s['n'],g)
    return {**s,'p':jax.tree.map(lambda p,a,b:p-lr*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-5),s['p'],m,v),'m':m,'n':v,'t':t},n
def update(s,_):
    def st(s,_):
        k,a,b,c,d,e=jax.random.split(s['k'],6); eps=jnp.maximum(.02,1-s['c']/EPSI); i=s['c']%BUF
        ac=jnp.where(jax.random.uniform(a,(DE,))<eps,jax.random.randint(b,(DE,),0,nA),net(s['p']['pi'],s['obs']).argmax(-1)); o2,e2,rw,dn=jax.vmap(step)(jax.random.split(c,DE),s['es'],ac)
        B=s['bf']; B=dict(o=B['o'].at[i].set(s['obs']),a=B['a'].at[i].set(ac.astype(jnp.int8)),r=B['r'].at[i].set(rw),d=B['d'].at[i].set(dn)); c1=s['c']+1; er=s['er']+rw; hi=jnp.minimum(c1,BUF)-1
        # sample age>=1 so the successor row exists; successor of a finished episode is masked by d
        def gr(s,ks):
            u,v=jax.random.split(ks); age=1+jax.random.randint(u,(BS,),0,jnp.maximum(hi,1)); r_=(c1-1-age)%BUF; j=jax.random.randint(v,(BS,),0,DE)
            b=dict(o=B['o'][r_,j],a=B['a'][r_,j],r=B['r'][r_,j],d=B['d'][r_,j].astype(jnp.float32),o2=B['o'][(r_+1)%BUF,j]); (l,q),g=jax.value_and_grad(loss,has_aux=True)(s['p'],b,s['tg']); n,gn=adam(s,g)
            on=c1>WARM; n=jax.tree.map(lambda x,y:jnp.where(on,x,y),{q:n[q] for q in ('p','m','n')},{q:s[q] for q in ('p','m','n')})|{'t':jnp.where(on,s['t']+1,s['t'])}; return {**s,**n},jnp.array([l,q,gn])
        z,lg=jax.lax.scan(gr,{q:s[q] for q in ('p','m','n','t','tg')},jax.random.split(d,GR)); f=dn.astype(jnp.float32)
        z['tg']=jax.tree.map(lambda x,y:jnp.where(c1%TU==0,x,y),z['p']['pi'],z['tg'])
        return {**s,**z,'bf':B,'c':c1,'obs':o2,'es':e2,'er':er*(1-f),'k':k},(jnp.array([(er*f).sum(),f.sum(),rw.mean()]),lg.mean(0))
    s,(x,g)=jax.lax.scan(st,s,None,8192//DE); ne=x[:,1].sum(); last=jnp.where(ne>0,x[:,0].sum()/jnp.maximum(ne,1),s['last']); g=g.mean(0)
    return {**s,'last':last},jnp.array([last,ne,x[:,2].mean(),g[0],g[1],g[2],0.,0.,0.])
EV,CAP=128,1000
def evl(p,k):
    a,b=jax.random.split(k); o,e=jax.vmap(reset)(jax.random.split(a,EV))
    def bd(c):
        o,e,al,R,k,t=c; k,x,y=jax.random.split(k,3); o,e,r,d=jax.vmap(step)(jax.random.split(y,EV),e,net(p,o).argmax(-1)); return o,e,al*(1-d),R+al*r,k,t+1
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
