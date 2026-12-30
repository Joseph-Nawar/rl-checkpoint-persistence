"""DQN with exact state snapshots and forks. usage: ppo.py ENV N_TRUNK N_FORK K CHUNK_UPDATES OUT [LR] [ENT] [SEED]"""
import sys,time,functools as ft,numpy as np,jax,jax.numpy as jnp,gymnax
name,N,M,K,C,out=sys.argv[1],*map(int,sys.argv[2:6]),sys.argv[6]
LR=float(sys.argv[7]) if len(sys.argv)>7 else 2.5e-3
ENT=float(sys.argv[8]) if len(sys.argv)>8 else 0.01
SEED=int(sys.argv[9]) if len(sys.argv)>9 else 0
NE,NS,EP,MB,G,L,CL=8,64,4,4,0.99,0.95,0.2
env,P=gymnax.make(name)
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
BUF,BS,TU,EPSN=10000,64,500,float(__import__('os').environ.get('EPSN','20000'))
def init(k):
    a,b,c,d=jax.random.split(k,4); p=dict(q=init_net(a,nA,1.)); z=jax.tree.map(jnp.zeros_like,p)
    obs,es=jax.vmap(env.reset,(0,None))(jax.random.split(c,NE),P)
    sh=(BUF//NE,NE); bf=dict(o=jnp.zeros(sh+(D,),jnp.float16),o2=jnp.zeros(sh+(D,),jnp.float16),a=jnp.zeros(sh,jnp.int32),r=jnp.zeros(sh),d=jnp.zeros(sh))
    return dict(p=p,m=z,n=z,t=jnp.zeros(()),tg=p['q'],bf=bf,c=jnp.zeros((),jnp.int32),obs=obs,es=es,k=d)
def loss(p,b,tg):
    q=jnp.take_along_axis(net(p['q'],b['o'][...,:]),b['a'][:,None],1)[:,0]
    y=b['r']+G*(1-b['d'])*net(tg,b['o2']).max(-1); e=q-jax.lax.stop_gradient(y)
    return jnp.where(jnp.abs(e)<1,.5*e*e,jnp.abs(e)-.5).mean()
def adam(s,g):
    n=jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(g))); g=jax.tree.map(lambda x:x*jnp.minimum(1,.5/(n+1e-6)),g)
    t=s['t']+1; m=jax.tree.map(lambda a,b:.9*a+.1*b,s['m'],g); v=jax.tree.map(lambda a,b:.999*a+.001*b*b,s['n'],g)
    p=jax.tree.map(lambda p,a,b:p-LR*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-5),s['p'],m,v)
    return {**s,'p':p,'m':m,'n':v,'t':t}
def net(p,x):
    x=x.reshape(x.shape[:1]+(D,)).astype(jnp.float32)
    for W,b in p[:-1]: x=jnp.maximum(x@W+b,0)
    return x@p[-1][0]+p[-1][1]
def update(s,_):
    def st(s,_):
        k,a,b,c,d,e=jax.random.split(s['k'],6); eps=jnp.maximum(.05,1-s['c']*NE/EPSN)
        ac=jnp.where(jax.random.uniform(a,(NE,))<eps,jax.random.randint(b,(NE,),0,nA),net(s['p']['q'],s['obs']).argmax(-1))
        r=jax.vmap(env.step,(0,0,0,None))(jax.random.split(c,NE),s['es'],ac,P); i=s['c']%(BUF//NE); B=s['bf']
        # auto-reset means the stored next state after an episode end is a fresh start; masked by d
        B=dict(o=B['o'].at[i].set(s['obs'].reshape(NE,D).astype(jnp.float16)),o2=B['o2'].at[i].set(r[0].reshape(NE,D).astype(jnp.float16)),a=B['a'].at[i].set(ac),r=B['r'].at[i].set(r[2]),d=B['d'].at[i].set(r[3].astype(jnp.float32)))
        c1=s['c']+1; hi=jnp.minimum(c1,BUF//NE); ix=jax.random.randint(d,(BS,),0,hi); jx=jax.random.randint(e,(BS,),0,NE)
        g=jax.grad(loss)(s['p'],jax.tree.map(lambda x:x[ix,jx],B),s['tg'])
        s=adam({**s,'bf':B,'c':c1,'k':k,'obs':r[0],'es':r[1]},g)
        return {**s,'tg':jax.tree.map(lambda x,y:jnp.where(c1%TU==0,x,y),s['p']['q'],s['tg'])},None
    return jax.lax.scan(st,s,None,NS)[0],None
EV,ES=32,int(min(P.max_steps_in_episode,500))
def evl(p,k):
    a,b=jax.random.split(k); o,e=jax.vmap(env.reset,(0,None))(jax.random.split(a,EV),P)
    def st(c,k):
        o,e,al,R=c; x,y=jax.random.split(k); ac=net(p,o).argmax(-1)
        r=jax.vmap(env.step,(0,0,0,None))(jax.random.split(y,EV),e,ac,P)
        return (r[0],r[1],al*(1-r[3]),R+al*r[2]),None
    (_,_,_,R),_=jax.lax.scan(st,(o,e,jnp.ones(EV),jnp.zeros(EV)),jax.random.split(b,ES)); return R.mean(),R.var()/EV
adv=jax.jit(jax.vmap(lambda s:jax.lax.scan(update,s,None,C)[0])); ev=jax.jit(jax.vmap(evl)); DN=10; advs=jax.jit(jax.vmap(lambda s:jax.lax.scan(update,s,None,C//DN)[0])); den=[]
ks=lambda i,n:jax.random.split(jax.random.fold_in(jax.random.PRNGKey(SEED+1),i),n)
t0=time.time(); S=jax.vmap(init)(ks(1,N)); snap=[S]; cur=[ev(S['p']['q'],ks(2,N))]
for i in range(K):
  for q in range(DN): S=advs(S); den.append(np.asarray(ev(S['p']['q'],ks(5000+i*DN+q,N))[0]))
  snap.append(S); cur.append(ev(S['p']['q'],ks(3+i,N)))
cur=np.array([[np.asarray(a) for a in c] for c in cur]); print(name,'trunks',round(time.time()-t0,1),'s; final sorted',np.sort(cur[-1,0]).round(1),flush=True)
Y=np.full((K,N,M),np.nan); Vn=Y.copy()
if M:
  for t in range(K):
    F=jax.tree.map(lambda x:jnp.repeat(x,M,0),snap[t]); F['k']=ks(100+t,N*M)
    for i in range(K-t): F=adv(F)
    y,v=ev(F['p']['q'],ks(200+t,N*M)); Y[t]=np.asarray(y).reshape(N,M); Vn[t]=np.asarray(v).reshape(N,M)
  tot=Y[0].var(ddof=1)
  for t in range(K):
    w=Y[t].var(1,ddof=1).mean(); b=Y[t].mean(1).var(ddof=1)-w/M; e=Vn[t].mean()
    r=np.corrcoef(cur[t,0],Y[t].mean(1))[0,1]**2 if cur[t,0].std()>0 else 0
    print(f"t={t}/{K} between={b:9.2f} within={w:9.2f} evalnoise={e:7.2f} fixed={b/(b+w-e):6.2f} r2_score={r:5.2f}",flush=True)
np.savez(out,Y=Y,Vn=Vn,cur=cur,den=np.array(den))
# transplant: part from run i, the rest from run j; which donor's fate does the hybrid inherit?
mu=Y.mean(2); parts={'network':['p.q','tg'],'network+adam':['p.q','tg','m','n','t'],'buffer':['bf'],'env':['obs','es']}
rng=np.random.default_rng(0)
for t in [int(x) for x in __import__('os').environ.get('TS',str(K//2)).split(',')]:
  for nm,ls in parts.items():
    j=np.roll(np.arange(N),1+int(rng.integers(N-1))); B=snap[t]; Hy=jax.tree.map(lambda x:x[j],B)
    for q in ls:
        q=q.split('.')
        if len(q)==1: Hy[q[0]]=B[q[0]]
        else: Hy[q[0]]={**Hy[q[0]],q[1]:B[q[0]][q[1]]}
    F=jax.tree.map(lambda x:jnp.repeat(x,M,0),Hy); F['k']=ks(1000+t,N*M)
    for i in range(K-t): F=adv(F)
    y,_=ev(F['p']['q'],ks(1100+t,N*M)); y=np.asarray(y).reshape(N,M).mean(1)
    X=np.c_[mu[t],mu[t][j],np.ones(N)]; c=np.linalg.lstsq(X,y,rcond=None)[0]
    print(f"swap t={t} {nm:14s} from-donor-of-part={c[0]:5.2f} from-donor-of-rest={c[1]:5.2f} mean={y.mean():.1f} vs {mu[t].mean():.1f}",flush=True)
print('done',round(time.time()-t0,1))
