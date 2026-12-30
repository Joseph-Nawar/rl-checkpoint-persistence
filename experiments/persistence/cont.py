# one arm of one game. env: TASK LR=5e-3 CH=10 SCHED=const UPD=360 LR2F=1 or 0.25 (rate after update 40)
import sys,time,os,dataclasses,hashlib; from fate import *
out,sd=sys.argv[1],int(sys.argv[2]); N,M,B=int(os.environ.get('NP','80')),3,40; G_=(0,20,50,80,140,200,260,320); t0=time.time(); assert CH==10 and SCHED=='const'
P=[]; Lp=[]
for b in range(N//B): S,l=advance(vinit(keys(sd,1,b,n=B)),4); P.append(jax.tree.map(np.asarray,S)); Lp.append(l[:,:,0])
snap=jax.tree.map(lambda *x:np.concatenate(x),*P); hsh=hashlib.sha256(b''.join(x.tobytes() for x in jax.tree.leaves(snap['p']))).hexdigest()[:16]; print(round(time.time()-t0),'parents',hsh,flush=True)
Y=np.full((len(G_),N,M),np.nan); V=Y.copy(); Lf=np.full((N,M,320),np.nan)
for m in range(M):
    for b in range(N//B):
        i=np.arange(b*B,(b+1)*B); S=jax.tree.map(lambda x:jnp.asarray(x[i]),snap); S['k']=keys(sd,2,m,b,n=B)      # same future keys in both arms
        if hasattr(S['es'],'key'): S['es']=dataclasses.replace(S['es'],key=jax.vmap(lambda k:jax.random.split(k,NE))(keys(sd,3,m,b,n=B)))
        at=0
        for g,h in enumerate(G_):
            if h>at: S,l=advance(S,(h-at)//10); Lf[i,m,at:h]=l[:,:,0]; at=h
            Y[g,i,m],V[g,i,m]=final(S,keys(sd,4,m,b,g,n=B))
        np.savez(out,Y=Y,V=V,Lp=np.concatenate(Lp),Lf=Lf,grid=G_,parents=hsh); print(round(time.time()-t0),'copy',m,'batch',b,flush=True)
print('complete',flush=True)
