# audit sensitivity: Snake primary copies again, same policy keys, but the simulator's own key is refreshed too
import time; from fate import *
N,M,sd=40,5,1102; z=np.load('snake.npz'); t0=time.time(); S,l=advance(vinit(keys(sd,3,n=N)),4); assert np.allclose(l[:,:,0],z['Lp'][:,:40,0],atol=1e-4); print('parents reproduced',flush=True)
F=fork(S,np.arange(N),M,keys(sd,5,4,n=N*M)); old=np.asarray(F['es'].key).reshape(N,M,NE,-1); print('copies shared simulator keys:',bool((old==old[:,:1]).all()),flush=True)
nk=jax.vmap(lambda k:jax.random.split(k,NE))(keys(sd,77,4,n=N*M)); F['es']=F['es'].replace(key=nk) if hasattr(F['es'],'replace') else F['es']._replace(key=nk) if hasattr(F['es'],'_replace') else __import__('dataclasses').replace(F['es'],key=nk)
ys,vs=[],[]
for b in range(M):
    S,_=advance(jax.tree.map(lambda x:x[b*N:(b+1)*N],F),8); y,v=final(S,keys(sd,6,4,b,n=N)); ys.append(y); vs.append(v); print(round(time.time()-t0),'batch',b,flush=True)
f=lambda a:np.concatenate(a).reshape(N,M)   # NB same flattening as run.py
np.savez('../audit/snakekey.npz',Y=f(ys),V=f(vs))
