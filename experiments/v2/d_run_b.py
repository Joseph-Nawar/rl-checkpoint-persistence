# same experiment and seeds as d_run.py; copies made 40 at a time (200 replay buffers need ~29 GB); only the primary checkpoint; saves each stage
import sys,time; from fate_dqn import *
out,sd=sys.argv[1],int(sys.argv[2]); N,M,NT=40,5,3; t0=time.time(); say=lambda *a:print(round(time.time()-t0),*a,flush=True)
S=vinit(keys(sd,3,n=N)); S,l0=advance(S,4); snap=jax.tree.map(np.asarray,S); say('checkpoint')
S,l1=advance(S,8); Lp=np.concatenate([l0,l1],1); yp,_=final(S,keys(sd,4,n=N)); del S; np.savez(out+'.part0',Lp=Lp,Yp=yp); say('parents')
Y=np.full((2,N,M),np.nan); V=Y.copy(); Tl=Y.copy(); K=keys(sd,5,4,n=N*M); ix=np.repeat(np.arange(N),M); ys,vs,ts=[],[],[]
for b in range(M):
    i=ix[b*N:(b+1)*N]; F=jax.tree.map(lambda x:jnp.asarray(x[i]),snap); F['k']=K[b*N:(b+1)*N]; S,l=advance(F,8); del F
    y,v=final(S,keys(sd,6,4,b,n=N)); del S; ys.append(y); vs.append(v); ts.append(l[:,-CH:,0].mean(1)); np.savez(out+'.part1',ys=ys,vs=vs,ts=ts); say('copies batch',b)
Y[1],V[1],Tl[1]=[np.concatenate(a).reshape(N,M) for a in (ys,vs,ts)]; Lt,Yt=[],[]
for b in range(NT):
    S,l=advance(vinit(keys(sd,1,b,n=N)),12); y,_=final(S,keys(sd,2,b,n=N)); del S; Lt.append(l); Yt.append(y); say('train batch',b)
np.savez(out,Lt=np.concatenate(Lt),Yt=np.concatenate(Yt),Lp=Lp,Yp=yp,Y=Y,V=V,Tl=Tl); say('done')
