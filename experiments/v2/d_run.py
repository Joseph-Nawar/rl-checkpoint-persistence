import sys,time; from fate_dqn import *
out,sd=sys.argv[1],int(sys.argv[2]); N,M,NT=40,5,3; t0=time.time(); say=lambda *a:print(round(time.time()-t0),*a,flush=True)
Lt,Yt=[],[]
for b in range(NT):
    S,l=advance(vinit(keys(sd,1,b,n=N)),12); y,v=final(S,keys(sd,2,b,n=N)); Lt.append(l); Yt.append(y); say('train batch',b)
S=vinit(keys(sd,3,n=N)); snap,lp={},[]
for c in range(12):
    if c in (2,4): snap[c]=S
    S,l=advance(S,1); lp.append(l)
yp,_=final(S,keys(sd,4,n=N)); say('parents'); Y=np.zeros((2,N,M)); V=Y.copy(); Tl=Y.copy()
for i,c in enumerate((2,4)):
    F=fork(snap[c],np.arange(N),M,keys(sd,5,c,n=N*M)); ys,vs,ts=[],[],[]
    for b in range(M):   # batches of 40, constant batch size
        S,l=advance(jax.tree.map(lambda x:x[b*N:(b+1)*N],F),12-c); y,v=final(S,keys(sd,6,c,b,n=N)); ys.append(y); vs.append(v); ts.append(l[:,-CH:,0].mean(1))
    Y[i]=np.concatenate(ys).reshape(N,M); V[i]=np.concatenate(vs).reshape(N,M); Tl[i]=np.concatenate(ts).reshape(N,M); say('copies at',c)
np.savez(out,Lt=np.concatenate(Lt),Yt=np.concatenate(Yt),Lp=np.concatenate(lp,1),Yp=yp,Y=Y,V=V,Tl=Tl); say('done')
