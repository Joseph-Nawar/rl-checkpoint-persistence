# env: CH=10, and either SCHED=const (scored at 1x,2x,3x) or SCHED=decay UPD=360 (scored at end); copies taken at update 40
import sys,time; from fate import *
out,sd=sys.argv[1],int(sys.argv[2]); N,M=24,4; t0=time.time(); say=lambda *a:print(round(time.time()-t0),*a,flush=True); assert CH==10
S,lp=advance(vinit(keys(sd,1,n=N)),4); F=fork(S,np.arange(N),M,keys(sd,2,n=N*M)); parts=[jax.tree.map(lambda x:x[b*N:(b+1)*N],F) for b in range(M)]
hz=(12,24,36); at=4; Y,V,Ls=[],[],[]
for h in hz:
    y=[];v=[];ls=[]
    for b in range(M):
        parts[b],l=advance(parts[b],h-at); a,c=final(parts[b],keys(sd,3,h,b,n=N)); y.append(a); v.append(c); ls.append(l[:,:,0])
    Y.append(np.concatenate(y).reshape(N,M)); V.append(np.concatenate(v).reshape(N,M)); Ls.append(np.concatenate(ls)); at=h; say('scored at',h*10)
np.savez(out,Y=np.array(Y),V=np.array(V),Lp=lp[:,:,0],Lf=np.concatenate(Ls,1))
