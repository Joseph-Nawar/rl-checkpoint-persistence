import sys,time; from fate import *
out,sd,nb=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); t0=time.time(); L,Y=[],[]
for b in range(nb): S,l=advance(vinit(keys(sd,1,b,n=40)),12); y,_=final(S,keys(sd,2,b,n=40)); L.append(l); Y.append(y); np.savez(out,Lt=np.concatenate(L),Yt=np.concatenate(Y)); print(round(time.time()-t0),b,flush=True)
