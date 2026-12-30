import sys; from fate import *
out,sd=sys.argv[1],int(sys.argv[2]); N=40; z=np.load(sys.argv[3]); R=[]
import pickle
for b in (0,1,2,None):
    S,l=advance(vinit(keys(sd,3,n=N) if b is None else keys(sd,1,b,n=N)),4)
    ref=z['Lp'][:,:40,0] if b is None else z['Lt'][b*N:(b+1)*N,:40,0]; assert np.allclose(l[:,:,0],ref,atol=1e-4),'runs not reproduced'
    R.append(np.mean([final(S,keys(sd,40,9 if b is None else b,q,n=N))[0] for q in range(8)],0)); print(b,flush=True)
pickle.dump(jax.tree.map(np.asarray,{'p':S['p'],'m':S['m'],'n':S['n'],'t':S['t']}),open(out+'.pkl','wb')); np.savez(out,St=np.concatenate(R[:3]),Sp=R[3])
