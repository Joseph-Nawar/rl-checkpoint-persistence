# random pairing: part from parent i, the rest from parent j. Outcomes are compared with both donors' independently measured fates (existing copies)
import os,sys
if os.path.exists(sys.argv[1]): print("already done"); sys.exit()
import sys; from fate import *
out,sd,src=sys.argv[1],int(sys.argv[2]),sys.argv[3]; N,M=40,2; z=np.load(src); S,l=advance(vinit(keys(sd,3,n=N)),4); assert np.allclose(l[:,:,0],z['Lp'][:,:40,0],atol=1e-4)
r=np.random.default_rng(sd); W=('p',); O=('m','n')
C={'actor weights':[(q,'pi') for q in W],'actor weights+Adam':[(q,'pi') for q in W+O],'actor Adam only':[(q,'pi') for q in O],'critic weights+Adam':[(q,'v') for q in W+O],'game state only':[('obs',),('es',),('er',)]}
R={}
for c,(nm,ls) in enumerate(C.items()):
    while True:
        j=r.permutation(N)
        if (j!=np.arange(N)).all(): break
    X=jax.tree.map(lambda x:x[j],S)
    for q in ls: X[q[0]]=S[q[0]] if len(q)==1 else {**X[q[0]],q[1]:S[q[0]][q[1]]}
    y=[]
    for b in range(M): X['k']=keys(sd,60,c,b,n=N); E,_=advance(X,8); y.append(final(E,keys(sd,61,c,b,n=N))[0])
    R[nm]=np.array(y); R[nm+'|j']=j; print(nm,'done',flush=True)
np.savez(out,**R)
