"""exploratory. 40 parents; true fate estimated from copies. split copies: 2 define 'fate', 3 score it, so selection noise does not inflate the oracle"""
from analyse import *
r=np.random.default_rng(0)
print("keep best half at 1/3 | share of top-quarter runs lost (random=0.50) | later score of kept group relative to random=0, oracle=1")
for f in ('snake','seaquest','lava','space','breakout'):
    z=np.load(f+'.npz'); Y=z['Y'][1]; cur=z['Lp'][:,35:40,0].mean(1); Xt,Xp=feats(z['Lt'],40,0),feats(z['Lp'],40,0); k,_=pick(Xt,z['Yt']); pr=MODELS[k]().fit(Xt,z['Yt']).predict(Xp); A=[]
    for _ in range(3000):
        i=r.integers(40,size=40); c=r.permutation(5); est,ev_=Y[i][:,c[:2]].mean(1),Y[i][:,c[2:]].mean(1); top=np.argsort(-ev_)[:10]; row=[]
        base=ev_.mean(); orc=ev_[np.argsort(-ev_)[:20]].mean()-base
        for s in (cur[i],pr[i],est):
            kp=np.argsort(-(s+1e-9*r.random(40)))[:20]; row+=[1-np.isin(top,kp).mean(),(ev_[kp].mean()-base)/orc]
        A.append(row)
    A=np.array(A); q=A.mean(0); g=lambda c:'%.2f %s'%(q[c],ci(A[:,c])); print(f"{f:9s} lost: current return {g(0)}, learned curve model {g(2)}, two trial copies {g(4)} | gain: {q[1]:.2f}, {q[3]:.2f}, {q[5]:.2f}")
