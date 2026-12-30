"""is the baseline data-starved? V as a function of number of training runs"""
from analyse import *
r=np.random.default_rng(0)
for f in ('snake','seaquest','breakout','space'):
    z=np.load(f+'.npz'); Xt,Xp=feats(z['Lt'],40,0),feats(z['Lp'],40,0); out=[]
    k,_=pick(Xt,z['Yt'])
    for n in (30,60,90,120):
        v=[]
        for _ in range(12 if n<120 else 1):
            i=r.permutation(120)[:n]; F,H=FH(z['Y'][1],z['V'][1],MODELS[k]().fit(Xt[i],z['Yt'][i]).predict(Xp)); v.append(F-H)
        out.append(f"{n}:{np.mean(v):.2f}")
    print(f,k,' '.join(out),'| fixed',round(F,2)); 
