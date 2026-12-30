import numpy as np,sys
from scipy.stats import rankdata
exec(open('kill.py').read().split("for t in range(K):")[0])
Y0=Y.copy(); final=np.concatenate([z['cur'][-1,0] for z in Z])
def run(lab,keep,rank):
    out=[]
    for t in range(1,K):
        y=Y0[t][keep]; 
        if rank: y=rankdata(y).reshape(y.shape)/y.size
        n=len(keep); w=y.var(1,ddof=1).mean(); mu=y.mean(1); b=mu.var(ddof=1)-w/M; tot=b+w-(0 if rank else V[t][keep].mean())
        X=feats(t,keep); X=np.apply_along_axis(rankdata,0,X) if rank else X
        p=cvcov(X,mu); out.append(f"{b/tot:5.2f}/{(mu.var(ddof=1)-((mu-p)**2).mean())/b:5.2f}")
    print(f"{lab:34s}"," ".join(out))
print("fixed / share seen in curves (LOO), t=1..5"); al=np.arange(N)
run('all',al,0); run('ranks',al,1)
m=Y0.mean((0,2)); 
for k in (1,2,4): run(f'drop {k} best trunks',np.argsort(m)[:-k],0)
top=np.argsort(m)[-4:]; print('top trunk ids',top)
for i in top: print(i,'fork means by t',Y0[:,i].mean(1).round(1),'dense',den[9::10,i].round(1))
