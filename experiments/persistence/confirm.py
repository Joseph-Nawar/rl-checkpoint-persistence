"""frozen confirmatory analysis. usage: confirm.py DIR"""
import sys,numpy as np; from beta import bvar,bcov; from scipy.stats import chi2
G=np.array([0,20,50,80,140,200,260,320]); I1,I3=3,7; NB=4000; GAMES=('breakout','seaquest','space','snake')
sd=lambda Y:max(bvar(Y),0)**.5
def F(Y,V): b=bvar(Y); return b/(b+Y.var(1,ddof=1).mean()-V.mean())
slope=lambda Y:bcov(Y[I1],Y[I3])/bvar(Y[I1]); prop=lambda Y:slope(Y)*Y[I1].mean()/Y[I3].mean()
def matched(f,q):            # difference in between-parent spread at the same average score, as a share of that score
    mf,mq=[np.maximum.accumulate(x.mean((1,2))) for x in (f,q)]; m=min(mf[-1],mq[-1]); at=lambda ms,Y:np.interp(m,ms+np.arange(len(ms))*1e-9,[sd(y) for y in Y]); return (at(mq,q)-at(mf,f))/m
def stats(f,q): return np.array([slope(f),prop(f),matched(f,q),slope(q),prop(q),(sd(q[I3])/q[I3].mean()-sd(f[I1])/f[I1].mean())])
NAMES=('slope full','proportional slope full','matched-progress spread','slope quarter','proportional slope quarter','matched accumulated rate, spread/mean')
def boot(f,q,seed=0,nb=NB): r=np.random.default_rng(seed); N=f.shape[1]; return np.array([stats(f[:,i],q[:,i]) for i in r.integers(N,size=(nb,N))])
def hetero(v,se): w=1/se**2; m=(w*v).sum()/w.sum(); Q=(w*(v-m)**2).sum(); return Q,chi2.sf(Q,len(v)-1)
def verdict(res):            # res: game -> (point, lo, hi, se), each length 6
    o={}; s=res['seaquest']; o['H1 Seaquest advantage persists (slope lower bound > 0.5)']=bool(s[1][0]>.5); o['H1b Breakout advantage shrinks (slope upper bound < 1)']=bool(res['breakout'][2][0]<1)
    o['H2 Breakout: lower rate keeps more spread at equal progress']=bool(res['breakout'][1][2]>0); k=[g for g in GAMES[1:] if g in res and res[g][1][2]>0]; o['H3 same in at least 2 of the 3 other games']=len(k)>=2; o['   games']=k
    p=[hetero(np.array([res[g][0][j] for g in res]),np.array([res[g][3][j] for g in res]))[1] for j in (0,1)]; o['H4 persistence differs between games, absolute AND proportional (p<0.05 both)']=bool(max(p)<.05); o['   p values']=[round(x,5) for x in p]
    o['DECISION']='develop' if o['H3 same in at least 2 of the 3 other games'] and o['H4 persistence differs between games, absolute AND proportional (p<0.05 both)'] else 'close'; return o
def summarise(f,q,**k): B=boot(f,q,**k); return stats(f,q),*np.percentile(B,[2.5,97.5],0),B.std(0)
if __name__=='__main__':
    res={}
    for g in GAMES:
        try: a,b=np.load(f'{sys.argv[1]}/{g}_full.npz'),np.load(f'{sys.argv[1]}/{g}_quarter.npz')
        except FileNotFoundError: print('MISSING',g); continue
        assert str(a['parents'])==str(b['parents']) and np.isfinite(a['Y']).all() and np.isfinite(b['Y']).all(); f,q=a['Y'],b['Y']; res[g]=summarise(f,q); print('##',g)
        for n,y,v in (('full',f,a['V']),('quarter',q,b['V'])): print(f"  {n:8s} mean {y.mean((1,2)).round(2)}\n           spread {np.array([sd(x) for x in y]).round(2)}\n           fixed share {np.array([F(x,w) for x,w in zip(y,v)]).round(2)}")
        for j,n in enumerate(NAMES): print(f"  {n:40s} {res[g][0][j]:6.3f} [{res[g][1][j]:.3f}, {res[g][2][j]:.3f}]")
    [print(k,':',v) for k,v in verdict(res).items()]
