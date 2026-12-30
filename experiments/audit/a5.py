import sys; sys.path.insert(0,'.'); from analyse import *
z=np.load('snake.npz'); s=np.load('../audit/snakekey.npz')
for t in (0,1):
    Xt,Xp=feats(z['Lt'],40,t),feats(z['Lp'],40,t); k,_=pick(Xt,z['Yt']); p=MODELS[k]().fit(Xt,z['Yt']).predict(Xp)
    for n,Y,V in (('original',z['Y'][1],z['V'][1]),('all keys refreshed',s['Y'],s['V'])):
        F,H=FH(Y,V,p); B=boot(Y,V,p); lo=np.percentile(B[:,1],2.5); print('logs' if t else 'returns',f"{n:20s} F={F:.2f} {ci(B[:,0])} V={F-H:.2f} H={H:.2f} {ci(B[:,1])} meets criteria {F>.4 and F-H<F/2 and lo>.1}")
a,b=z['Y'][1],s['Y']; r=np.random.default_rng(0); f=lambda i:FH(a[i],z['V'][1][i],np.zeros(40))[0]-FH(b[i],s['V'][i],np.zeros(40))[0]; print('F original minus refreshed',round(f(np.arange(40)),3),ci([f(r.integers(40,size=40)) for _ in range(4000)]),'| parent means correlate',np.corrcoef(a.mean(1),b.mean(1))[0,1].round(2))
