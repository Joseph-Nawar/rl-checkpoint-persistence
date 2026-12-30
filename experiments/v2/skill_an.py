import sys; from analyse import *
for f in sys.argv[1:]:
    z=np.load(f+'.npz'); s=np.load('sk_'+f+'.npz'); a,b=s['St'][:,None],s['Sp'][:,None]
    sets={'precise score only':(a,b),'precise score + curve':(np.c_[feats(z['Lt'],40,0),a],np.c_[feats(z['Lp'],40,0),b]),'precise score + all logs':(np.c_[feats(z['Lt'],40,1),a],np.c_[feats(z['Lp'],40,1),b])}
    for n,(Xt,Xp) in sets.items():
        k,e=pick(Xt,z['Yt']); p=MODELS[k]().fit(Xt,z['Yt']).predict(Xp); F,H=FH(z['Y'][1],z['V'][1],p); B=boot(z['Y'][1],z['V'][1],p); print(f"{f:9s} {n:25s} F={F:5.2f} V={F-H:5.2f} {ci(B[:,0]-B[:,1])} H={H:5.2f} {ci(B[:,1])} model={k} cvR2={1-e[k]/e['mean']:.2f}")
    print(f"   parents' precise score at 1/3: sd {b.std(ddof=1):.2f}, mean {b.mean():.2f}; correlation with fate {np.corrcoef(b[:,0],z['Y'][1].mean(1))[0,1]:.2f}")
