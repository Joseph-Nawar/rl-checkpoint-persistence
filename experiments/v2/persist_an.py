import sys; from analyse import *
def st(Y,V): M=Y.shape[1]; w=Y.var(1,ddof=1).mean(); b=Y.mean(1).var(ddof=1)-w/M; return b/(b+w-V.mean()),max(b,0)**.5
r=np.random.default_rng(0)
for f in sys.argv[1:]:
    z=np.load(f); Y,V=z['Y'],z['V']; N=Y.shape[1]; print('##',f)
    B=[]
    for _ in range(3000): i=r.integers(N,size=N); B.append([st(Y[h][i],V[h][i]) for h in range(3)])
    B=np.array(B); m0=Y[0].mean(1); o=np.argsort(m0); lo,hi=o[:N//3],o[-(N//3):]
    for h in range(3):
        F,s=st(Y[h],V[h]); print(f" {h+1}x mean={Y[h].mean():6.2f} F={F:5.2f} {ci(B[:,h,0])} parent_sd={s:5.2f} {ci(B[:,h,1])} r_with_1x={np.corrcoef(Y[h].mean(1),m0)[0,1]:5.2f} | bottom third at 1x -> {Y[h][lo].mean():6.2f}, top third -> {Y[h][hi].mean():6.2f}")
    print('  ratio 3x/1x: F',round(st(Y[2],V[2])[0]/st(Y[0],V[0])[0],2),' sd',round(st(Y[2],V[2])[1]/st(Y[0],V[0])[1],2))
