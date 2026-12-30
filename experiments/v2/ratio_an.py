"""uncertainty of the frozen persistence ratios"""
import os; from persist_an import *
r=np.random.default_rng(3)
for f in ('breakout_const','breakout_low','breakout_decay','lava_const','lava_decay','seaquest_const'):
    if not os.path.exists(f'pe_{f}.npz'): continue
    z=np.load(f'pe_{f}.npz'); Y,V=z['Y'],z['V']; R=[]
    g=lambda i:np.array([st(Y[2][i],V[2][i])[k]/max(st(Y[0][i],V[0][i])[k],1e-6) for k in (0,1)])
    q=g(np.arange(24)); B=np.array([g(r.integers(24,size=24)) for _ in range(3000)]); v='persists' if (q>=.5).all() else 'fades' if (q<1/3).all() else 'partly'
    same=[(B>=.5).all(1).mean(),(B<1/3).all(1).mean()]
    print(f"{f:15s} F ratio {q[0]:.2f} {ci(B[:,0])} spread ratio {q[1]:.2f} {ci(B[:,1])} -> {v} | resamples: persists {same[0]:.2f} fades {same[1]:.2f} partly {1-sum(same):.2f}")
