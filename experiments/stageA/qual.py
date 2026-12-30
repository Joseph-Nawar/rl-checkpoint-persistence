import sys; import numpy as np
ref={'breakout':(.37,11.20),'snake':(.05,2.12),'seaquest':(.08,2.22)}; r=np.random.default_rng(0)
for n in sys.argv[1:]:
    z=np.load(f'qual_{n}.npz'); y,v,cap=z['eps']; g=z['greedy']; need=sum(ref[n])/2; L=z['L'][:,:,0]; d=L[:,100:120].mean(1)-L[:,20:40].mean(1); lo=np.percentile([d[r.integers(16,size=16)].mean() for _ in range(4000)],2.5); q=np.percentile(z['rand'][0],95)
    c=[np.median(y)>=need,(y>q).sum()>=14,lo>0,cap.mean()<.05,y.std(ddof=1)>=2*v.mean()**.5]
    print(f"{n}: median {np.median(y):.2f} (need {need:.2f}) {c[0]} | above untrained {(y>q).sum()}/16 {c[1]} | still improving {d.mean():.2f}, lower bound {lo:.2f} {c[2]} | at cap {cap.mean():.3f} {c[3]} | spread {y.std(ddof=1):.2f} vs eval error {v.mean()**.5:.2f} {c[4]} => {'QUALIFIES' if all(c) else 'DOES NOT QUALIFY'} | greedy median {np.median(g[0]):.2f}, at cap {g[2].mean():.3f} | scores {np.sort(y).round(2)}")
