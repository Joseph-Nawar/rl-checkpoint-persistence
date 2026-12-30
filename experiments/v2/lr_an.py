from persist_an import *
a,b=np.load('pe_breakout_const.npz'),np.load('pe_breakout_low.npz'); assert np.allclose(a['Lp'],b['Lp'],atol=1e-4); print('same parents confirmed')
r=np.random.default_rng(1)
for h in range(3):
    D=[]
    for _ in range(4000): i=r.integers(24,size=24); x,y=st(a['Y'][h][i],a['V'][h][i]),st(b['Y'][h][i],b['V'][h][i]); D.append((y[0]-x[0],y[1]-x[1]))
    D=np.array(D); x,y=st(a['Y'][h],a['V'][h]),st(b['Y'][h],b['V'][h]); print(f"{h+1}x full rate F={x[0]:.2f} sd={x[1]:.2f} mean={a['Y'][h].mean():.1f} | quarter rate F={y[0]:.2f} sd={y[1]:.2f} mean={b['Y'][h].mean():.1f} | dF {y[0]-x[0]:.2f} {ci(D[:,0])} dsd {y[1]-x[1]:.2f} {ci(D[:,1])} | same parents' fates correlate {np.corrcoef(a['Y'][h].mean(1),b['Y'][h].mean(1))[0,1]:.2f}")
