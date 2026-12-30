"""post hoc. x = accumulated learning rate after the copy point (units: full-rate updates); same copy point (update 40) throughout"""
from persist_an import *
from scipy.stats import spearmanr
def dec(T,a,b): f=lambda u:u-u*u/(2*T); return f(b)-f(a)
g=lambda f,h:st(np.load(f)['Y'][h],np.load(f)['V'][h])[0]
for task,rows in {'breakout':[('pe_breakout_const.npz',lambda h:h-40,'constant'),('pe_breakout_low.npz',lambda h:(h-40)/4,'quarter'),('pe_breakout_decay.npz',lambda h:dec(360,40,h),'falling 3x')],'lava':[('pe_lava_const.npz',lambda h:h-40,'constant'),('pe_lava_decay.npz',lambda h:dec(360,40,h),'falling 3x')],'seaquest':[('pe_seaquest_const.npz',lambda h:h-40,'constant')]}.items():
    P=[(x(h),h-40,g(f,i),n) for f,x,n in rows for i,h in enumerate((120,240,360))]; z=np.load(task+'.npz'); P.append((dec(120,40,120),80,FH(z['Y'][1],z['V'][1],np.zeros(40))[0],'falling 1x'))
    print(task); [print(f"   accumulated {a:6.0f}  updates {b:4d}  F={c:.2f}  {n}") for a,b,c,n in sorted(P)]
    A=np.array([p[:3] for p in P]); print('   rank corr of F with accumulated rate %.2f, with training time %.2f'%(spearmanr(A[:,0],A[:,2])[0],spearmanr(A[:,1],A[:,2])[0]))
