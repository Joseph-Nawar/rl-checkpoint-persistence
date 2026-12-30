# POST HOC: is H4 dependent on one game or on the normal approximation?
import sys; sys.path.insert(0,'.')
from confirm import *; import itertools
S={}
for g in GAMES:
    f=np.load(f'conf/{g}_full.npz')['Y']; r=np.random.default_rng(5); b=np.array([[slope(f[:,i]),prop(f[:,i])] for i in r.integers(80,size=(4000,80))]); S[g]=(np.log([slope(f),prop(f)]),np.nanstd(np.log(np.clip(b,1e-3,None)),0))
for drop in (None,)+GAMES:
    k=[g for g in GAMES if g!=drop]; print('drop',drop,'log-scale p abs/prop',[f'{hetero(np.array([S[g][0][j] for g in k]),np.array([S[g][1][j] for g in k]))[1]:.2g}' for j in (0,1)])
