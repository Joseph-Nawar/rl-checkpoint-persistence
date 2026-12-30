from dqn3 import *
import math,time
S=jax.eval_shape(init,jax.random.PRNGKey(0)); m=sum(math.prod(x.shape)*x.dtype.itemsize for x in jax.tree.leaves(S))/1e6
t=time.time(); S=vinit(keys(1,n=40)); S,_=advance(S,1); a=time.time()-t; t=time.time(); S,_=advance(S,2); b=(time.time()-t)/2; print(TASK,f"{m:.0f} MB per run, {m*40/1000:.1f} GB per batch of 40 (80 states held for copying: {m*80/1000:.1f} GB) | first chunk {a:.0f}s, then {b:.1f}s per 1/12 of training for 40 runs => {12*b/40:.1f} s per full run",flush=True)
