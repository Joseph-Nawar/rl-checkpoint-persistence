import os
from fate_dqn import *
S=jax.eval_shape(init,jax.random.PRNGKey(0)); import math
print('buffer MB per run',sum(math.prod(x.shape)*x.dtype.itemsize for x in jax.tree.leaves(S['bf']))/1e6)
# batchwise fork must equal the original fork
S=vinit(keys(1,3,n=2)); K=keys(1,5,4,n=4); A=fork(S,np.arange(2),2,K); same=True
for b in range(2):
    i=np.repeat(np.arange(2),2)[b*2:(b+1)*2]; B=jax.tree.map(lambda x:x[i],S); B['k']=K[b*2:(b+1)*2]
    same&=all(bool((np.asarray(x)==np.asarray(y)).all()) for x,y in zip(jax.tree.leaves(jax.tree.map(lambda x:x[b*2:(b+1)*2],A)),jax.tree.leaves(B)))
print('batchwise copies identical to original:',same)
