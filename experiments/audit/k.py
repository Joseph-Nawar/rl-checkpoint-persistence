from fate import *
S=vinit(keys(1,n=2)); print(TASK,[jax.tree_util.keystr(k) for k,x in jax.tree_util.tree_flatten_with_path(S['es'])[0] if 'key' in jax.tree_util.keystr(k).lower() or 'rng' in jax.tree_util.keystr(k).lower()])
