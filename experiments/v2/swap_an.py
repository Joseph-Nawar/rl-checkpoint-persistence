import sys; from analyse import *
r=np.random.default_rng(0)
for f in sys.argv[1:]:
    s=np.load('sw_'+f+'.npz'); z=np.load(f+'.npz'); Y=z['Y'][1]; w=Y.var(1,ddof=1).mean()/5; rel=1-w/Y.mean(1).var(ddof=1); mu=Y.mean(1); m=mu.mean()+rel*(mu-mu.mean())   # shrink donor fates for measurement error
    print('##',f,'reliability of donor fates %.2f'%rel)
    for k in [k for k in s.files if not k.endswith('|j')]:
        y=s[k].mean(0); j=s[k+'|j']; X=lambda i:np.c_[m[i],m[j[i]],np.ones(len(i))]; c=np.linalg.lstsq(X(np.arange(40)),y,rcond=None)[0]; B=np.array([np.linalg.lstsq(X(i),y[i],rcond=None)[0] for i in r.integers(40,size=(4000,40))])
        print(f"  {k:22s} donor of part {c[0]:5.2f} {ci(B[:,0])}  donor of rest {c[1]:5.2f} {ci(B[:,1])}  mean {y.mean():.2f} (intact {mu.mean():.2f})")
