"""checks before freezing. World A: a lower rate ONLY slows learning (quarter arm at t = full arm at t/4). World B: all games share one slope. World C: extra spread kept."""
from confirm import *; r=np.random.default_rng(5); T=np.linspace(0,320,33)
def world(kind,N=80,M=3,slope_=.5,g3=1.46,noise=.17):
    m=lambda t:1+ (g3-1)*2.6*(1-np.exp(-t/170.)); a=r.normal(size=N)*.15; b=r.normal(size=N); s1=.15
    adv=lambda t:a*(1+(slope_*1.0-1)*np.clip((t-80)/240,-.33,1))[...]+b*.05*np.sqrt(max(t,0)/320)
    dW=lambda:np.cumsum(r.normal(size=(33,N,M))*(noise/33**.5),0)
    def arm(tt,extra=0,W=None): return np.stack([m(t)+(adv(t)*(1+extra*t/80))[:,None]+W[int(round(t/10))]+r.normal(size=(N,M))*.04 for t in tt])
    f=arm(G,0,dW()); q=arm(G/4,0 if kind!='C' else .5,dW()); return f,q
from joblib import Parallel,delayed
def job(kind,s):
    global r; r=np.random.default_rng(s); f,q=world(kind); p,lo,hi,se=summarise(f,q,nb=400,seed=s); return p[2],lo[2]>0,hi[2]<0,lo[0],hi[0],p[0],se[0],p[1],se[1]
A=np.array(Parallel(5)(delayed(job)('A',s) for s in range(400)),float); C=np.array(Parallel(5)(delayed(job)('C',s) for s in range(200)),float)
print('A only slowing: mean matched-progress estimate %.3f, false "keeps more spread" %.3f, false "less" %.3f'%tuple(A[:,:3].mean(0))); print('C extra spread kept: estimate %.3f detected %.2f'%tuple(C[:,:2].mean(0)))
t=np.median(A[:,5]); print('slope interval covers its true centre %.2f'%((A[:,3]<t)&(t<A[:,4])).mean()); P=[[hetero(A[i:i+4,j],A[i:i+4,j+1])[1] for j in (5,7)] for i in range(0,400,4)]; print('B equal slopes in 4 games: false heterogeneity absolute %.2f proportional %.2f both %.2f'%(*(np.array(P)<.05).mean(0),(np.array(P)<.05).all(1).mean()))
