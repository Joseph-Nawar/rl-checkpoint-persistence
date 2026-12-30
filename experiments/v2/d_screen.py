import sys,time; from fate_dqn import *
N=int(sys.argv[1]); t0=time.time(); S,l=advance(vinit(keys(1,n=N)),1); t1=time.time(); S,l2=advance(S,11); l=np.concatenate([l,l2],1); t2=time.time()
y,v=final(S,keys(2,n=N)); y0,_=final(vinit(keys(1,n=N)),keys(3,n=N))
print(f"{TASK} UPD={T} LR={LR} ENT={ENT} {SCHED}: first {t1-t0:.0f}s rest {t2-t1:.0f}s eval {time.time()-t2:.0f}s | random {y0.mean():.2f} final {y.mean():.2f} seed_sd {y.std(ddof=1):.2f} eval_se {v.mean()**.5:.2f} | curve {l[:,::max(1,T//8),0].mean(0).round(1)} | sorted {np.sort(y).round(1)}")
