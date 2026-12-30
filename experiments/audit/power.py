"""power of the original rule (H bound including predictor fitting) for DQN. Total variance and evaluation noise from observed DQN Breakout; fitting sd scales as 1/sqrt(training runs)"""
import numpy as np; r=np.random.default_rng(0); within,ev,btw=.766,.23,.476; T=within+btw
def sim(N,M,F,vis,NT,E=128,S=600,B=300,heavy=False):
    e=ev/T*128/E; w=1-F; a=np.zeros(3); fs=.10*(120/NT)**.5
    for _ in range(S):
        z=(lambda s:r.standard_t(5,s)*(3/5)**.5) if heavy else (lambda s:r.normal(size=s)); v=z(N)*(F*vis)**.5; mu=v+z(N)*(F*(1-vis))**.5; Y=mu[:,None]+z((N,M))*(w+e)**.5; p=v+r.normal()*0
        q=Y.var(1,ddof=1); m=Y.mean(1); i=np.vstack([np.arange(N),r.integers(N,size=(B,N))]); W=q[i].mean(1); b=m[i].var(1,ddof=1)-W/M; t=b+W-e; f=b/t; h=(((m-p)**2)[i].mean(1)-W/M)/t
        off=r.normal()*fs; h0=h[0]+off; hb=h[1:]+off+r.normal(size=B)*fs; lo=np.percentile(hb,2.5); fl,fu=np.percentile(f[1:],[2.5,97.5]); a+=[f[0]>.4 and f[0]-h0<f[0]/2 and lo>.1, fu<.4, fl>.4]
    return a/S
print('chance the rule SUPPORTS / interval for F wholly below 0.40 / wholly above 0.40   (one fifth of the fixed part visible)')
for N,M,NT in ((40,5,120),(60,5,120),(80,5,120),(80,4,160),(120,4,160)):
    print(f"parents {N:3d} copies {M} curve runs {NT} | "+' | '.join(f"F={F}: "+'/'.join(f'{x:.2f}' for x in sim(N,M,F,.2,NT)) for F in (.2,.38,.5,.6,.75,.9)),flush=True)
print('heavy tails, 80x5x120, F=.5/.6:',sim(80,5,.5,.2,120,heavy=True),sim(80,5,.6,.2,120,heavy=True)); print('evaluation 512 episodes, 80x5, F=.5:',sim(80,5,.5,.2,120,E=512))
# precision of the observed verdicts: was the PPO design powered?
