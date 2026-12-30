"""known truth: final = vis + hid + within + evalnoise; the curve reveals 'vis' through noise-free slope. checks bias, coverage, false-support rate"""
from analyse import *
def make(r,fv,fh,NT=120,N=40,M=5,ev=.05):
    def runs(n):
        v,h=r.normal(size=n)*fv**.5,r.normal(size=n)*fh**.5; c=np.linspace(0,1,40)[None]*(2+v[:,None])+r.normal(size=(n,40))*.15; L=np.zeros((n,120,9)); L[:,:40,0]=c; return v+h,L
    m,Lt=runs(NT); s=(1-fv-fh)**.5; Yt=m+r.normal(size=NT)*(s*s+ev)**.5; m,Lp=runs(N); return Lt,Yt,Lp,m[:,None]+r.normal(size=(N,M))*(s*s+ev)**.5,np.full((N,M),ev)
MODELS.pop('forest'); MODELS.pop('boost'); r=np.random.default_rng(0)
for fv,fh in ((.6,0),(.3,.3),(.1,.5),(0.,0.),(.25,.2)):
    A=[]
    for _ in range(60):
        Lt,Yt,Lp,Y,V=make(r,fv,fh); Xt,Xp=feats(Lt,40,0),feats(Lp,40,0); k=min(('ridge','gp','mean'),key=lambda k:np.mean((cross_val_predict(MODELS[k](),Xt,Yt,cv=5)-Yt)**2)); p=MODELS[k]().fit(Xt,Yt).predict(Xp)
        F,H=FH(Y,V,p); B=boot(Y,V,p,300); lo,hi=np.percentile(B[:,1],[2.5,97.5]); fl,fu=np.percentile(B[:,0],[2.5,97.5]); A.append((F,H,lo<=fh<=hi,fl<=fv+fh<=fu,F>.4 and F-H<F/2 and lo>.1))
    a=np.mean(np.array(A,float),0); print(f"true F={fv+fh:.2f} H={fh:.2f} | mean F={a[0]:.2f} H={a[1]:.2f} | coverage H={a[2]:.2f} F={a[3]:.2f} | supports={a[4]:.2f}")
