"""independent estimators: loops / U-statistics / one-way ANOVA, no code shared with analyse.FH; plus data and leak checks"""
import sys,numpy as np,itertools; sys.path.insert(0,'.'); import analyse as A
def ind(Y,V,p):
    N,M=Y.shape; prs=list(itertools.combinations(range(M),2)); within=np.mean([np.mean([(Y[i,a]-Y[i,b])**2/2 for a,b in prs]) for i in range(N)])
    # between: products of DIFFERENT copies, so within-run and evaluation noise cancel in expectation
    g=[np.mean([(Y[i,a]-Y[j,a2])*(Y[i,b]-Y[j,b2]) for (a,b) in prs for (a2,b2) in prs])/2 for i,j in itertools.combinations(range(N),2)] if N*M<130 else None
    mu=Y.mean(1); SSB=M*((mu-Y.mean())**2).sum()/(N-1); b=(SSB-within)/M
    h=np.mean([np.mean([(Y[i,a]-p[i])*(Y[i,c]-p[i]) for a,c in prs]) for i in range(N)]); tot=b+within-V.mean(); return b/tot,h/tot
for f in ('snake','seaquest','lava','space','breakout','dq_breakout','dq_snake'):
    z=np.load(f+'.npz'); Xt,Xp=A.feats(z['Lt'],40,0),A.feats(z['Lp'],40,0); k,_=A.pick(Xt,z['Yt']); p=A.MODELS[k]().fit(Xt,z['Yt']).predict(Xp); Y,V=z['Y'][1],z['V'][1]
    a,b=A.FH(Y,V,p),ind(Y,V,p); w=Y.var(1,ddof=1).mean(); bv=Y.mean(1).var(ddof=1)-w/Y.shape[1]
    bad=z['Lt'].copy(); bad[:,40:]=1e9; same=np.array_equal(A.feats(bad,40,1),A.feats(z['Lt'],40,1))
    C=np.concatenate([z['Lt'][:,:40,0],z['Lp'][:,:40,0]]); dup=len(C)-len(np.unique(C,axis=0))
    print(f"{f:12s} F,H mine {a[0]:.4f} {a[1]:.4f} independent {b[0]:.4f} {b[1]:.4f} | between {bv:.3g} within-true {w-V.mean():.3g} eval {V.mean():.3g} | bias^2 of predictor/total {(p.mean()-Y.mean())**2/(bv+w-V.mean()):.3f} | features ignore future {same} | duplicate runs {dup} | train return end {z['Lt'][:,-5:,0].mean():.2f} eval end {z['Yt'].mean():.2f} | original run in copies' range {np.mean([(Y[i].min()<=z['Yp'][i]<=Y[i].max()) for i in range(40)]):.2f} (expect ~.67)")
