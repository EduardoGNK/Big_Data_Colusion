"""Validacion externa (Imhof-Wallimann). Detectores sin etiquetas; etiquetas solo para calibrar (split calib) y evaluar (split test).
Particion por grupo (cartel / empresa), 10 semillas, IC95% con bootstrap por conglomerados."""
import sys, re, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score
DS="/tmp/claude-0/s/855439353445/scratchpad/ds/imhof/"
SEEDS=range(10); BUDGET=0.05; B=100; SVM_TRAIN_CAP=5000
GRID=[(gm,nu) for gm in (0.03,0.1,0.3,1.0) for nu in (0.02,0.05,0.10)]

def load(country):
    f={"Italia":"Italiandata","Japon":"Japanesedata","Suiza":"Swissdata"}[country]
    d=pd.read_csv(DS+f+".csv").replace([np.inf,-np.inf],np.nan).dropna(subset=["median3cvbid","median3Diffperc","cartelperiod"]).reset_index(drop=True)
    y=d.cartelperiod.to_numpy(int)
    if country=="Italia":
        # idfirm_ en Italia identifica al cartel (0 = sin cartel): NUNCA se usa como variable; solo para agrupar
        cid=d.idfirm_.fillna(0).astype(int).to_numpy()
        grp=np.where(cid>0, cid, 1000+np.arange(len(d)))      # no-cartel: cada fila independiente
    else:
        firms=d.idfirm_.astype(str).str.findall(r"\d+").map(lambda l:[int(x) for x in l])
        grp=firms.map(lambda l:min(l) if l else -1).to_numpy()      # conglomerado = menor id de empresa de la coalicion
    return d, y, grp

def rk(a, ref): # percentil empirico respecto a una muestra de referencia
    r=np.sort(ref); return np.searchsorted(r,a,side="right")/len(r)

def metrics(y,s,q=BUDGET):
    k=max(1,int(round(q*len(y)))); top=np.argsort(-s,kind="stable")[:k]
    tp=y[top].sum(); P=tp/k; R=tp/max(1,y.sum()); F=2*P*R/(P+R) if P+R>0 else 0
    ok=0<y.sum()<len(y)
    return dict(roc=roc_auc_score(y,s) if ok else np.nan, pr=average_precision_score(y,s) if ok else np.nan, prec=P, rec=R, f1=F)

def split(grp, seed, fr=(.5,.2,.3)):
    rng=np.random.default_rng(seed); u=np.unique(grp); rng.shuffle(u)
    n=len(u); a=int(fr[0]*n); b=int((fr[0]+fr[1])*n)
    part={g:0 for g in u[:a]}; part.update({g:1 for g in u[a:b]}); part.update({g:2 for g in u[b:]})
    return np.array([part[g] for g in grp])

def feats(d):
    cv=np.log1p(d.median3cvbid.clip(lower=0).to_numpy()); dp=np.log1p(d.median3Diffperc.clip(lower=0).to_numpy())
    return cv, dp

def run_seed(d,y,grp,seed):
    cv,dp=feats(d); part=split(grp,seed); tr,ca,te=[np.where(part==i)[0] for i in range(3)]
    # estandarizacion solo con entrenamiento
    mu=np.array([cv[tr].mean(),dp[tr].mean()]); sd=np.array([cv[tr].std(),dp[tr].std()])
    X=(np.column_stack([cv,dp])-mu)/sd
    med_cv=np.median(cv[tr])
    S={}   # nombre -> score para TODAS las filas
    S["R1 CV bajo"]=-cv
    # R2: spread, direccion elegida en calibracion
    dirs={}
    for nm,sgn in [("alto",1),("bajo",-1)]:
        dirs[nm]=average_precision_score(y[ca],sgn*dp[ca]) if 0<y[ca].sum()<len(ca) else 0
    sgn=1 if dirs["alto"]>=dirs["bajo"] else -1
    S["R2 spread (dir. calib.)"]=sgn*dp; S["R2a spread alto"]=dp; S["R2b spread bajo"]=-dp
    S["R3 CV bajo + spread"]=0.5*(rk(-cv,-cv[tr])+rk(sgn*dp,sgn*dp[tr]))
    S["R3b CV bajo + spread alto"]=0.5*(rk(-cv,-cv[tr])+rk(dp,dp[tr]))
    # detectores 2D y 1D (CV solo, ablacion)
    def fit_scores(Xm, cols_name):
        Xtr=Xm[tr]; sub=Xtr if len(Xtr)<=SVM_TRAIN_CAP else Xtr[np.random.default_rng(seed).choice(len(Xtr),SVM_TRAIN_CAP,replace=False)]
        g0=1/(Xm.shape[1]*sub.var())
        out={}
        # original (repo): nu=0.02, gamma=scale
        out["svm_orig"]=-OneClassSVM(nu=0.02,gamma="scale").fit(sub).decision_function(Xm)
        best=(-1,None)
        cache={}
        for gm,nu in GRID:
            s=-OneClassSVM(nu=nu,gamma=gm*g0).fit(sub).decision_function(Xm); cache[(gm,nu)]=s
        out["svm_grid"]=cache
        out["if"]=-IsolationForest(n_estimators=200,max_samples=256,random_state=seed,n_jobs=-1).fit(Xtr).decision_function(Xm)
        return out
    low=cv<=med_cv
    def orient(s): return np.where(low,s,s.min()-1.0)
    for tag,Xm in [("2D",X),("1D",X[:,[0]])]:
        o=fit_scores(Xm,tag)
        def pick(fn):   # mejor config de la grilla en calibracion (PR-AUC), con etiquetas de calib
            sc={k:(average_precision_score(y[ca],fn(v)[ca]) if 0<y[ca].sum()<len(ca) else 0) for k,v in o["svm_grid"].items()}
            return o["svm_grid"][max(sc,key=sc.get)]
        s_bi=pick(lambda v:v); s_or=pick(orient)
        S[f"{tag} SVM bilateral (original)"]=o["svm_orig"]
        S[f"{tag} SVM bilateral (calibrado)"]=s_bi
        S[f"{tag} SVM orientado (calibrado)"]=orient(s_or)
        S[f"{tag} IF bilateral"]=o["if"]; S[f"{tag} IF orientado"]=orient(o["if"])
        if tag=="2D":
            pe=lambda s:rk(s,s[tr])
            a,b=pe(orient(s_or)),pe(orient(o["if"]))
            S["2D Comb. orientada: promedio rangos"]=(a+b)/2
            S["2D Comb. orientada: interseccion (min)"]=np.minimum(a,b)+1e-6*(a+b)
            S["2D Comb. orientada: union (max)"]=np.maximum(a,b)+1e-6*(a+b)
            c,e=pe(s_bi),pe(o["if"])
            S["2D Comb. bilateral: promedio rangos"]=(c+e)/2
            S["2D Comb. bilateral: interseccion (min)"]=np.minimum(c,e)+1e-6*(c+e)
    return S, te, part

def boot(y_te,S_te,grp_te,rng):
    u,inv=np.unique(grp_te,return_inverse=True); idx_by=[np.where(inv==i)[0] for i in range(len(u))]
    res=[]
    for _ in range(B):
        pick=rng.integers(0,len(u),len(u)); ii=np.concatenate([idx_by[p] for p in pick])
        if 0<y_te[ii].sum()<len(ii): res.append({m:metrics(y_te[ii],s[ii]) for m,s in S_te.items()})
    return res

def main(country):
    d,y,grp=load(country); print(country,len(d),"prev=%.3f"%y.mean(),"grupos=",len(np.unique(grp)),flush=True)
    rows=[]; brows=[]
    for seed in SEEDS:
        S,te,part=run_seed(d,y,grp,seed); rng=np.random.default_rng(1000+seed)
        S_te={m:s[te] for m,s in S.items()}; y_te=y[te]
        for m,s in S_te.items(): rows.append(dict(pais=country,seed=seed,metodo=m,n_test=len(te),prev_test=y_te.mean(),**metrics(y_te,s)))
        for j,rr in enumerate(boot(y_te,S_te,grp[te],rng)):
            for m,v in rr.items(): brows.append(dict(metodo=m,seed=seed,rep=j,**v))
        print(" seed",seed,"ok",flush=True)
    R=pd.DataFrame(rows); BB=pd.DataFrame(brows)
    R.to_csv(f"res_{country}_seeds.csv",index=False); BB.to_csv(f"res_{country}_boot.csv",index=False)
    out=[]
    for m,g in R.groupby("metodo",sort=False):
        bg=BB[BB.metodo==m]; row=dict(pais=country,metodo=m)
        for k in ["roc","pr","prec","rec","f1"]:
            row[k]=g[k].mean(); row[k+"_lo"]=bg[k].quantile(.025); row[k+"_hi"]=bg[k].quantile(.975)
        out.append(row)
    pd.DataFrame(out).to_csv(f"res_{country}_resumen.csv",index=False)
if __name__=="__main__": main(sys.argv[1])
