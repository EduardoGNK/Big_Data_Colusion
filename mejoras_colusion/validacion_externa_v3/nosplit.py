"""Evaluacion SIN particion ni calibracion con etiquetas: hiperparametros fijos a priori, detectores ajustados sin etiquetas
sobre todo el conjunto; etiquetas solo para medir. Sin riesgo de fuga entre coaliciones. IC95% por bootstrap de conglomerados."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score
import val_ext as v
B=300; Q=0.05
def pct(s): return pd.Series(s).rank(pct=True).to_numpy()
def run(country, seeds=range(5)):
    d,y,grp=v.load(country)
    d2=pd.read_csv(v.DS+{"Italia":"Italiandata","Japon":"Japanesedata","Suiza":"Swissdata"}[country]+".csv").replace([np.inf,-np.inf],np.nan)
    d2=d2.dropna(subset=["median3cvbid","median3Diffperc","cartelperiod"]).reset_index(drop=True)
    cv=np.log1p(d2.median3cvbid.clip(lower=0)); dp=np.log1p(d2.median3Diffperc.clip(lower=0))
    rdn=d2.median3RDnorm.to_numpy(float); rd1=np.log1p(d2.median3RD1.clip(lower=0).to_numpy(float)); rda=np.log1p(d2.median3RDalter.clip(lower=0).to_numpy(float))
    rdn=np.nan_to_num(rdn,nan=np.nanmedian(rdn)); rd1=np.nan_to_num(rd1,nan=np.nanmedian(rd1)); rda=np.nan_to_num(rda,nan=np.nanmedian(rda))
    X=np.column_stack([cv,dp]); X=(X-X.mean(0))/X.std(0); low=cv.to_numpy()<=np.median(cv)
    S={}
    S["Regla: CV bajo"]=-cv.to_numpy()
    S["Regla: spread bajo (Diffperc)"]=-dp.to_numpy(); S["Regla: spread alto (Diffperc)"]=dp.to_numpy()
    S["Regla: RDnorm bajo"]=-rdn; S["Regla: RDnorm alto"]=rdn
    S["Regla: RD1 bajo"]=-rd1; S["Regla: RD1 alto"]=rd1
    S["Regla: RDalter bajo"]=-rda; S["Regla: RDalter alto"]=rda
    S["Regla: CV bajo + spread bajo"]=pct(-cv.to_numpy())+pct(-dp.to_numpy())
    S["Regla: CV bajo + RDnorm bajo"]=pct(-cv.to_numpy())+pct(-rdn)
    S["Regla: CV bajo + RDnorm alto"]=pct(-cv.to_numpy())+pct(rdn)
    sub=X if len(X)<=8000 else X[np.random.default_rng(0).choice(len(X),8000,replace=False)]
    g0=1/(2*sub.var()); 
    svm_o=-OneClassSVM(nu=0.02,gamma="scale").fit(sub).decision_function(X)
    svm=-OneClassSVM(nu=0.05,gamma=0.1*g0).fit(sub).decision_function(X)
    iff=np.mean([-IsolationForest(n_estimators=200,max_samples=256,random_state=s,n_jobs=-1).fit(X).decision_function(X) for s in seeds],axis=0)
    ori=lambda s:np.where(low,s,s.min()-1)
    S["SVM bilateral (original repo)"]=svm_o; S["SVM bilateral (gamma x0,1)"]=svm; S["SVM orientado (gamma x0,1)"]=ori(svm)
    S["IF bilateral"]=iff; S["IF orientado"]=ori(iff)
    a,b=pct(ori(svm)),pct(ori(iff))
    S["Ensamble orientado (promedio)"]=(a+b)/2; S["Ensamble orientado (interseccion)"]=np.minimum(a,b)+1e-6*(a+b)
    a2,b2=pct(svm),pct(iff); S["Ensamble bilateral (interseccion)"]=np.minimum(a2,b2)+1e-6*(a2+b2)
    # bootstrap por conglomerados
    grp_=grp; u,inv=np.unique(grp_,return_inverse=True); idx=[np.where(inv==i)[0] for i in range(len(u))]
    rng=np.random.default_rng(7); boots={m:[] for m in S}
    k_of=lambda n:max(1,int(round(Q*n)))
    def met(yy,s):
        k=k_of(len(yy)); top=np.argsort(-s,kind="stable")[:k]
        return roc_auc_score(yy,s),average_precision_score(yy,s),yy[top].mean()
    for _ in range(B):
        ii=np.concatenate([idx[p] for p in rng.integers(0,len(u),len(u))])
        if not 0<y[ii].sum()<len(ii): continue
        for m,s in S.items(): boots[m].append(met(y[ii],s[ii]))
    rows=[]
    for m,s in S.items():
        r,p,pr=met(y,s); bb=np.array(boots[m])
        lo=np.percentile(bb,2.5,axis=0); hi=np.percentile(bb,97.5,axis=0)
        rows.append(dict(pais=country,metodo=m,roc=r,roc_lo=lo[0],roc_hi=hi[0],pr=p,pr_lo=lo[1],pr_hi=hi[1],prec5=pr,prec_lo=lo[2],prec_hi=hi[2]))
    R=pd.DataFrame(rows); R.to_csv(f"nosplit_{country}.csv",index=False); return R,y.mean(),len(y),len(u)
pd.set_option("display.width",230); pd.set_option("display.max_rows",100)
for c in ["Japon","Italia","Suiza"]:
    R,prev,n,ng=run(c); print("=====",c,"n=",n,"prev=%.3f"%prev,"conglomerados=",ng)
    t=R.copy()
    for k,nm in [("roc","ROC"),("pr","PR")]: t[nm]=t.apply(lambda x:f"{x[k]:.2f} [{x[k+'_lo']:.2f},{x[k+'_hi']:.2f}]",axis=1)
    t["P@5%"]=t.apply(lambda x:f"{x.prec5:.2f} [{x.prec_lo:.2f},{x.prec_hi:.2f}]",axis=1)
    print(t[["metodo","ROC","PR","P@5%"]].to_string(index=False))
