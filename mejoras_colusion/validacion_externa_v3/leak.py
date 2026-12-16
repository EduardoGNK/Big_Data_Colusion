import numpy as np, pandas as pd, re, warnings; warnings.filterwarnings("ignore")
import val_ext as v
v.SEEDS=range(10); v.B=60
def firms_of(d): return d.idfirm_.astype(str).str.findall(r"\d+").map(lambda l:[int(x) for x in l]).tolist()
def overlap_stats(country):
    d,y,grp=v.load(country); F=firms_of(d); ok=np.array([len(f)==3 for f in F])
    res=[]
    for seed in range(10):
        part=v.split(grp,seed); tr=set(); 
        trf=set(x for i in np.where(part<2)[0] if ok[i] for x in F[i])
        te=[i for i in np.where(part==2)[0] if ok[i]]
        res.append(np.mean([any(x in trf for x in F[i]) for i in te]) if te else np.nan)
    return ok.mean(), np.nanmean(res)
for c in ["Japon","Suiza"]:
    p3,sh=overlap_stats(c); print(f"{c}: filas con tripleta={p3:.2f} | filas de prueba que comparten alguna empresa con entrenamiento/calibracion (split por empresa minima)={sh:.2f}")
# split estricto: sin empresas compartidas
def make_split(country):
    d,y,grp=v.load(country); F=firms_of(d); keep=np.array([len(f)==3 for f in F])
    def split(g,seed,fr=(.5,.2,.3)):
        rng=np.random.default_rng(seed); allf=np.unique([x for f in F for x in f]); rng.shuffle(allf)
        n=len(allf); a=int(fr[0]*n); b=int((fr[0]+fr[1])*n)
        side={f:0 for f in allf[:a]}; side.update({f:1 for f in allf[a:b]}); side.update({f:2 for f in allf[b:]})
        part=np.full(len(F),-1)
        for i,f in enumerate(F):
            if not keep[i]: continue
            s=set(side[x] for x in f)
            if len(s)==1: part[i]=s.pop()
        return part
    return split,keep
for c in ["Japon","Suiza"]:
    sp,keep=make_split(c); v.split=sp
    d,y,grp=v.load(c)
    # restringir a tripletas
    import types
    sizes=[ (sp(grp,s)==i).sum() for s in range(2) for i in range(3)]
    print(c,"tamanos (tr,ca,te) semillas 0,1:",sizes,"| descartadas por empresas mixtas ~",int((sp(grp,0)==-1).sum()))
    v.main(c); import os
    for ext in ["resumen","seeds","boot"]: os.replace(f"res_{c}_{ext}.csv",f"strict_{c}_{ext}.csv")
