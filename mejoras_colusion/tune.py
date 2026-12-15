import numpy as np, pandas as pd
from lib import *
rows=[]
for scen in ["cover","mixto"]:
  for seed in range(3):
    mk,nb,y,r=simular(seed,scen,0.7); F=features(r,mk)
    for exp in ["E1s E1 segmentado","E2 +CVall+RD","E3b +asim+curtosis"]:
      cols,seg=EXP[exp]; X=prep(F,cols,seg); g0=1/(X.shape[1]*X.var())
      for gm in [0.1,0.3,1,3,10]:
        for nu in [0.03,0.1]:
          s=-OneClassSVM(nu=nu,gamma=g0*gm).fit(X).decision_function(X)
          rows.append(dict(scen=scen,exp=exp,gamma_x=gm,nu=nu,**evalua(y,s)))
d=pd.DataFrame(rows).groupby(["scen","exp","gamma_x","nu"])[["roc","pr","prec"]].mean().round(3)
print(d.unstack("gamma_x")["roc"].to_string())
d.reset_index().to_csv("tune_ocsvm.csv",index=False)
