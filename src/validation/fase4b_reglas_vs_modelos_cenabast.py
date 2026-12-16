r"""
Fase 4b (PROPUESTA, no integrada a main) - Reglas simples vs One-Class SVM / Isolation Forest con casos chilenos.

Usa los scores YA calculados en Fase 3 (no reentrena nada) y, si existe, los indicadores de Fase 2b.
Etiquetas DEBILES: item de Cenabast 2011-2013 cuyo ADJUDICATARIO es uno de los laboratorios sancionados
(TDLC 165/2018 y 172/2020: SANDERSON, BIOSANO, FRESENIUS, BAXTER). Que un laboratorio sancionado gane un item
NO prueba que ese item fuera manipulado. Se reporta recall/AUC como evidencia de plausibilidad, no como precision real.

Comparaciones (negativos): (A) resto de Cenabast 2011-2013; (B) Cenabast 2014-2015 (post-cartel); (C) resto de ONU 51 2011-2013.
Metricas: ROC-AUC, PR-AUC, precision@5% (mismo presupuesto), IC95% por bootstrap de conglomerados (codigo_externo).

Uso:
    .\.venv\Scripts\python.exe src/validation/fase4b_reglas_vs_modelos_cenabast.py
    --demo   usa datos simulados para comprobar que corre
Salida: results/tables/fase4b_reglas_vs_modelos_cenabast.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SCORES = BASE_DIR / "results" / "models" / "scores_universo.parquet"
EXTRA = BASE_DIR / "data" / "features" / "med_indicadores_adicionales.parquet"
PMAP = BASE_DIR / "data" / "private_keys" / "proveedores_map.parquet"
OUT = BASE_DIR / "results" / "tables" / "fase4b_reglas_vs_modelos_cenabast.csv"
LABS = ("SANDERSON", "BIOSANO", "FRESENIUS", "BAXTER")
B, Q = 300, 0.05


def pct(a): return pd.Series(a).rank(pct=True).to_numpy()


def cargar(demo):
    if demo:
        rng = np.random.default_rng(0); n = 6000
        df = pd.DataFrame({"codigo_externo": [f"L{i//3}" for i in range(n)], "codigo_item": range(n),
                           "year": rng.choice([2011, 2012, 2013, 2014, 2015], n), "es_cenabast": rng.random(n) < 0.3,
                           "onu2": "51", "cv_rob_mfinal_clip": rng.normal(size=n), "log_spread_rob_mfinal": rng.normal(size=n),
                           "pct_ocsvm": rng.random(n), "pct_if": rng.random(n), "prov_ganador_hmac": rng.choice(list("abcdefgh"), n)})
        df["es_cenabast"] = df.es_cenabast.astype(int); df["cv_total"] = rng.random(n); df["rd"] = rng.random(n)
        sanc = {"a", "b"}; return df, sanc
    df = pd.read_parquet(SCORES)
    if EXTRA.exists():
        df = df.merge(pd.read_parquet(EXTRA)[["codigo_externo", "codigo_item", "cv_total", "rd"]], on=["codigo_externo", "codigo_item"], how="left")
    pm = pd.read_parquet(PMAP); pm["n"] = pm["nombre_proveedor_raw"].fillna("").str.upper()
    sanc = set(pm.loc[pm["n"].str.contains("|".join(LABS)), "prov_hmac"])
    return df, sanc


def metricas(y, s):
    k = max(1, int(round(Q * len(y)))); top = np.argsort(-s, kind="stable")[:k]
    return roc_auc_score(y, s), average_precision_score(y, s), y[top].mean()


def evaluar(d, escenario, rows):
    y = d["y"].to_numpy(int)
    if y.sum() < 5 or y.sum() == len(y): return
    cvb = d["cv_rob_mfinal_clip"].to_numpy(float); low = cvb <= np.nanmedian(cvb)
    S = {"Regla: CV perdedoras bajo": -cvb,
         "Regla: spread bajo": -d["log_spread_rob_mfinal"].to_numpy(float),
         "Regla: spread alto": d["log_spread_rob_mfinal"].to_numpy(float),
         "OCSVM bilateral (Fase 3)": d["pct_ocsvm"].to_numpy(float), "IF bilateral (Fase 3)": d["pct_if"].to_numpy(float)}
    o = lambda s: np.where(low, s, np.nanmin(s) - 1)
    S["OCSVM orientado"] = o(S["OCSVM bilateral (Fase 3)"]); S["IF orientado"] = o(S["IF bilateral (Fase 3)"])
    a, b = pct(S["OCSVM orientado"]), pct(S["IF orientado"])
    S["Ensamble orientado (interseccion)"] = np.minimum(a, b) + 1e-6 * (a + b)
    a2, b2 = pct(S["OCSVM bilateral (Fase 3)"]), pct(S["IF bilateral (Fase 3)"])
    S["Ensamble bilateral (interseccion, Fase 3)"] = np.minimum(a2, b2) + 1e-6 * (a2 + b2)
    for c, nm in [("cv_total", "CV total"), ("rd", "Relative Distance")]:
        if c in d and d[c].notna().mean() > 0.5:
            v = d[c].fillna(d[c].median()).to_numpy(float)
            S[f"Regla: {nm} bajo"] = -v; S[f"Regla: {nm} alto"] = v
    u, inv = np.unique(d["codigo_externo"].to_numpy(), return_inverse=True); idx = [np.where(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(7); bs = {m: [] for m in S}
    for _ in range(B):
        ii = np.concatenate([idx[p] for p in rng.integers(0, len(u), len(u))])
        if not 0 < y[ii].sum() < len(ii): continue
        for m, s in S.items(): bs[m].append(metricas(y[ii], s[ii]))
    for m, s in S.items():
        r, p, pr = metricas(y, s); bb = np.array(bs[m]); lo, hi = np.percentile(bb, 2.5, axis=0), np.percentile(bb, 97.5, axis=0)
        rows.append(dict(escenario=escenario, n=len(y), positivos=int(y.sum()), metodo=m, roc=r, roc_lo=lo[0], roc_hi=hi[0],
                         pr=p, pr_lo=lo[1], pr_hi=hi[1], prec5=pr, prec5_lo=lo[2], prec5_hi=hi[2]))


def main():
    df, sanc = cargar("--demo" in sys.argv)
    df = df[df["cv_rob_mfinal_clip"].notna() & df["log_spread_rob_mfinal"].notna()].copy()
    pos = (df["es_cenabast"] == 1) & (df["year"] <= 2013) & df["prov_ganador_hmac"].isin(sanc)
    rows = []
    for nm, neg in [("A: vs resto Cenabast 2011-13", (df.es_cenabast == 1) & (df.year <= 2013)),
                    ("B: vs Cenabast 2014-15 (post-cartel)", (df.es_cenabast == 1) & (df.year >= 2014)),
                    ("C: vs resto ONU 51 2011-13", (df.onu2.astype(str) == "51") & (df.es_cenabast == 0) & (df.year <= 2013))]:
        d = df[pos | neg].copy(); d["y"] = pos[d.index].astype(int)
        evaluar(d, nm, rows)
    R = pd.DataFrame(rows); OUT.parent.mkdir(parents=True, exist_ok=True)
    if "--demo" not in sys.argv: R.to_csv(OUT, index=False)
    pd.set_option("display.width", 220)
    print(R[["escenario", "metodo", "n", "positivos", "roc", "pr", "prec5"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
