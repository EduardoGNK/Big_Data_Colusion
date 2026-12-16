"""
Fase 3c - Metodologia mejorada (PROPUESTA; conserva intactos los resultados originales de Fase 3).

Que cambia respecto de Fase 3 (y por que, ver mejoras_colusion/):
  1) ORIENTACION: solo se consideran sospechosos los items con CV de perdedoras BAJO (lado de la mediana).
     En 3 datasets internacionales de carteles (Suiza, Italia, Japon) los detectores bilaterales rindieron
     entre azar y 0,8 de ROC-AUC y orientados ~0,85, igual que la regla simple.
  2) SVM CALIBRADO: gamma = 0,1 x 'scale' y nu = 0,05 (fijados a priori con esa evidencia; 'scale' rindio mal).
  3) REGLA SIMPLE "CV bajo" como linea base obligatoria: un modelo solo se justifica si la supera con datos chilenos.
  4) Solo 2 variables (spread, CV): el numero de oferentes no aporto en las pruebas.

Que NO cambia: Fase 3 original, sus scores y el modelo original (se calculan aqui solo como referencia).
Salidas: results/tables/fase3c_resumen_alertas.csv y results/models/scores_metodologia_mejorada.parquet
Uso:
    python src/modeling/fase3c_metodologia_mejorada.py          # usa data/features/med_signals_model.parquet
    python src/modeling/fase3c_metodologia_mejorada.py --demo   # datos simulados, solo prueba que corre
Advertencia: las alertas son prioridades de revision, no prueba de colusion; la mejora esta respaldada por
datos internacionales y simulados, NO validada aun con datos chilenos (ver fase4b).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

BASE_DIR = Path(__file__).resolve().parent.parent.parent
FEATURES_PATH = BASE_DIR / "data" / "features" / "med_signals_model.parquet"
OUT_TABLE = BASE_DIR / "results" / "tables" / "fase3c_resumen_alertas.csv"
OUT_SCORES = BASE_DIR / "results" / "models" / "scores_metodologia_mejorada.parquet"
SP, CV = "log_spread_rob_mfinal", "cv_rob_mfinal_clip"
N_FIT, CHUNK, SEEDS = 20_000, 200_000, [42, 101, 202, 303, 404]
BUDGETS = [0.01, 0.02, 0.05]


def pct(a):
    return pd.Series(a).rank(pct=True).to_numpy()


def top_mask(score, q):
    k = max(1, int(round(len(score) * q)))
    m = np.zeros(len(score), dtype=bool)
    m[np.argpartition(score, -k)[-k:]] = True
    return m


def jaccard(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def cargar(demo):
    if demo:
        rng = np.random.default_rng(0); n = 60_000
        return pd.DataFrame({"codigo_externo": [f"L{i // 3}" for i in range(n)], "codigo_item": np.arange(n),
                             SP: rng.normal(size=n), CV: rng.normal(size=n), "year": rng.choice(range(2011, 2016), n)})
    df = pd.read_parquet(FEATURES_PATH)
    if "flag_posible_error_unidad" in df:
        df = df[df["flag_posible_error_unidad"] == 0]
    return df.dropna(subset=[SP, CV]).reset_index(drop=True)


def puntuar_por_lotes(modelo, X):
    return np.concatenate([-modelo.decision_function(X[i:i + CHUNK]) for i in range(0, len(X), CHUNK)])


def main():
    df = cargar("--demo" in sys.argv)
    X_all = df[[SP, CV]].to_numpy(dtype=np.float64)
    idx = np.random.default_rng(42).choice(len(df), min(N_FIT, len(df)), replace=False)
    sc = StandardScaler().fit(X_all[idx]); X = sc.transform(X_all); X_fit = X[idx]
    g0 = 1.0 / (X_fit.shape[1] * X_fit.var())
    lado_bajo = df[CV].to_numpy() <= np.median(df[CV].to_numpy())
    orient = lambda s: np.where(lado_bajo, s, np.nanmin(s) - 1.0)

    # Referencia: modelos ORIGINALES de Fase 3 (nu=0.02, gamma='scale'), sin tocar
    svm_orig = puntuar_por_lotes(OneClassSVM(nu=0.02, gamma="scale").fit(X_fit), X)
    ifs = [puntuar_por_lotes(IsolationForest(n_estimators=200, max_samples=256, random_state=s, n_jobs=-1).fit(X_fit), X) for s in SEEDS]
    if_mean = np.mean(ifs, axis=0)
    # Mejorado
    svm_cal = puntuar_por_lotes(OneClassSVM(nu=0.05, gamma=0.1 * g0).fit(X_fit), X)
    S = {"regla_cv_bajo": -df[CV].to_numpy(),
         "ocsvm_original": svm_orig, "if_original": if_mean,
         "ocsvm_orientado": orient(svm_cal), "if_orientado": orient(if_mean)}
    a, b = pct(S["ocsvm_orientado"]), pct(S["if_orientado"])
    S["ensamble_orientado_interseccion"] = np.minimum(a, b) + 1e-6 * (a + b)
    a0, b0 = pct(svm_orig), pct(if_mean)
    S["ensamble_original_interseccion"] = np.minimum(a0, b0) + 1e-6 * (a0 + b0)

    rows = []
    for q in BUDGETS:
        M = {m: top_mask(s, q) for m, s in S.items()}
        for m, mk in M.items():
            r = dict(presupuesto=q, metodo=m, alertas=int(mk.sum()),
                     jaccard_vs_regla=round(jaccard(mk, M["regla_cv_bajo"]), 4),
                     jaccard_vs_ensamble_orientado=round(jaccard(mk, M["ensamble_orientado_interseccion"]), 4))
            if "year" in df:
                por_anio = df.assign(a=mk).groupby("year")["a"].mean()
                r["tasa_alerta_min_anio"], r["tasa_alerta_max_anio"] = round(por_anio.min(), 4), round(por_anio.max(), 4)
            rows.append(r)
    R = pd.DataFrame(rows)
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200); print(R[R.presupuesto == 0.02].to_string(index=False))
    if "--demo" in sys.argv:
        print("[demo] no se guardan archivos"); return
    R.to_csv(OUT_TABLE, index=False)
    out = df[[c for c in ["codigo_externo", "codigo_item", "year"] if c in df]].copy()
    for m, s in S.items():
        out[m] = s.astype("float32"); out["pct_" + m] = pct(s).astype("float32")
    OUT_SCORES.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_SCORES, index=False, compression="snappy")
    print("Guardado:", OUT_TABLE, OUT_SCORES)


if __name__ == "__main__":
    main()
