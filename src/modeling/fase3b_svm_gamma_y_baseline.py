"""
Fase 3b - Mejora propuesta: calibrar el One-Class SVM y agregar una regla simple de linea base.

Motivo: en experimentos con licitaciones simuladas (ver mejoras_colusion/), el SVM con
gamma='scale' rindio mal (AUC<0.5 en varios escenarios) y con gamma ~0.1x scale igualo a
Isolation Forest. Este script NO usa etiquetas: mide como cambian las alertas al variar
gamma/nu y cuanto coinciden con Isolation Forest y con la regla simple "CV de perdedoras bajo".

Uso:
    python src/modeling/fase3b_svm_gamma_y_baseline.py          # usa data/features/med_signals_model.parquet
    python src/modeling/fase3b_svm_gamma_y_baseline.py --demo   # datos aleatorios, solo prueba que corre
Salida: results/tables/fase3b_gamma_svm.csv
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
OUT = BASE_DIR / "results" / "tables" / "fase3b_gamma_svm.csv"
FEATURES = ["log_spread_rob_mfinal", "cv_rob_mfinal_clip", "log_n_ofertas"]
N_FIT, Q = 20_000, 0.02
GAMMA_MULT = [0.1, 0.3, 1.0, 3.0]
NUS = [0.02, 0.05, 0.10]


def top_set(score, q=Q):
    k = max(1, int(round(len(score) * q)))
    return set(np.argpartition(score, -k)[-k:])


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0


def cargar(demo: bool) -> pd.DataFrame:
    if demo:
        rng = np.random.default_rng(0)
        n = N_FIT
        return pd.DataFrame({
            FEATURES[0]: rng.normal(size=n),
            FEATURES[1]: rng.normal(size=n),
            FEATURES[2]: rng.normal(1.5, 0.3, size=n),
        })
    df = pd.read_parquet(FEATURES_PATH)
    df = df[df["flag_posible_error_unidad"] == 0]
    if "log_n_ofertas" not in df:
        df["log_n_ofertas"] = np.log(df["n_ofertas"].clip(lower=1))
    return df.sample(n=min(N_FIT, len(df)), random_state=42).reset_index(drop=True)


def main():
    df = cargar("--demo" in sys.argv)
    X = StandardScaler().fit_transform(df[FEATURES].to_numpy(dtype=np.float64))
    g0 = 1.0 / (X.shape[1] * X.var())  # equivale a gamma='scale'

    s_if = -IsolationForest(n_estimators=200, max_samples=256, random_state=42, n_jobs=-1).fit(X).decision_function(X)
    top_if = top_set(s_if)
    s_rule = -df["cv_rob_mfinal_clip"].to_numpy()  # regla simple: CV de perdedoras bajo
    top_rule = top_set(s_rule)
    top_svm_ref = top_set(-OneClassSVM(nu=0.02, gamma="scale").fit(X).decision_function(X))

    rows = []
    for nu in NUS:
        for gm in GAMMA_MULT:
            s = -OneClassSVM(kernel="rbf", nu=nu, gamma=g0 * gm).fit(X).decision_function(X)
            t = top_set(s)
            rows.append({
                "nu": nu, "gamma_x_scale": gm,
                "jaccard_vs_IF": round(jaccard(t, top_if), 4),
                "jaccard_vs_regla_CV_bajo": round(jaccard(t, top_rule), 4),
                "jaccard_vs_SVM_actual": round(jaccard(t, top_svm_ref), 4),
                "alertas_fuertes_con_IF": len(t & top_if),
            })
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    print(f"IF vs regla simple (Jaccard top {Q:.0%}): {jaccard(top_if, top_rule):.4f}")


if __name__ == "__main__":
    main()
