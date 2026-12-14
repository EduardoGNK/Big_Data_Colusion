r"""
Fase 3: Modelamiento no supervisado y comparacion (One-Class SVM vs Isolation Forest)
en scikit-learn sobre data/features/med_signals_model.parquet.

Protocolo transparente (alineado con Seccion 4.4 y 4.5 del paper IEEE):
  - Universo limpio: items sin flag_posible_error_unidad (n ~ 330,400).
  - Features (mismas para ambos modelos):
      ['log_spread_rob_mfinal', 'cv_rob_mfinal_clip', 'log_n_ofertas']
    estandarizadas con StandardScaler.
  - Track A (Comparacion exacta 1-a-1 sin submuestreo en fit):
      Muestra estratificada de n = 20,000 items de ONU 51 (incluyendo 100% Cenabast ONU 51).
      Ambos modelos ajustan y puntuan exactamente las mismas 20,000 observaciones.
  - Track B (Scoring sobre todo el universo limpio, n ~ 330,400):
      Isolation Forest entrena y puntua sobre los 330,400 items (5 semillas).
      One-Class SVM (RBF exacto) entrena sobre submuestras estratificadas de 20,000 items
      (5 semillas para medir estabilidad del submuestreo) y puntua los 330,400 items.
  - Salidas (100% anonimizadas):
      results/models/scores_universo.parquet
      results/tables/tabla3_comparacion_modelos.csv
      results/tables/estabilidad_semillas_fase3.csv
      results/figures/fig3_comparacion_alertas.png

Uso:
    .\.venv\Scripts\python.exe src/modeling/fase3_modelamiento_comparacion.py
"""

import itertools
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent.parent
FEATURES_PATH = BASE_DIR / "data" / "features" / "med_signals_model.parquet"
MODELS_DIR = BASE_DIR / "results" / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"
FIGURES_DIR = BASE_DIR / "results" / "figures"

FEATURES = ["log_spread_rob_mfinal", "cv_rob_mfinal_clip", "log_n_ofertas"]
SEEDS = [42, 101, 202, 303, 404]  # 5 semillas (heuristica de trabajo)
BUDGETS = [0.01, 0.02, 0.05]      # q en {1%, 2%, 5%} (heuristica de trabajo)
N_FIT_OCSVM = 20_000              # Limite de ajuste exacto OCSVM (heuristica de trabajo)


def jaccard_top_q(score_a: np.ndarray, score_b: np.ndarray, q: float) -> dict:
    k = max(1, int(round(len(score_a) * q)))
    top_a = set(np.argpartition(score_a, -k)[-k:])
    top_b = set(np.argpartition(score_b, -k)[-k:])
    inter = len(top_a & top_b)
    union = len(top_a | top_b)
    return {
        "k_alertas": k,
        "consenso": inter,
        "solo_ocsvm": len(top_a - top_b),
        "solo_if": len(top_b - top_a),
        "jaccard": inter / union if union > 0 else 0.0,
    }


def estabilidad_entre_semillas(scores_dict: dict, q: float) -> dict:
    seeds = sorted(scores_dict.keys())
    jaccards = []
    spearmans = []
    for s1, s2 in itertools.combinations(seeds, 2):
        res = jaccard_top_q(scores_dict[s1], scores_dict[s2], q)
        jaccards.append(res["jaccard"])
        rho, _ = spearmanr(scores_dict[s1], scores_dict[s2])
        spearmans.append(float(rho))
    return {
        "jaccard_media": float(np.mean(jaccards)),
        "jaccard_std": float(np.std(jaccards)),
        "spearman_media": float(np.mean(spearmans)),
        "spearman_std": float(np.std(spearmans)),
    }


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("=== 1. CARGANDO TABLA DE SENALES ===")
    df_all = pd.read_parquet(FEATURES_PATH)
    df = df_all[df_all["flag_posible_error_unidad"] == 0].reset_index(drop=True)
    print(f"  Total filas en med_signals_model.parquet : {len(df_all):,}")
    print(f"  Universo limpio (sin error de unidad)    : {len(df):,}")
    print(f"    ONU 51 (Medicamentos): {(df['onu2'] == '51').sum():,} | ONU 42 (Insumos): {(df['onu2'] == '42').sum():,}")

    X_raw = df[FEATURES].to_numpy(dtype=np.float64)
    scaler_all = StandardScaler()
    X_all = scaler_all.fit_transform(X_raw)

    # ------------------------------------------------------------------
    # TRACK A: Comparacion exacta 1-a-1 en muestra ONU 51 (n = 20,000)
    # Incluye 100% de Cenabast ONU 51 + muestra estratificada por ano
    # ------------------------------------------------------------------
    print("\n=== 2. TRACK A: COMPARACION EXACTA 1-A-1 (ONU 51, n=20,000) ===")
    df_51 = df[df["onu2"] == "51"].copy()
    cena_idx = df_51.index[df_51["es_cenabast"] == 1].to_numpy()
    non_cena_idx = df_51.index[df_51["es_cenabast"] == 0].to_numpy()

    rng_a = np.random.default_rng(42)
    n_rest = min(N_FIT_OCSVM - len(cena_idx), len(non_cena_idx))
    sample_non_cena = rng_a.choice(non_cena_idx, size=n_rest, replace=False)
    idx_track_a = np.sort(np.concatenate([cena_idx, sample_non_cena]))

    X_a = StandardScaler().fit_transform(df.loc[idx_track_a, FEATURES].to_numpy(dtype=np.float64))
    print(f"  Muestra exacta Track A: {len(idx_track_a):,} items ONU 51 (incluye {len(cena_idx)} de Cenabast)")

    # One-Class SVM exacto sobre los 20,000 items (nu=0.02, gamma='scale')
    t_svm = time.perf_counter()
    ocsvm_a = OneClassSVM(kernel="rbf", nu=0.02, gamma="scale")
    ocsvm_a.fit(X_a)
    score_svm_a = -ocsvm_a.decision_function(X_a)  # mayor = mas inusual
    t_svm_a = time.perf_counter() - t_svm
    print(f"  One-Class SVM (exacto, n=20,000): {t_svm_a:.1f}s")

    # Isolation Forest sobre los mismos 20,000 items (5 semillas)
    scores_if_a = {}
    t_if_list = []
    for sd in SEEDS:
        ti = time.perf_counter()
        iso = IsolationForest(n_estimators=200, max_samples=256, contamination="auto", random_state=sd, n_jobs=-1)
        iso.fit(X_a)
        scores_if_a[sd] = -iso.decision_function(X_a)  # mayor = mas inusual
        t_if_list.append(time.perf_counter() - ti)
    score_if_a_ref = scores_if_a[SEEDS[0]]
    print(f"  Isolation Forest (exacto, n=20,000, 5 semillas): mediana {np.median(t_if_list):.2f}s/corrida")

    # Barrido breve de hiperparametros en Track A (sensibilidad de parametros)
    ocsvm_nu05 = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(X_a)
    score_svm_a_nu05 = -ocsvm_nu05.decision_function(X_a)
    iso_512 = IsolationForest(n_estimators=200, max_samples=512, random_state=42, n_jobs=-1).fit(X_a)
    score_if_a_512 = -iso_512.decision_function(X_a)

    # ------------------------------------------------------------------
    # TRACK B: Universo completo limpio (n ~ 330,400) con 5 semillas
    # ------------------------------------------------------------------
    print(f"\n=== 3. TRACK B: UNIVERSO COMPLETO LIMPIO (n={len(df):,}, 5 semillas) ===")
    scores_if_b = {}
    scores_svm_b = {}

    for sd in SEEDS:
        # Isolation Forest sobre TODO el universo
        t1 = time.perf_counter()
        iso_b = IsolationForest(n_estimators=200, max_samples=256, contamination="auto", random_state=sd, n_jobs=-1)
        iso_b.fit(X_all)
        scores_if_b[sd] = -iso_b.decision_function(X_all)
        dt_if = time.perf_counter() - t1

        # One-Class SVM ajustado en submuestra aleatoria de 20,000 y puntuando TODO el universo
        t2 = time.perf_counter()
        rng_b = np.random.default_rng(sd)
        sub_idx = rng_b.choice(len(X_all), size=N_FIT_OCSVM, replace=False)
        svm_b = OneClassSVM(kernel="rbf", nu=0.02, gamma="scale")
        svm_b.fit(X_all[sub_idx])
        scores_svm_b[sd] = -svm_b.decision_function(X_all)
        dt_svm = time.perf_counter() - t2

        print(f"  Semilla {sd}: IF={dt_if:.1f}s | OCSVM(fit 20k + score {len(X_all):,})={dt_svm:.1f}s", flush=True)

    # Promedio de scores entre las 5 semillas como ranking consenso por modelo
    score_if_mean = np.mean([scores_if_b[sd] for sd in SEEDS], axis=0)
    score_svm_mean = np.mean([scores_svm_b[sd] for sd in SEEDS], axis=0)

    # ------------------------------------------------------------------
    # TABLA 3: Comparacion formal entre modelos (Track A y Track B)
    # ------------------------------------------------------------------
    rows_t3 = []
    for track_name, s_svm, s_if in [
        ("Track A: Exacto ONU 51 (n=20,000)", score_svm_a, score_if_a_ref),
        (f"Track B: Universo completo (n={len(df):,})", score_svm_mean, score_if_mean),
        ("Track B (solo ONU 51 dentro del universo)",
         score_svm_mean[df["onu2"].to_numpy() == "51"],
         score_if_mean[df["onu2"].to_numpy() == "51"]),
    ]:
        rho, _ = spearmanr(s_svm, s_if)
        # Kendall en muestra de 20k si n > 25k para no demorar O(n log n) en 330k
        if len(s_svm) > 25_000:
            rng_k = np.random.default_rng(42)
            ki = rng_k.choice(len(s_svm), size=20_000, replace=False)
            tau, _ = kendalltau(s_svm[ki], s_if[ki])
        else:
            tau, _ = kendalltau(s_svm, s_if)

        for q in BUDGETS:
            jm = jaccard_top_q(s_svm, s_if, q)
            rows_t3.append({
                "track": track_name,
                "n_obs": len(s_svm),
                "q_pct": f"{q*100:.0f}%",
                "k_alertas": jm["k_alertas"],
                "consenso": jm["consenso"],
                "solo_ocsvm": jm["solo_ocsvm"],
                "solo_if": jm["solo_if"],
                "jaccard": round(jm["jaccard"], 4),
                "spearman_rho": round(float(rho), 4),
                "kendall_tau": round(float(tau), 4),
            })

    df_t3 = pd.DataFrame(rows_t3)
    df_t3.to_csv(TABLES_DIR / "tabla3_comparacion_modelos.csv", index=False)

    # Tabla de estabilidad entre 5 semillas + sensibilidad de hiperparametros
    rows_est = []
    for q in BUDGETS:
        est_if_a = estabilidad_entre_semillas(scores_if_a, q)
        est_if_b = estabilidad_entre_semillas(scores_if_b, q)
        est_svm_b = estabilidad_entre_semillas(scores_svm_b, q)
        rows_est.append({"modelo": "IF (Track A, n=20k)", "q_pct": f"{q*100:.0f}%", **{k: round(v, 4) for k, v in est_if_a.items()}})
        rows_est.append({"modelo": "IF (Track B, universo completo)", "q_pct": f"{q*100:.0f}%", **{k: round(v, 4) for k, v in est_if_b.items()}})
        rows_est.append({"modelo": "OCSVM (Track B, 5 submuestras 20k)", "q_pct": f"{q*100:.0f}%", **{k: round(v, 4) for k, v in est_svm_b.items()}})

    # Sensibilidad de hiperparametros en Track A (q=2%)
    j_svm_nu = jaccard_top_q(score_svm_a, score_svm_a_nu05, 0.02)["jaccard"]
    j_if_ms = jaccard_top_q(score_if_a_ref, score_if_a_512, 0.02)["jaccard"]
    df_est = pd.DataFrame(rows_est)
    df_est.to_csv(TABLES_DIR / "estabilidad_semillas_fase3.csv", index=False)

    # ------------------------------------------------------------------
    # Guardar scores anonimizados del universo completo para Fase 4
    # ------------------------------------------------------------------
    df_out = df[[
        "codigo_externo", "codigo_item", "year", "month", "onu2", "codigo_onu",
        "rubro2", "rubro3", "nombre_producto", "unidad_norm", "es_cenabast",
        "tipo_comprador", "tramo_monto", "n_ofertas", "estrato_ofertas",
        "gano_mas_barata", "uso_fallback_n2", "mercado_final", "mercado_n2",
        "b1", "b2", "precio_ganador_clp_const", "valor_total_ganador_clp_const",
        "spread", "cv_perdedoras", "log_spread_rob_mfinal", "cv_rob_mfinal_clip",
        "spread_rob_n2_clip", "cv_rob_n2_clip", "prov_ganador_hmac", "link",
    ]].copy()

    df_out["score_ocsvm"] = score_svm_mean
    df_out["score_if"] = score_if_mean
    df_out["pct_ocsvm"] = pd.Series(score_svm_mean).rank(pct=True).to_numpy()
    df_out["pct_if"] = pd.Series(score_if_mean).rank(pct=True).to_numpy()

    for q in BUDGETS:
        q_lbl = f"{int(q*100)}pct"
        thr_s = np.quantile(score_svm_mean, 1.0 - q)
        thr_i = np.quantile(score_if_mean, 1.0 - q)
        df_out[f"alerta_ocsvm_{q_lbl}"] = (score_svm_mean >= thr_s).astype("int8")
        df_out[f"alerta_if_{q_lbl}"] = (score_if_mean >= thr_i).astype("int8")
        df_out[f"alerta_conjunta_{q_lbl}"] = (
            (df_out[f"alerta_ocsvm_{q_lbl}"] == 1) & (df_out[f"alerta_if_{q_lbl}"] == 1)
        ).astype("int8")

    out_pq = MODELS_DIR / "scores_universo.parquet"
    df_out.to_parquet(out_pq, index=False, compression="snappy")

    # ------------------------------------------------------------------
    # FIGURA 3: Dispersion (log_spread_rob vs cv_rob) destacando consenso y desacuerdos (q=2%)
    # ------------------------------------------------------------------
    plot_df = df_out.loc[idx_track_a].copy()
    thr_s2 = np.quantile(score_svm_a, 0.98)
    thr_i2 = np.quantile(score_if_a_ref, 0.98)
    a_s = score_svm_a >= thr_s2
    a_i = score_if_a_ref >= thr_i2

    fig, ax = plt.subplots(figsize=(8.5, 6.2), dpi=160)
    mask_norm = (~a_s) & (~a_i)
    mask_only_s = a_s & (~a_i)
    mask_only_i = (~a_s) & a_i
    mask_both = a_s & a_i

    ax.scatter(plot_df.loc[mask_norm, "log_spread_rob_mfinal"], plot_df.loc[mask_norm, "cv_rob_mfinal_clip"],
               s=6, alpha=0.18, color="#9e9e9e", label=f"No alerta ({mask_norm.sum():,})")
    ax.scatter(plot_df.loc[mask_only_s, "log_spread_rob_mfinal"], plot_df.loc[mask_only_s, "cv_rob_mfinal_clip"],
               s=18, alpha=0.75, color="#1f77b4", marker="^", label=f"Solo One-Class SVM ({mask_only_s.sum():,})")
    ax.scatter(plot_df.loc[mask_only_i, "log_spread_rob_mfinal"], plot_df.loc[mask_only_i, "cv_rob_mfinal_clip"],
               s=18, alpha=0.75, color="#ff7f0e", marker="s", label=f"Solo Isolation Forest ({mask_only_i.sum():,})")
    ax.scatter(plot_df.loc[mask_both, "log_spread_rob_mfinal"], plot_df.loc[mask_both, "cv_rob_mfinal_clip"],
               s=26, alpha=0.90, color="#d62728", marker="o", label=f"Alerta conjunta ({mask_both.sum():,})")

    ax.set_title("Alertas One-Class SVM vs. Isolation Forest (Track A: ONU 51, n=20,000, q=2%)")
    ax.set_xlabel("log(1 + spread) estandarizado en mercado comparable")
    ax.set_ylabel("CV de perdedoras estandarizado en mercado comparable")
    ax.legend(frameon=True, loc="upper right")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig3_path = FIGURES_DIR / "fig3_comparacion_alertas.png"
    plt.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig)

    print("\n=== TABLA 3: COMPARACION ONE-CLASS SVM VS. ISOLATION FOREST ===")
    print(df_t3.to_string(index=False))
    print("\n=== ESTABILIDAD ENTRE 5 SEMILLAS ===")
    print(df_est.to_string(index=False))
    print(f"\nSensibilidad hiperparametros Track A (q=2%):")
    print(f"  OCSVM nu=0.02 vs nu=0.05  -> Jaccard = {j_svm_nu:.4f}")
    print(f"  IF max_samples=256 vs 512 -> Jaccard = {j_if_ms:.4f}")
    print(f"\nScores guardados en: {out_pq.relative_to(BASE_DIR)} ({out_pq.stat().st_size/(1024**2):.2f} MB)")
    print(f"Figura 3 guardada en: {fig3_path.relative_to(BASE_DIR)}")
    print(f"=== FASE 3 COMPLETADA EN {(time.perf_counter() - t0)/60:.1f} MIN ===")


if __name__ == "__main__":
    main()
