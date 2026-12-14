r"""
Fase 5: Benchmark controlado de escalabilidad (Seccion 4.5 del paper IEEE):
  (A) PySpark:
      1) Resumen de escalado del ETL por lotes sobre los 60 meses de todo ChileCompra
         (6, 12, 24, 36, 48, 60 meses desde embudo_exclusiones_mensual.csv).
      2) Benchmark controlado en vivo (3 repeticiones) de calculo de senales (spread, CV)
         en PySpark sobre 1, 2, 3 y 5 anos de data/clean/med_ofertas/.
  (B) scikit-learn (One-Class SVM exacto vs. Isolation Forest):
      - Medicion de fit_time, score_time y memoria pico Python (tracemalloc) sobre muestras
        reales crecientes de med_signals_model.parquet (3 repeticiones por tamano).
      - OCSVM: n in [2k, 5k, 10k, 20k, 40k, 80k] (con corte seguro si fit > 90s, Decision D5).
      - Isolation Forest: n in [2k, 5k, 10k, 20k, 40k, 80k, 160k, 330.4k].
  (C) Generacion de Fig. 5 del paper: results/figures/fig5_escalabilidad.png

Uso:
    .\.venv\Scripts\python.exe src/benchmarks/fase5_benchmark_escalabilidad.py
"""

import sys
import time
import tracemalloc
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spark_etl"))
from spark_config import BASE_DIR, create_spark_session

CLEAN_DIR = BASE_DIR / "data" / "clean" / "med_ofertas"
FEATURES_PATH = BASE_DIR / "data" / "features" / "med_signals_model.parquet"
TABLES_DIR = BASE_DIR / "results" / "tables"
BENCH_DIR = BASE_DIR / "results" / "benchmarks"
FIGURES_DIR = BASE_DIR / "results" / "figures"

FEATURES = ["log_spread_rob_mfinal", "cv_rob_mfinal_clip", "log_n_ofertas"]
N_REPS = 3  # 3 repeticiones por punto (heuristica de trabajo)


def benchmark_etl_acumulado():
    print("=== A1. ESCALADO DEL ETL PYSPARK (TODO CHILECOMPRA, 60 MESES) ===")
    m_df = pd.read_csv(TABLES_DIR / "embudo_exclusiones_mensual.csv").sort_values(["year", "month"]).reset_index(drop=True)
    rows = []
    for k_meses in [6, 12, 24, 36, 48, 60]:
        sub = m_df.head(k_meses)
        rows.append({
            "meses": k_meses,
            "filas_brutas_chilecompra": int(sub["filas_brutas_chilecompra"].sum()),
            "filas_onu_51_42": int(sub["filas_onu_51_42"].sum()),
            "items_ideales": int(sub["items_ideales_ge3_1gan_ge2per"].sum()),
            "tiempo_total_seg": round(float(sub["tiempo_seg"].sum()), 1),
            "throughput_filas_seg": int(sub["filas_brutas_chilecompra"].sum() / sub["tiempo_seg"].sum()),
        })
    df_etl = pd.DataFrame(rows)
    df_etl.to_csv(BENCH_DIR / "benchmark_spark_etl.csv", index=False)
    print(df_etl.to_string(index=False))
    return df_etl


def benchmark_spark_features():
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    print(f"\n=== A2. BENCHMARK EN VIVO PYSPARK (CALCULO DE SENALES, {N_REPS} REPETICIONES) ===")
    spark = create_spark_session(app_name="BigData_Medicamentos_Bench_F5", cores=4, driver_memory="4g", shuffle_partitions=32)
    rows = []
    try:
        year_sets = [
            ("1 ano (2011)", [2011]),
            ("2 anos (2011-2012)", [2011, 2012]),
            ("3 anos (2011-2013)", [2011, 2012, 2013]),
            ("5 anos (2011-2015)", [2011, 2012, 2013, 2014, 2015]),
        ]
        # Warm-up breve de la JVM
        spark.read.parquet(str(CLEAN_DIR / "year=2011" / "month=01")).count()

        for label, yrs in year_sets:
            times = []
            n_in = 0
            n_out = 0
            paths = [str(CLEAN_DIR / f"year={y}") for y in yrs]
            for rep in range(N_REPS):
                t0 = time.perf_counter()
                df = spark.read.option("basePath", str(CLEAN_DIR)).parquet(*paths)
                w_p = Window.partitionBy("codigo_externo", "codigo_item").orderBy(F.col("monto_unitario_clp_const").asc())
                res = (
                    df.withColumn("_rk", F.row_number().over(w_p))
                    .groupBy("codigo_externo", "codigo_item")
                    .agg(
                        F.count("*").alias("n_of"),
                        F.sum(F.when(F.col("es_ganadora"), 1).otherwise(0)).alias("n_g"),
                        F.max(F.when(F.col("_rk") == 1, F.col("monto_unitario_clp_const"))).alias("b1"),
                        F.max(F.when(F.col("_rk") == 2, F.col("monto_unitario_clp_const"))).alias("b2"),
                        F.avg(F.when(~F.col("es_ganadora"), F.col("monto_unitario_clp_const"))).alias("mu_l"),
                        F.stddev_samp(F.when(~F.col("es_ganadora"), F.col("monto_unitario_clp_const"))).alias("sd_l"),
                    )
                    .filter((F.col("n_of") >= 3) & (F.col("n_g") == 1) & (F.col("b1") > 0) & (F.col("mu_l") > 0))
                    .withColumn("spread", (F.col("b2") - F.col("b1")) / F.col("b1"))
                    .withColumn("cv", F.coalesce(F.col("sd_l"), F.lit(0.0)) / F.col("mu_l"))
                )
                n_out = res.count()
                dt = time.perf_counter() - t0
                times.append(dt)
                if rep == 0:
                    n_in = df.count()

            rows.append({
                "subconjunto": label,
                "anos": len(yrs),
                "filas_entrada": int(n_in),
                "items_salida": int(n_out),
                "tiempo_med_seg": round(float(np.median(times)), 2),
                "tiempo_std_seg": round(float(np.std(times)), 2),
            })
            print(f"  {label:<20} | filas={n_in:>9,} | items={n_out:>7,} | mediana={np.median(times):.2f}s (std={np.std(times):.2f}s)", flush=True)
    finally:
        spark.stop()

    df_sp = pd.DataFrame(rows)
    df_sp.to_csv(BENCH_DIR / "benchmark_spark_features.csv", index=False)
    return df_sp


def benchmark_sklearn_models():
    print(f"\n=== B. BENCHMARK SCIKIT-LEARN: ONE-CLASS SVM VS ISOLATION FOREST ({N_REPS} REPS) ===")
    df = pd.read_parquet(FEATURES_PATH)
    df = df[df["flag_posible_error_unidad"] == 0].reset_index(drop=True)
    X_full = StandardScaler().fit_transform(df[FEATURES].to_numpy(dtype=np.float64))
    n_max = len(X_full)

    sizes_if = [2_000, 5_000, 10_000, 20_000, 40_000, 80_000, 160_000, 400_000, 800_000, n_max]
    sizes_svm = [2_000, 5_000, 10_000, 20_000, 40_000, 80_000]

    rows = []

    # 1) Isolation Forest
    for n in sizes_if:
        t_fits, t_scores, mems = [], [], []
        for rep in range(N_REPS):
            rng = np.random.default_rng(42 + rep)
            idx = rng.choice(n_max, size=n, replace=False) if n < n_max else np.arange(n_max)
            Xn = X_full[idx]
            tracemalloc.start()
            t0 = time.perf_counter()
            clf = IsolationForest(n_estimators=200, max_samples=256, random_state=42 + rep, n_jobs=-1)
            clf.fit(Xn)
            t1 = time.perf_counter()
            _ = clf.decision_function(Xn)
            t2 = time.perf_counter()
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            t_fits.append(t1 - t0)
            t_scores.append(t2 - t1)
            mems.append(peak / (1024**2))

        rows.append({
            "modelo": "Isolation Forest",
            "n_obs": n,
            "fit_med_seg": round(float(np.median(t_fits)), 3),
            "fit_std_seg": round(float(np.std(t_fits)), 3),
            "score_med_seg": round(float(np.median(t_scores)), 3),
            "total_med_seg": round(float(np.median(np.array(t_fits) + np.array(t_scores))), 3),
            "peak_mem_mb": round(float(np.median(mems)), 2),
        })
        print(f"  IF    n={n:>7,} | fit={np.median(t_fits):6.2f}s | score={np.median(t_scores):5.2f}s | mem={np.median(mems):6.1f} MB", flush=True)

    # 2) One-Class SVM (RBF exacto)
    for n in sizes_svm:
        t_fits, t_scores, mems = [], [], []
        aborted = False
        for rep in range(N_REPS):
            rng = np.random.default_rng(42 + rep)
            idx = rng.choice(n_max, size=n, replace=False)
            Xn = X_full[idx]
            tracemalloc.start()
            t0 = time.perf_counter()
            clf = OneClassSVM(kernel="rbf", nu=0.02, gamma="scale")
            clf.fit(Xn)
            t1 = time.perf_counter()
            _ = clf.decision_function(Xn)
            t2 = time.perf_counter()
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            t_fits.append(t1 - t0)
            t_scores.append(t2 - t1)
            mems.append(peak / (1024**2))
            if (t1 - t0) > 90.0:
                aborted = True
                break

        rows.append({
            "modelo": "One-Class SVM (RBF)",
            "n_obs": n,
            "fit_med_seg": round(float(np.median(t_fits)), 3),
            "fit_std_seg": round(float(np.std(t_fits)), 3),
            "score_med_seg": round(float(np.median(t_scores)), 3),
            "total_med_seg": round(float(np.median(np.array(t_fits) + np.array(t_scores))), 3),
            "peak_mem_mb": round(float(np.median(mems)), 2),
        })
        print(f"  OCSVM n={n:>7,} | fit={np.median(t_fits):6.2f}s | score={np.median(t_scores):5.2f}s | mem={np.median(mems):6.1f} MB", flush=True)
        if aborted:
            print(f"  [Decision D5] Corte seguro activado en n={n:,} (fit > 90s).")
            break

    df_sk = pd.DataFrame(rows)
    df_sk.to_csv(BENCH_DIR / "benchmark_modelos_sklearn.csv", index=False)
    return df_sk


def generar_fig5(df_etl: pd.DataFrame, df_sp: pd.DataFrame, df_sk: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)

    # Panel (a): PySpark ETL acumulado (millones de filas brutas vs tiempo)
    ax = axes[0]
    ax.plot(df_etl["filas_brutas_chilecompra"] / 1e6, df_etl["tiempo_total_seg"] / 60.0,
            marker="o", linewidth=2.2, color="#2ca02c", label="ETL mensual PySpark (todo ChileCompra)")
    for _, r in df_etl.iterrows():
        ax.annotate(f"{int(r['meses'])}m",
                    (r["filas_brutas_chilecompra"] / 1e6, r["tiempo_total_seg"] / 60.0),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    ax.set_title("(a) Escalabilidad PySpark ETL (6 a 60 meses reales)")
    ax.set_xlabel("Filas brutas procesadas en ChileCompra (millones)")
    ax.set_ylabel("Tiempo acumulado de ETL (minutos)")
    ax.grid(alpha=0.25)
    ax.legend()

    # Panel (b): One-Class SVM vs Isolation Forest (fit + score en segundos)
    ax = axes[1]
    for mod, col, mk in [
        ("One-Class SVM (RBF)", "#1f77b4", "^"),
        ("Isolation Forest", "#ff7f0e", "s"),
    ]:
        sub = df_sk[df_sk["modelo"] == mod]
        ax.plot(sub["n_obs"] / 1e3, sub["total_med_seg"], marker=mk, linewidth=2.2, color=col, label=mod)
    ax.set_title("(b) Costo computacional: One-Class SVM vs. Isolation Forest")
    ax.set_xlabel("Observaciones procesadas n (miles de items)")
    ax.set_ylabel("Tiempo total mediana: fit + score (segundos)")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()

    plt.tight_layout()
    out_fig = FIGURES_DIR / "fig5_escalabilidad.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigura 5 guardada en: {out_fig.relative_to(BASE_DIR)}")


def main():
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    df_etl = benchmark_etl_acumulado()
    df_sp = benchmark_spark_features()
    df_sk = benchmark_sklearn_models()
    generar_fig5(df_etl, df_sp, df_sk)

    print(f"\n=== FASE 5 COMPLETADA EN {(time.perf_counter() - t0)/60:.1f} MIN ===")


if __name__ == "__main__":
    main()
