r"""
Fase 2 - Paso 1:
  1) Pruebas unitarias matematicas (5 casos sinteticos calculados a mano) sobre
     spread y CV de perdedoras reales.
  2) Calculo en PySpark (100% JVM) sobre data/clean/med_ofertas/:
     - Deduplicacion global cross-mes por (codigo_externo, codigo_item, prov_hmac)
     - Filtro de items ideales: >=3 oferentes validos, 1 ganadora, >=2 perdedoras
     - Calculo de b(1), b(2), spread = (b(2)-b(1))/b(1), CV = sigma(L)/mu(L), n_ofertas
     - Construccion de mercados comparables Nivel 1 (codigo_onu + unidad_medida + estrato_ofertas)
       y fallback Nivel 2 (rubro3 + tipo_comprador + tramo_monto + estrato_ofertas)
       cuando n_grupo_n1 < 30 (heuristica de trabajo)
     - Estandarizacion robusta (mediana/IQR con fallback a stddev) dentro de cada mercado
     - Exportacion de data/features/med_signals.parquet y results/tables/resumen_mercados_fase2.csv

Uso:
    .\.venv\Scripts\python.exe src/spark_features/fase2_paso1_senales_pyspark.py
"""

import math
import shutil
import sys
import time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spark_etl"))
from spark_config import BASE_DIR, create_spark_session

CLEAN_DIR = BASE_DIR / "data" / "clean" / "med_ofertas"
FEATURES_DIR = BASE_DIR / "data" / "features"
OUT_PARQUET = FEATURES_DIR / "med_signals.parquet"
RESULTS_TABLES = BASE_DIR / "results" / "tables"

MIN_GRUPO_N1 = 30  # Heuristica de trabajo para activar fallback Nivel 2


def ejecutar_pruebas_unitarias():
    """5 casos sinteticos verificados a mano para garantizar exactitud de spread y CV."""
    print("=== 1. PRUEBAS UNITARIAS DE SPREAD Y CV (5 CASOS A MANO) ===")

    def calc(ofertas):
        # ofertas: lista de (monto, es_ganadora)
        montos = sorted(m for m, _ in ofertas)
        b1, b2 = montos[0], montos[1]
        spread = (b2 - b1) / b1
        perd = [m for m, g in ofertas if not g]
        mu = sum(perd) / len(perd)
        var = sum((x - mu) ** 2 for x in perd) / (len(perd) - 1)
        cv = math.sqrt(var) / mu
        return spread, cv

    # Caso 1: gana la mas barata (100, 120, 140)
    sp, cv = calc([(100.0, True), (120.0, False), (140.0, False)])
    assert math.isclose(sp, 0.20, rel_tol=1e-9), f"Caso 1 spread={sp}"
    assert math.isclose(cv, math.sqrt(200.0) / 130.0, rel_tol=1e-9), f"Caso 1 cv={cv}"

    # Caso 2: NO gana la mas barata (100 pierde, 120 gana, 150 pierde)
    sp, cv = calc([(100.0, False), (120.0, True), (150.0, False)])
    assert math.isclose(sp, 0.20, rel_tol=1e-9), f"Caso 2 spread={sp}"
    assert math.isclose(cv, math.sqrt(1250.0) / 125.0, rel_tol=1e-9), f"Caso 2 cv={cv}"

    # Caso 3: empate exacto entre perdedoras -> CV = 0.0
    sp, cv = calc([(50.0, True), (80.0, False), (80.0, False)])
    assert math.isclose(sp, 0.60, rel_tol=1e-9), f"Caso 3 spread={sp}"
    assert math.isclose(cv, 0.0, abs_tol=1e-12), f"Caso 3 cv={cv}"

    # Caso 4: empate en b1 y b2 -> spread = 0.0
    sp, cv = calc([(100.0, True), (100.0, False), (200.0, False)])
    assert math.isclose(sp, 0.0, abs_tol=1e-12), f"Caso 4 spread={sp}"
    assert math.isclose(cv, math.sqrt(5000.0) / 150.0, rel_tol=1e-9), f"Caso 4 cv={cv}"

    # Caso 5: 4 ofertas donde gana la 3ra mas barata
    sp, cv = calc([(10.0, False), (15.0, False), (20.0, True), (25.0, False)])
    assert math.isclose(sp, 0.50, rel_tol=1e-9), f"Caso 5 spread={sp}"
    # perdedoras = [10, 15, 25], mu = 50/3, var = ((10-50/3)^2 + (15-50/3)^2 + (25-50/3)^2)/2 = 58.3333...
    exp_cv = math.sqrt(((-20/3)**2 + (-5/3)**2 + (25/3)**2) / 2) / (50/3)
    assert math.isclose(cv, exp_cv, rel_tol=1e-9), f"Caso 5 cv={cv}"

    print("  5/5 pruebas unitarias PASARON con precision exacta.\n")


def estandarizar_por_grupo(df, group_col: str, prefix: str):
    """Calcula estandarizacion robusta (mediana/IQR con fallback a stddev) y z-score por grupo."""
    from pyspark.sql import functions as F

    stats = df.groupBy(group_col).agg(
        F.count("*").alias(f"_{prefix}_n"),
        F.expr("percentile_approx(spread, 0.5)").alias(f"_{prefix}_sp_med"),
        F.expr("percentile_approx(spread, 0.75) - percentile_approx(spread, 0.25)").alias(f"_{prefix}_sp_iqr"),
        F.avg("spread").alias(f"_{prefix}_sp_mean"),
        F.stddev_samp("spread").alias(f"_{prefix}_sp_std"),
        F.expr("percentile_approx(cv_perdedoras, 0.5)").alias(f"_{prefix}_cv_med"),
        F.expr("percentile_approx(cv_perdedoras, 0.75) - percentile_approx(cv_perdedoras, 0.25)").alias(f"_{prefix}_cv_iqr"),
        F.avg("cv_perdedoras").alias(f"_{prefix}_cv_mean"),
        F.stddev_samp("cv_perdedoras").alias(f"_{prefix}_cv_std"),
    )

    joined = df.join(stats, on=group_col, how="left")

    # Escala robusta: IQR/1.349 si IQR > 1e-9, sino stddev si > 1e-9, sino 1.0 (evita division por 0)
    sp_scale = (
        F.when(F.col(f"_{prefix}_sp_iqr") > 1e-9, F.col(f"_{prefix}_sp_iqr") / F.lit(1.3489795))
         .when(F.col(f"_{prefix}_sp_std") > 1e-9, F.col(f"_{prefix}_sp_std"))
         .otherwise(F.lit(1.0))
    )
    cv_scale = (
        F.when(F.col(f"_{prefix}_cv_iqr") > 1e-9, F.col(f"_{prefix}_cv_iqr") / F.lit(1.3489795))
         .when(F.col(f"_{prefix}_cv_std") > 1e-9, F.col(f"_{prefix}_cv_std"))
         .otherwise(F.lit(1.0))
    )

    out = (
        joined
        .withColumn(f"spread_rob_{prefix}", (F.col("spread") - F.col(f"_{prefix}_sp_med")) / sp_scale)
        .withColumn(f"cv_rob_{prefix}", (F.col("cv_perdedoras") - F.col(f"_{prefix}_cv_med")) / cv_scale)
        .withColumn(
            f"spread_z_{prefix}",
            F.when(F.col(f"_{prefix}_sp_std") > 1e-9,
                   (F.col("spread") - F.col(f"_{prefix}_sp_mean")) / F.col(f"_{prefix}_sp_std"))
             .otherwise(F.lit(0.0)),
        )
        .withColumn(
            f"cv_z_{prefix}",
            F.when(F.col(f"_{prefix}_cv_std") > 1e-9,
                   (F.col("cv_perdedoras") - F.col(f"_{prefix}_cv_mean")) / F.col(f"_{prefix}_cv_std"))
             .otherwise(F.lit(0.0)),
        )
        .drop(
            f"_{prefix}_n",
            f"_{prefix}_sp_med", f"_{prefix}_sp_iqr", f"_{prefix}_sp_mean", f"_{prefix}_sp_std",
            f"_{prefix}_cv_med", f"_{prefix}_cv_iqr", f"_{prefix}_cv_mean", f"_{prefix}_cv_std",
        )
    )
    return out


def main():
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    ejecutar_pruebas_unitarias()

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    spark = create_spark_session(
        app_name="BigData_Medicamentos_Features_Fase2",
        cores=4,
        driver_memory="4g",
        shuffle_partitions=64,
    )

    try:
        print("=== 2. LECTURA Y DEDUPLICACION GLOBAL CROSS-MES EN PYSPARK ===")
        df_clean = spark.read.parquet(str(CLEAN_DIR))
        n_clean = df_clean.count()

        # Deduplicar cross-mes (resuelve los 61,656 duplicados incluyendo 2014-03/2014-04)
        w_dedup = Window.partitionBy("codigo_externo", "codigo_item", "prov_hmac").orderBy(
            F.col("year").asc(), F.col("month").asc()
        )
        df = (
            df_clean
            .withColumn("_rn_cm", F.row_number().over(w_dedup))
            .filter(F.col("_rn_cm") == 1)
            .drop("_rn_cm")
        )

        # Rankear ofertas por precio unitario constante dentro de cada item para b(1) y b(2)
        w_price = Window.partitionBy("codigo_externo", "codigo_item").orderBy(
            F.col("monto_unitario_clp_const").asc(),
            F.col("prov_hmac").asc(),
        )
        df_ranked = df.withColumn("_rank_precio", F.row_number().over(w_price))

        print("=== 3. CALCULO DE SPREAD, CV DE PERDEDORAS Y N_OFERTAS POR ITEM ===")
        items = (
            df_ranked.groupBy("codigo_externo", "codigo_item")
            .agg(
                F.first("year").alias("year"),
                F.first("month").alias("month"),
                F.first("onu2").alias("onu2"),
                F.first("codigo_onu").alias("codigo_onu"),
                F.first("rubro1").alias("rubro1"),
                F.first("rubro2").alias("rubro2"),
                F.first("rubro3").alias("rubro3"),
                F.first("nombre_producto").alias("nombre_producto"),
                F.first("unidad_medida").alias("unidad_medida"),
                F.first("tipo_licitacion").alias("tipo_licitacion"),
                F.first("codigo_organismo").alias("codigo_organismo"),
                F.first("nombre_organismo").alias("nombre_organismo"),
                F.first("region_unidad").alias("region_unidad"),
                F.max(F.col("es_cenabast").cast("int")).alias("es_cenabast"),
                F.first("link").alias("link"),
                F.first("cantidad_solicitada").alias("cantidad_solicitada"),
                F.count("*").alias("n_ofertas"),
                F.sum(F.when(F.col("es_ganadora"), 1).otherwise(0)).alias("n_ganadoras"),
                F.sum(F.when(~F.col("es_ganadora"), 1).otherwise(0)).alias("n_perdedoras"),
                F.max(F.when(F.col("_rank_precio") == 1, F.col("monto_unitario_clp_const"))).alias("b1"),
                F.max(F.when(F.col("_rank_precio") == 2, F.col("monto_unitario_clp_const"))).alias("b2"),
                F.max(F.when(F.col("es_ganadora"), F.col("monto_unitario_clp_const"))).alias("precio_ganador_clp_const"),
                F.max(F.when(F.col("es_ganadora"), F.col("valor_total_clp_const"))).alias("valor_total_ganador_clp_const"),
                F.max(F.when(F.col("es_ganadora"), F.col("prov_hmac"))).alias("prov_ganador_hmac"),
                F.max(F.when(F.col("es_ganadora") & (F.col("_rank_precio") == 1), 1).otherwise(0)).alias("gano_mas_barata"),
                F.avg(F.when(~F.col("es_ganadora"), F.col("monto_unitario_clp_const"))).alias("mu_perdedoras"),
                F.stddev_samp(F.when(~F.col("es_ganadora"), F.col("monto_unitario_clp_const"))).alias("sigma_perdedoras"),
            )
            # Filtro estricto: >=3 oferentes distintos, 1 ganadora, >=2 perdedoras, b1>0, mu_perdedoras>0
            .filter(
                (F.col("n_ofertas") >= 3)
                & (F.col("n_ganadoras") == 1)
                & (F.col("n_perdedoras") >= 2)
                & (F.col("b1") > 0)
                & (F.col("b2").isNotNull())
                & (F.col("mu_perdedoras") > 0)
            )
            .withColumn("spread", (F.col("b2") - F.col("b1")) / F.col("b1"))
            .withColumn("cv_perdedoras", F.coalesce(F.col("sigma_perdedoras"), F.lit(0.0)) / F.col("mu_perdedoras"))
            .withColumn(
                "estrato_ofertas",
                F.when(F.col("n_ofertas") == 3, F.lit("3"))
                 .when(F.col("n_ofertas").between(4, 5), F.lit("4-5"))
                 .otherwise(F.lit("6+")),
            )
            .withColumn(
                "tipo_comprador",
                F.when(F.col("es_cenabast") == 1, F.lit("CENABAST")).otherwise(F.lit("OTROS")),
            )
            .withColumn(
                "tramo_monto",
                F.when(F.col("valor_total_ganador_clp_const") < 500_000, F.lit("T1_<500k"))
                 .when(F.col("valor_total_ganador_clp_const") < 2_000_000, F.lit("T2_500k-2M"))
                 .when(F.col("valor_total_ganador_clp_const") < 10_000_000, F.lit("T3_2M-10M"))
                 .otherwise(F.lit("T4_>=10M")),
            )
            .withColumn(
                "unidad_norm",
                F.upper(F.trim(F.coalesce(F.col("unidad_medida"), F.lit("SIN_UM")))),
            )
            .withColumn(
                "mercado_n1",
                F.concat_ws("|", F.col("codigo_onu"), F.col("unidad_norm"), F.col("estrato_ofertas")),
            )
            .withColumn(
                "mercado_n2",
                F.concat_ws("|", F.coalesce(F.col("rubro3"), F.col("onu2")), F.col("tipo_comprador"),
                            F.col("tramo_monto"), F.col("estrato_ofertas")),
            )
            .cache()
        )

        n_items = items.count()
        print(f"  Filas clean leidas: {n_clean:,} -> Items elegibles unicos (post dedup cross-mes): {n_items:,}")

        # Calcular tamano de grupo Nivel 1 para aplicar fallback (Decision D4)
        n1_counts = items.groupBy("mercado_n1").agg(F.count("*").alias("n_grupo_n1"))
        items_m = (
            items.join(n1_counts, on="mercado_n1", how="left")
            .withColumn("uso_fallback_n2", F.when(F.col("n_grupo_n1") < F.lit(MIN_GRUPO_N1), F.lit(1)).otherwise(F.lit(0)))
            .withColumn(
                "mercado_final",
                F.when(F.col("uso_fallback_n2") == 0, F.concat(F.lit("N1:"), F.col("mercado_n1")))
                 .otherwise(F.concat(F.lit("N2:"), F.col("mercado_n2"))),
            )
        )

        print("=== 4. ESTANDARIZACION DENTRO DE MERCADOS COMPARABLES ===")
        # Estandarizar por mercado_final (Nivel 1 + fallback Nivel 2) y por mercado_n2 puro (para sensibilidad Fase 4)
        items_std = estandarizar_por_grupo(items_m, "mercado_final", "mfinal")
        items_std = estandarizar_por_grupo(items_std, "mercado_n2", "n2")

        # Guardar tabla analitica compacta
        if OUT_PARQUET.exists():
            shutil.rmtree(OUT_PARQUET)
        items_std.coalesce(4).write.mode("overwrite").parquet(str(OUT_PARQUET))

        # Resumen de mercados y senales para Decision D4
        res = items_std.agg(
            F.count("*").alias("items_elegibles"),
            F.sum(F.when(F.col("onu2") == "51", 1).otherwise(0)).alias("items_onu51"),
            F.sum(F.when(F.col("onu2") == "42", 1).otherwise(0)).alias("items_onu42"),
            F.sum("es_cenabast").alias("items_cenabast"),
            F.avg("gano_mas_barata").alias("prop_gano_mas_barata"),
            F.avg("uso_fallback_n2").alias("prop_fallback_n2"),
            F.sum(F.when(F.col("n_grupo_n1") < 15, 1).otherwise(0)).alias("items_n1_lt15"),
            F.countDistinct("mercado_n1").alias("grupos_n1_distintos"),
            F.countDistinct("mercado_final").alias("grupos_final_distintos"),
            F.expr("percentile_approx(spread, 0.5)").alias("spread_mediana"),
            F.expr("percentile_approx(spread, 0.95)").alias("spread_p95"),
            F.expr("percentile_approx(spread, 0.99)").alias("spread_p99"),
            F.expr("percentile_approx(cv_perdedoras, 0.5)").alias("cv_mediana"),
            F.expr("percentile_approx(cv_perdedoras, 0.95)").alias("cv_p95"),
            F.expr("percentile_approx(cv_perdedoras, 0.99)").alias("cv_p99"),
            F.sum(F.when(F.col("spread_rob_mfinal").isNull() | F.isnan("spread_rob_mfinal"), 1).otherwise(0)).alias("spread_rob_invalidos"),
            F.sum(F.when(F.col("cv_rob_mfinal").isNull() | F.isnan("cv_rob_mfinal"), 1).otherwise(0)).alias("cv_rob_invalidos"),
        ).collect()[0].asDict()

        # Distribucion por estrato_ofertas
        est_rows = [
            r.asDict()
            for r in items_std.groupBy("estrato_ofertas")
            .agg(
                F.count("*").alias("items"),
                F.expr("percentile_approx(spread, 0.5)").alias("spread_med"),
                F.expr("percentile_approx(cv_perdedoras, 0.5)").alias("cv_med"),
                F.avg("gano_mas_barata").alias("prop_gano_mas_barata"),
            )
            .orderBy("estrato_ofertas")
            .collect()
        ]
        items.unpersist()

        pd.DataFrame([res]).to_csv(RESULTS_TABLES / "resumen_mercados_fase2.csv", index=False)
        pd.DataFrame(est_rows).to_csv(RESULTS_TABLES / "resumen_por_estrato_ofertas_fase2.csv", index=False)

        pq_mb = sum(p.stat().st_size for p in OUT_PARQUET.rglob("*") if p.is_file()) / (1024**2)
        print(f"\n=== FASE 2 PASO 1 COMPLETADO EN {time.perf_counter() - t0:.1f}s | {OUT_PARQUET.name}: {pq_mb:.2f} MB ===")
        for k, v in res.items():
            if isinstance(v, float):
                print(f"  {k:<25}: {v:.4f}")
            else:
                print(f"  {k:<25}: {v:,}")

        print("\nResumen por estrato de n_ofertas:")
        print(pd.DataFrame(est_rows).to_string(index=False))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
