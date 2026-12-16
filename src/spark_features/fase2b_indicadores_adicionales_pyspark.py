r"""
Fase 2b (PROPUESTA, no integrada a main) - Indicadores adicionales por item en PySpark:
  cv_total = sigma(todas las ofertas) / mu(todas las ofertas)        (equivalente a 'cvbid' de Imhof)
  rd       = (b2 - b1) / sigma(ofertas distintas de la menor)         (Relative Distance, Imhof 2019)
  cv_perdedoras, spread           (se recalculan igual que en Fase 2 para poder cruzar y comparar)
Usa EXACTAMENTE la misma deduplicacion y el mismo filtro de items ideales que Fase 2 (paso 1).

Uso (Windows):
    .\.venv\Scripts\python.exe src/spark_features/fase2b_indicadores_adicionales_pyspark.py
    (opcional) --clean-dir RUTA --out RUTA     para pruebas con datos pequeños
Salida: data/features/med_indicadores_adicionales.parquet (clave: codigo_externo, codigo_item)
"""
import argparse, sys
from pathlib import Path
from pyspark.sql import SparkSession, Window, functions as F

BASE_DIR = Path(__file__).resolve().parent.parent.parent


def calcular(df_clean):
    w_dedup = Window.partitionBy("codigo_externo", "codigo_item", "prov_hmac").orderBy(F.col("year").asc(), F.col("month").asc())
    df = df_clean.withColumn("_rn", F.row_number().over(w_dedup)).filter(F.col("_rn") == 1).drop("_rn")
    w_price = Window.partitionBy("codigo_externo", "codigo_item").orderBy(F.col("monto_unitario_clp_const").asc(), F.col("prov_hmac").asc())
    d = df.withColumn("_rank", F.row_number().over(w_price))
    px = F.col("monto_unitario_clp_const")
    items = (
        d.groupBy("codigo_externo", "codigo_item")
        .agg(
            F.count("*").alias("n_ofertas"),
            F.sum(F.when(F.col("es_ganadora"), 1).otherwise(0)).alias("n_ganadoras"),
            F.sum(F.when(~F.col("es_ganadora"), 1).otherwise(0)).alias("n_perdedoras"),
            F.max(F.when(F.col("_rank") == 1, px)).alias("b1"),
            F.max(F.when(F.col("_rank") == 2, px)).alias("b2"),
            F.avg(px).alias("mu_total"),
            F.stddev_samp(px).alias("sigma_total"),
            F.avg(F.when(F.col("_rank") > 1, px)).alias("mu_restantes"),
            F.stddev_samp(F.when(F.col("_rank") > 1, px)).alias("sigma_restantes"),
            F.avg(F.when(~F.col("es_ganadora"), px)).alias("mu_perdedoras"),
            F.stddev_samp(F.when(~F.col("es_ganadora"), px)).alias("sigma_perdedoras"),
        )
        .filter((F.col("n_ofertas") >= 3) & (F.col("n_ganadoras") == 1) & (F.col("n_perdedoras") >= 2)
                & (F.col("b1") > 0) & F.col("b2").isNotNull() & (F.col("mu_perdedoras") > 0))
        .withColumn("spread", (F.col("b2") - F.col("b1")) / F.col("b1"))
        .withColumn("cv_perdedoras", F.coalesce(F.col("sigma_perdedoras"), F.lit(0.0)) / F.col("mu_perdedoras"))
        .withColumn("cv_total", F.coalesce(F.col("sigma_total"), F.lit(0.0)) / F.col("mu_total"))
        .withColumn("cv_restantes", F.coalesce(F.col("sigma_restantes"), F.lit(0.0)) / F.col("mu_restantes"))
        .withColumn("rd", F.when(F.col("sigma_restantes") > 1e-9, (F.col("b2") - F.col("b1")) / F.col("sigma_restantes")))
        .select("codigo_externo", "codigo_item", "n_ofertas", "b1", "b2", "spread", "cv_perdedoras", "cv_total", "cv_restantes", "rd")
    )
    return items


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir", default=str(BASE_DIR / "data" / "clean" / "med_ofertas"))
    ap.add_argument("--out", default=str(BASE_DIR / "data" / "features" / "med_indicadores_adicionales.parquet"))
    a = ap.parse_args()
    spark = SparkSession.builder.appName("fase2b").master("local[*]").getOrCreate()
    df = spark.read.parquet(a.clean_dir)
    out = calcular(df)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.write.mode("overwrite").parquet(a.out)
    print("items:", spark.read.parquet(a.out).count())
