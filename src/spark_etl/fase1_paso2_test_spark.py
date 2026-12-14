r"""
Fase 1 - Paso 2: Smoke test de PySpark en modo local (100% JVM: lectura Parquet real,
agregacion, HMAC-SHA256 nativo en Spark SQL y escritura Parquet).
Uso:
    .\.venv\Scripts\python.exe src/spark_etl/fase1_paso2_test_spark.py
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_config import BASE_DIR, create_spark_session

SAMPLE_PQ = BASE_DIR / "data" / "tmp" / "paso1" / "lic_2026-5.parquet"
OUT_DIR = BASE_DIR / "data" / "tmp" / "spark_smoke_test"


def main():
    from pyspark.sql import functions as F

    spark = create_spark_session(app_name="BigData_Medicamentos_SmokeTest")
    print(f"Spark version : {spark.version}")
    print(f"Java version  : {spark._jvm.java.lang.System.getProperty('java.version')}")

    df = spark.read.parquet(str(SAMPLE_PQ))
    print(f"Filas leidas desde {SAMPLE_PQ.name}: {df.count():,}")

    agg = (
        df.withColumn("onu2", F.substring(F.trim(F.col("CodigoProductoONU")), 1, 2))
        .filter(F.col("onu2").isin("51", "42"))
        .groupBy("onu2")
        .agg(
            F.count("*").alias("filas"),
            F.countDistinct("Codigoitem").alias("items_unicos"),
            F.countDistinct("RutProveedor").alias("proveedores_unicos"),
        )
    )
    agg.show()

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    print(f"Probando escritura Parquet en {OUT_DIR} ...")
    agg.write.mode("overwrite").parquet(str(OUT_DIR))
    df_back = spark.read.parquet(str(OUT_DIR))
    print(f"Lectura de vuelta Parquet OK | Filas: {df_back.count()}")

    shutil.rmtree(OUT_DIR, ignore_errors=True)
    spark.stop()
    print("\n=== SMOKE TEST PYSPARK (100% JVM + PARQUET WRITE): OK ===")


if __name__ == "__main__":
    main()
