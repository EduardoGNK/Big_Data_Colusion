r"""
Fase 1 - Paso 4: Auditoria de calidad de data/clean/med_ofertas/ en PySpark:
  1) Conteos globales y por ano / ONU (51 vs 42)
  2) Verificacion de 0 nulos en claves criticas y 0 fuga de PII (100% PROV_<16 hex>)
  3) Verificacion de duplicados entre particiones mensuales
  4) Diagnostico rapido de por que 2014-03 y 2014-04 dieron 0 ideales (y si son identicos)
  5) Peso real en disco de data/clean/med_ofertas/

Uso:
    .\.venv\Scripts\python.exe src/spark_etl/fase1_paso4_auditoria.py
"""

import hashlib
import sys
import unicodedata
import zipfile
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_config import BASE_DIR, create_spark_session

RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean" / "med_ofertas"
RESULTS_TABLES = BASE_DIR / "results" / "tables"


def norm_col(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.strip().lower().split())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def diagnosticar_2014_03_04():
    print("\n=== 4. DIAGNOSTICO DE 2014-03 Y 2014-04 ===")
    p3 = RAW_DIR / "2014-3.zip"
    p4 = RAW_DIR / "2014-4.zip"
    if p3.exists() and p4.exists():
        h3, h4 = sha256_file(p3), sha256_file(p4)
        print(f"  SHA-256 2014-3.zip == 2014-4.zip: {'SI (archivos identicos)' if h3 == h4 else 'NO'}")
        with zipfile.ZipFile(p3, "r") as zf:
            csv_name = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt"))][0]
            with zf.open(csv_name) as f:
                sample = pd.read_csv(f, sep=";", encoding="cp1252", encoding_errors="replace",
                                     dtype=str, nrows=50_000, low_memory=False, on_bad_lines="skip")
        sample.columns = [norm_col(c) for c in sample.columns]
        for col in ("estado", "estado oferta", "oferta seleccionada", "moneda de la oferta", "rutproveedor"):
            if col in sample.columns:
                vc = sample[col].fillna("<NULO>").astype(str).str.strip().value_counts().head(5)
                print(f"  [{col}] top valores en 2014-3 (n=50k): {dict(vc)}")


def main():
    from pyspark.sql import functions as F

    # Peso total en disco de data/clean/med_ofertas/
    total_bytes = sum(p.stat().st_size for p in CLEAN_DIR.rglob("*") if p.is_file())
    print(f"=== 1. PESO EN DISCO DE data/clean/med_ofertas/: {total_bytes / (1024**2):.2f} MB ===")

    spark = create_spark_session(app_name="BigData_Medicamentos_Auditoria_F1", cores=4, driver_memory="4g", shuffle_partitions=16)
    try:
        df = spark.read.parquet(str(CLEAN_DIR))
        cols = df.columns
        print(f"Columnas en capa clean ({len(cols)}): {cols}")

        # 2. Auditoria de PII y nulos en claves
        pii_prohibidas = {"rut_norm", "rutproveedor", "nombre_proveedor_raw", "nombreproveedor", "razonsocialproveedor"}
        pii_presentes = [c for c in cols if c.lower() in pii_prohibidas]
        print(f"\n=== 2. AUDITORIA DE PII Y CALIDAD ===")
        print(f"  Columnas PII crudas presentes: {pii_presentes if pii_presentes else 'NINGUNA (OK)'}")

        checks = df.agg(
            F.count("*").alias("total_filas"),
            F.sum(F.when(F.col("codigo_externo").isNull() | (F.length("codigo_externo") == 0), 1).otherwise(0)).alias("nulos_cod_ext"),
            F.sum(F.when(F.col("codigo_item").isNull() | (F.length("codigo_item") == 0), 1).otherwise(0)).alias("nulos_cod_item"),
            F.sum(F.when(F.col("prov_hmac").isNull() | (~F.col("prov_hmac").rlike("^PROV_[0-9a-f]{16}$")), 1).otherwise(0)).alias("hmac_invalidos"),
            F.sum(F.when(F.col("monto_unitario_clp_const").isNull() | (F.col("monto_unitario_clp_const") <= 0), 1).otherwise(0)).alias("montos_invalidos"),
            F.sum(F.when(F.col("es_ganadora").isNull(), 1).otherwise(0)).alias("nulos_es_ganadora"),
            F.countDistinct("prov_hmac").alias("proveedores_hmac_unicos"),
            F.countDistinct("codigo_externo").alias("licitaciones_unicas"),
            F.countDistinct("codigo_externo", "codigo_item").alias("items_unicos"),
        ).collect()[0]

        for k in checks.asDict():
            print(f"  {k:<26}: {checks[k]:,}")

        # 3. Duplicados entre particiones mensuales
        n_distinct_keys = df.select("codigo_externo", "codigo_item", "prov_hmac").distinct().count()
        dups_cross_month = checks["total_filas"] - n_distinct_keys
        print(f"  Duplicados cross-mes      : {dups_cross_month:,} (de {checks['total_filas']:,} filas)")

        # 4. Resumen por ano y ONU2
        print("\n=== 3. RESUMEN POR ANO Y ONU2 (51 = MEDICAMENTOS, 42 = INSUMOS) ===")
        by_year = (
            df.groupBy("year", "onu2")
            .agg(
                F.count("*").alias("filas"),
                F.countDistinct("codigo_externo", "codigo_item").alias("items_unicos"),
                F.sum(F.when(F.col("es_cenabast"), 1).otherwise(0)).alias("filas_cenabast"),
            )
            .orderBy("year", "onu2")
        )
        by_year.show(20, truncate=False)
        rows_yr = [r.asDict() for r in by_year.collect()]
        pd.DataFrame(rows_yr).to_csv(RESULTS_TABLES / "auditoria_fase1_por_anio.csv", index=False)
    finally:
        spark.stop()

    diagnosticar_2014_03_04()
    print("\n=== AUDITORIA FASE 1 COMPLETADA ===")


if __name__ == "__main__":
    main()
