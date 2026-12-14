r"""
Fase 1 - Paso 3: ETL completo en PySpark (100% JVM, por lotes mensuales) sobre los
60 meses de todo ChileCompra (2011-2015):
  - Lectura de todos los rubros en PySpark (CSV desde ZIP en data/tmp/etl_batch/)
  - Normalizacion de las 3 variantes de esquema (2011-2015) y notacion cientifica con coma
  - Conversion de UF a CLP nominal y deflacion con IPC a CLP constantes (base dic-2015)
  - Seudonimización deterministica RFC 2104 HMAC-SHA256 nativa en Spark SQL (clave local)
  - Filtro de medicamentos (ONU 51) e insumos medicos (ONU 42) dentro de Spark
  - Consolidacion de ofertas alternativas a 1 fila por (codigo_externo, codigo_item, prov_hmac)
  - Escritura de Parquet particionado en data/clean/med_ofertas/year=YYYY/month=MM/
  - Registro del embudo de exclusiones en results/tables/embudo_exclusiones_mensual.csv
    y results/tables/embudo_exclusiones.csv
  - Mapeo local de proveedores solo en data/private_keys/proveedores_map.parquet (fuera de Git)

Uso:
    .\.venv\Scripts\python.exe src/spark_etl/fase1_paso3_etl_pyspark.py
    (Opcional para prueba rapida: --limit 2)
"""

import argparse
import hashlib
import shutil
import sys
import time
import unicodedata
import zipfile
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_config import BASE_DIR, create_spark_session

RAW_DIR = BASE_DIR / "data" / "raw"
TMP_ETL_DIR = BASE_DIR / "data" / "tmp" / "etl_batch"
CLEAN_DIR = BASE_DIR / "data" / "clean" / "med_ofertas"
KEY_PATH = BASE_DIR / "data" / "private_keys" / "hmac_secret.key"
PRIV_MAP_DIR = BASE_DIR / "data" / "private_keys" / "proveedores_map_parts"
PRIV_MAP_FINAL = BASE_DIR / "data" / "private_keys" / "proveedores_map.parquet"
RESULTS_TABLES = BASE_DIR / "results" / "tables"


def norm_col(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.strip().lower().split())


def preparar_hmac_pads(key_path: Path):
    """Precalcula ipad y opad (64 bytes cada uno) para HMAC-SHA256 RFC 2104 en Spark SQL."""
    raw_key = bytes.fromhex(key_path.read_text(encoding="utf-8").strip())
    if len(raw_key) > 64:
        raw_key = hashlib.sha256(raw_key).digest()
    key_block = raw_key.ljust(64, b"\x00")
    ipad = bytes(b ^ 0x36 for b in key_block).hex()
    opad = bytes(b ^ 0x5C for b in key_block).hex()
    return ipad, opad


def cargar_tablas_deflacion():
    """Construye tabla mensual de UF promedio y factor deflactor IPC (base dic-2015 = 1.0)."""
    uf_df = pd.read_csv(RAW_DIR / "uf_2011_2015.csv")
    uf_df["ym"] = uf_df["fecha"].astype(str).str[:7]
    uf_mes = uf_df.groupby("ym", as_index=False)["valor"].mean().rename(columns={"valor": "uf_mes"})

    ipc_df = pd.read_csv(RAW_DIR / "ipc_2011_2015.csv").sort_values("fecha").reset_index(drop=True)
    ipc_df["ym"] = ipc_df["fecha"].astype(str).str[:7]
    # Indice acumulado a partir de variacion mensual (%) del IPC
    indice = 100.0
    indices = []
    for var_pct in ipc_df["valor"]:
        indice = indice * (1.0 + float(var_pct) / 100.0)
        indices.append(indice)
    ipc_df["ipc_indice"] = indices
    base_dic2015 = ipc_df["ipc_indice"].iloc[-1]
    ipc_df["factor_clp_dic2015"] = base_dic2015 / ipc_df["ipc_indice"]

    merged = pd.merge(uf_mes, ipc_df[["ym", "factor_clp_dic2015"]], on="ym", how="outer").sort_values("ym")
    merged["uf_mes"] = merged["uf_mes"].ffill().bfill()
    merged["factor_clp_dic2015"] = merged["factor_clp_dic2015"].ffill().bfill()
    return {
        row["ym"]: (float(row["uf_mes"]), float(row["factor_clp_dic2015"]))
        for _, row in merged.iterrows()
    }


def extraer_csv_mes(zip_path: Path, dest_dir: Path) -> Path:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt"))]
        if not csv_names:
            raise FileNotFoundError(f"Sin CSV dentro de {zip_path.name}")
        target = csv_names[0]
        zf.extract(target, dest_dir)
    return dest_dir / target


def procesar_mes(spark, year: int, month: int, ipad_hex: str, opad_hex: str, uf_mes: float, factor_ipc: float):
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    t0 = time.perf_counter()
    zip_path = RAW_DIR / f"{year}-{month}.zip"
    batch_tmp = TMP_ETL_DIR / f"{year}-{month}"
    out_partition = CLEAN_DIR / f"year={year}" / f"month={month:02d}"

    csv_path = extraer_csv_mes(zip_path, batch_tmp)
    try:
        df_raw = (
            spark.read
            .option("header", "true")
            .option("sep", ";")
            .option("encoding", "cp1252")
            .option("quote", '"')
            .option("escape", '"')
            .option("multiLine", "true")
            .csv(str(csv_path))
        )

        # 1. Normalizar nombres de columnas (unifica las 3 variantes 2011-2015)
        seen = {}
        renamed = []
        for c in df_raw.columns:
            nc = norm_col(c)
            if nc in seen:
                seen[nc] += 1
                nc = f"{nc}_dup{seen[nc]}"
            else:
                seen[nc] = 0
            renamed.append(nc)
        df = df_raw.toDF(*renamed)

        # Resolver columna de nombre producto (generico vs genrico)
        prod_col = "nombre producto generico" if "nombre producto generico" in df.columns else "nombre producto genrico"

        def col_or_null(name: str):
            return F.col(name) if name in df.columns else F.lit(None).cast("string")

        n_brutas = df.count()

        # 2. Seleccionar columnas canonicas y filtrar ONU 51 y 42 dentro de Spark
        df_sel = df.select(
            F.trim(col_or_null("codigo")).alias("codigo_licitacion"),
            F.trim(col_or_null("codigoexterno")).alias("codigo_externo"),
            F.trim(col_or_null("link")).alias("link"),
            F.trim(col_or_null("nombre")).alias("nombre_licitacion"),
            F.trim(col_or_null("estado")).alias("estado_licitacion"),
            F.trim(col_or_null("tipo")).alias("tipo_licitacion"),
            F.trim(col_or_null("codigoorganismo")).alias("codigo_organismo"),
            F.trim(col_or_null("nombreorganismo")).alias("nombre_organismo"),
            F.trim(col_or_null("regionunidad")).alias("region_unidad"),
            F.trim(col_or_null("fechapublicacion")).alias("fecha_publicacion"),
            F.trim(col_or_null("fechacierre")).alias("fecha_cierre"),
            F.trim(col_or_null("fechaadjudicacion")).alias("fecha_adjudicacion"),
            F.trim(col_or_null("codigoitem")).alias("codigo_item"),
            F.trim(col_or_null("correlativo")).alias("correlativo"),
            F.trim(col_or_null("codigoproductoonu")).alias("codigo_onu"),
            F.substring(F.trim(col_or_null("codigoproductoonu")), 1, 2).alias("onu2"),
            F.trim(col_or_null("rubro1")).alias("rubro1"),
            F.trim(col_or_null("rubro2")).alias("rubro2"),
            F.trim(col_or_null("rubro3")).alias("rubro3"),
            F.trim(col_or_null(prod_col)).alias("nombre_producto"),
            F.trim(col_or_null("descripcion linea adquisicion")).alias("descripcion_item"),
            F.trim(col_or_null("unidadmedida")).alias("unidad_medida"),
            F.trim(col_or_null("cantidad")).alias("cantidad_raw"),
            F.upper(F.regexp_replace(F.trim(col_or_null("rutproveedor")), r"[^0-9Kk]", "")).alias("rut_norm"),
            F.trim(col_or_null("nombreproveedor")).alias("nombre_proveedor_raw"),
            F.lower(F.trim(col_or_null("estado oferta"))).alias("estado_oferta"),
            F.lower(F.trim(col_or_null("moneda de la oferta"))).alias("moneda_oferta"),
            F.trim(col_or_null("cantidad ofertada")).alias("cantidad_ofertada_raw"),
            F.trim(col_or_null("montounitariooferta")).alias("monto_unitario_raw"),
            F.trim(col_or_null("valor total ofertado")).alias("valor_total_raw"),
            F.lower(F.trim(col_or_null("oferta seleccionada"))).alias("oferta_sel_norm"),
            F.trim(col_or_null("cantidadadjudicada")).alias("cantidad_adj_raw"),
            F.trim(col_or_null("montolineaadjudica")).alias("monto_adj_raw"),
        ).filter(F.col("onu2").isin("51", "42"))

        df_sel = df_sel.cache()
        n_onu = df_sel.count()

        # 3. Parseo numerico seguro (coma decimal + notacion cientifica) y moneda
        def to_double(col_name: str):
            return F.regexp_replace(F.col(col_name), ",", ".").cast("double")

        df_num = (
            df_sel
            .withColumn("cantidad_solicitada", to_double("cantidad_raw"))
            .withColumn("cantidad_ofertada", to_double("cantidad_ofertada_raw"))
            .withColumn("monto_unitario_orig", to_double("monto_unitario_raw"))
            .withColumn("valor_total_orig", to_double("valor_total_raw"))
            .withColumn("cantidad_adjudicada", to_double("cantidad_adj_raw"))
            .withColumn("monto_adjudicado_orig", to_double("monto_adj_raw"))
            .withColumn(
                "moneda_norm",
                F.when(F.col("moneda_oferta").contains("peso") | (F.col("moneda_oferta") == "clp"), F.lit("CLP"))
                 .when(F.col("moneda_oferta").contains("fomento") | (F.col("moneda_oferta").isin("uf", "clf")), F.lit("UF"))
                 .when(F.col("moneda_oferta").contains("dolar") | (F.col("moneda_oferta") == "usd"), F.lit("USD"))
                 .otherwise(F.lit("OTRA")),
            )
            .withColumn(
                "es_ganadora",
                F.when(F.col("oferta_sel_norm") == "seleccionada", F.lit(True))
                 .when(F.col("oferta_sel_norm").isin("no seleccionada", "no sleccionada", "perdedora"), F.lit(False))
                 .otherwise(F.lit(None).cast("boolean")),
            )
            .withColumn(
                "es_cenabast",
                F.upper(F.coalesce(F.col("nombre_organismo"), F.lit(""))).rlike("CENABAST|CENTRAL DE ABASTECIMIENTO"),
            )
            # HMAC-SHA256 RFC 2104 nativo en JVM
            .withColumn(
                "prov_hmac",
                F.concat(
                    F.lit("PROV_"),
                    F.substring(
                        F.sha2(
                            F.concat(
                                F.unhex(F.lit(opad_hex)),
                                F.unhex(
                                    F.sha2(
                                        F.concat(
                                            F.unhex(F.lit(ipad_hex)),
                                            F.encode(F.coalesce(F.col("rut_norm"), F.lit("")), "UTF-8"),
                                        ),
                                        256,
                                    )
                                ),
                            ),
                            256,
                        ),
                        1,
                        16,
                    ),
                ),
            )
        )

        # Guardar mapeo local de proveedores (solo en data/private_keys/)
        priv_part = PRIV_MAP_DIR / f"ym={year}-{month:02d}"
        if priv_part.exists():
            shutil.rmtree(priv_part)
        (
            df_num.filter(F.length("rut_norm") > 0)
            .select("prov_hmac", "rut_norm", "nombre_proveedor_raw")
            .dropDuplicates(["prov_hmac"])
            .write.mode("overwrite")
            .parquet(str(priv_part))
        )

        # 4. Filtros de calidad + conversion a CLP constantes (base dic-2015)
        df_adj_ac = df_num.filter(
            (F.lower(F.col("estado_licitacion")) == "adjudicada")
            & (F.col("estado_oferta") == "aceptada")
            & F.col("es_ganadora").isNotNull()
            & (F.length(F.col("codigo_item")) > 0)
            & (F.length(F.col("rut_norm")) > 0)
        )
        n_adj_ac = df_adj_ac.count()

        df_mon = (
            df_adj_ac
            .filter(F.col("moneda_norm").isin("CLP", "UF") & (F.col("monto_unitario_orig") > 0))
            .withColumn(
                "monto_unitario_clp_nom",
                F.when(F.col("moneda_norm") == "UF", F.col("monto_unitario_orig") * F.lit(uf_mes))
                 .otherwise(F.col("monto_unitario_orig")),
            )
            .withColumn(
                "valor_total_clp_nom",
                F.when(F.col("moneda_norm") == "UF", F.col("valor_total_orig") * F.lit(uf_mes))
                 .otherwise(F.col("valor_total_orig")),
            )
            .withColumn("monto_unitario_clp_const", F.col("monto_unitario_clp_nom") * F.lit(factor_ipc))
            .withColumn("valor_total_clp_const", F.col("valor_total_clp_nom") * F.lit(factor_ipc))
            .withColumn("uf_mes_aplicada", F.lit(uf_mes))
            .withColumn("factor_ipc_dic2015", F.lit(factor_ipc))
        )
        n_mon_pos = df_mon.count()

        # 5. Consolidar ofertas alternativas: 1 fila por (codigo_externo, codigo_item, prov_hmac)
        # Prioridad: oferta ganadora primero; si ambas pierden, la de menor monto unitario.
        w_prov = Window.partitionBy("codigo_externo", "codigo_item", "prov_hmac").orderBy(
            F.col("es_ganadora").desc(),
            F.col("monto_unitario_clp_const").asc(),
        )
        df_cons = (
            df_mon
            .withColumn("_rn", F.row_number().over(w_prov))
            .filter(F.col("_rn") == 1)
            .drop("_rn")
            # Eliminar PII cruda antes de escribir capa clean
            .drop("rut_norm", "nombre_proveedor_raw",
                  "cantidad_raw", "cantidad_ofertada_raw", "monto_unitario_raw",
                  "valor_total_raw", "cantidad_adj_raw", "monto_adj_raw", "oferta_sel_norm")
            .cache()
        )
        n_cons = df_cons.count()

        # 6. Conteos a nivel de item para el embudo
        item_stats = df_cons.groupBy("codigo_externo", "codigo_item").agg(
            F.count("*").alias("n_oferentes"),
            F.sum(F.when(F.col("es_ganadora"), 1).otherwise(0)).alias("n_ganadoras"),
            F.sum(F.when(~F.col("es_ganadora"), 1).otherwise(0)).alias("n_perdedoras"),
        ).agg(
            F.count("*").alias("items_unicos"),
            F.sum(F.when((F.col("n_oferentes") >= 3) & (F.col("n_ganadoras") == 1) & (F.col("n_perdedoras") >= 2), 1).otherwise(0)).alias("items_ideales"),
            F.sum(F.when((F.col("n_oferentes") >= 3) & (F.col("n_ganadoras") > 1) & (F.col("n_perdedoras") >= 2), 1).otherwise(0)).alias("items_multi_gan"),
            F.sum(F.when((F.col("n_oferentes") >= 3) & (F.col("n_ganadoras") == 0), 1).otherwise(0)).alias("items_sin_gan"),
        ).collect()[0]

        # 7. Escribir particion limpia en Parquet
        if out_partition.exists():
            shutil.rmtree(out_partition)
        df_cons.coalesce(2).write.mode("overwrite").parquet(str(out_partition))

        df_sel.unpersist()
        df_cons.unpersist()

        elapsed = time.perf_counter() - t0
        return {
            "year": year,
            "month": month,
            "filas_brutas_chilecompra": int(n_brutas),
            "filas_onu_51_42": int(n_onu),
            "filas_adj_aceptada": int(n_adj_ac),
            "filas_moneda_monto_pos": int(n_mon_pos),
            "filas_consolidadas_1_por_prov": int(n_cons),
            "items_unicos_consolidados": int(item_stats["items_unicos"] or 0),
            "items_ideales_ge3_1gan_ge2per": int(item_stats["items_ideales"] or 0),
            "items_multi_gan_ge2per": int(item_stats["items_multi_gan"] or 0),
            "items_sin_gan_ge3": int(item_stats["items_sin_gan"] or 0),
            "tiempo_seg": round(elapsed, 2),
        }
    finally:
        # Limpiar CSV temporal inmediatamente tras cada lote mensual
        if batch_tmp.exists():
            shutil.rmtree(batch_tmp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="ETL mensual en PySpark (2011-2015)")
    parser.add_argument("--years", nargs="+", type=int, default=[2011, 2012, 2013, 2014, 2015])
    parser.add_argument("--limit", type=int, default=0, help="Procesar solo los primeros N meses (0 = todos)")
    parser.add_argument("--force", action="store_true", help="Reprocesar meses aunque ya exista _SUCCESS")
    args = parser.parse_args()

    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    PRIV_MAP_DIR.mkdir(parents=True, exist_ok=True)

    ipad_hex, opad_hex = preparar_hmac_pads(KEY_PATH)
    defl_map = cargar_tablas_deflacion()

    # Cargar log mensual previo si existe (para reanudacion limpia)
    monthly_csv = RESULTS_TABLES / "embudo_exclusiones_mensual.csv"
    existing_rows = {}
    if monthly_csv.exists() and not args.force:
        prev = pd.read_csv(monthly_csv)
        for _, r in prev.iterrows():
            existing_rows[(int(r["year"]), int(r["month"]))] = r.to_dict()

    spark = create_spark_session(app_name="BigData_Medicamentos_ETL_Fase1", cores=4, driver_memory="4g", shuffle_partitions=16)
    print(f"Spark {spark.version} iniciado. Procesando anos: {args.years}")

    t_total = time.perf_counter()
    processed_count = 0

    try:
        for year in args.years:
            for month in range(1, 13):
                if args.limit > 0 and processed_count >= args.limit:
                    break
                out_part = CLEAN_DIR / f"year={year}" / f"month={month:02d}"
                if (out_part / "_SUCCESS").exists() and (year, month) in existing_rows and not args.force:
                    print(f"  [SKIP] {year}-{month:02d} ya procesado.")
                    processed_count += 1
                    continue

                ym_key = f"{year}-{month:02d}"
                uf_mes, factor_ipc = defl_map[ym_key]
                stats = procesar_mes(spark, year, month, ipad_hex, opad_hex, uf_mes, factor_ipc)
                existing_rows[(year, month)] = stats
                processed_count += 1
                print(
                    f"  [OK] {ym_key} | brutas={stats['filas_brutas_chilecompra']:>9,} | "
                    f"ONU51+42={stats['filas_onu_51_42']:>7,} | "
                    f"ideales={stats['items_ideales_ge3_1gan_ge2per']:>6,} | "
                    f"{stats['tiempo_seg']:5.1f}s",
                    flush=True,
                )

                # Guardar avance incremental tras cada mes
                pd.DataFrame(sorted(existing_rows.values(), key=lambda x: (x["year"], x["month"]))).to_csv(
                    monthly_csv, index=False
                )
            if args.limit > 0 and processed_count >= args.limit:
                break

        # Consolidar tabla de mapeo local de proveedores (solo data/private_keys/)
        if PRIV_MAP_DIR.exists() and any(PRIV_MAP_DIR.iterdir()):
            df_map = spark.read.parquet(str(PRIV_MAP_DIR)).dropDuplicates(["prov_hmac"])
            if PRIV_MAP_FINAL.exists():
                shutil.rmtree(PRIV_MAP_FINAL)
            df_map.coalesce(1).write.mode("overwrite").parquet(str(PRIV_MAP_FINAL))
            print(f"\nMapeo local HMAC guardado en {PRIV_MAP_FINAL.relative_to(BASE_DIR)} (excluido de Git).")
    finally:
        spark.stop()

    # Resumen agregado del embudo
    df_m = pd.DataFrame(sorted(existing_rows.values(), key=lambda x: (x["year"], x["month"])))
    df_m.to_csv(monthly_csv, index=False)

    tot = df_m.drop(columns=["year", "month"]).sum()
    resumen = pd.DataFrame([
        {"etapa": "1. Filas brutas todo ChileCompra (PySpark)", "conteo": int(tot["filas_brutas_chilecompra"])},
        {"etapa": "2. Filas ONU 51 (Medicamentos) + ONU 42 (Insumos)", "conteo": int(tot["filas_onu_51_42"])},
        {"etapa": "3. Filas Adjudicada + Oferta Aceptada + Claves validas", "conteo": int(tot["filas_adj_aceptada"])},
        {"etapa": "4. Filas Moneda CLP/UF + Monto unitario > 0", "conteo": int(tot["filas_moneda_monto_pos"])},
        {"etapa": "5. Filas consolidadas (1 oferta por item y oferente)", "conteo": int(tot["filas_consolidadas_1_por_prov"])},
        {"etapa": "6. Items unicos consolidados", "conteo": int(tot["items_unicos_consolidados"])},
        {"etapa": "7. Items ideales (>=3 oferentes, 1 ganadora, >=2 perdedoras)", "conteo": int(tot["items_ideales_ge3_1gan_ge2per"])},
        {"etapa": "8. Items multi-ganadora (>=3 oferentes, >1 ganadora, >=2 perd.)", "conteo": int(tot["items_multi_gan_ge2per"])},
        {"etapa": "9. Items sin ganadora marcada (>=3 oferentes)", "conteo": int(tot["items_sin_gan_ge3"])},
    ])
    resumen_csv = RESULTS_TABLES / "embudo_exclusiones.csv"
    resumen.to_csv(resumen_csv, index=False)

    print(f"\n=== ETL FASE 1 COMPLETADO EN {(time.perf_counter() - t_total)/60:.1f} MIN ({len(df_m)} meses) ===")
    print(resumen.to_string(index=False))


if __name__ == "__main__":
    main()
