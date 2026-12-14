r"""
Auditoria del bug multiLine=false en el ETL PySpark + verificacion de fila Sanderson $290 en 621-163-LP12:
  1) Inspecciona las 3 filas crudas completas de 621-163-LP12 en 2012-8.zip para confirmar
     que Sanderson $290 es un registro real de Cenabast y no una fila mezclada.
  2) En 5 meses representativos (1 por ano: 2011-7, 2012-7, 2013-7, 2014-7, 2015-7):
     compara PySpark multiLine=false vs multiLine=true en:
       - filas totales leidas
       - filas ONU 51+42
       - filas validas (Adjudicada + Aceptada + CLP/UF + monto>0)
       - items ideales (>=3 oferentes, 1 ganadora, >=2 perdedoras)
       - % exacto de perdida por multiLine=false
     y verifica si 4309-190-LP12 entra limpia en 2012-7 con multiLine=true.

Uso:
    .\.venv\Scripts\python.exe src/spark_etl/auditoria_bug_multiline_csv.py
"""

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
TMP_DIR = BASE_DIR / "data" / "tmp" / "audit_multiline"
SAMPLE_MONTHS = [(2011, 7), (2012, 7), (2013, 7), (2014, 7), (2015, 7)]


def norm_col(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.strip().lower().split())


def verificar_sanderson_621_163():
    print("=== 1. VERIFICACION FILAS CRUDAS DE 621-163-LP12 EN 2012-8.zip ===")
    zp = RAW_DIR / "2012-8.zip"
    with zipfile.ZipFile(zp, "r") as zf:
        cn = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        with zf.open(cn) as f:
            for ch in pd.read_csv(f, sep=";", encoding="cp1252", encoding_errors="replace",
                                  dtype=str, chunksize=100_000, low_memory=False, on_bad_lines="skip"):
                sub = ch[ch["CodigoExterno"].fillna("").str.strip() == "621-163-LP12"]
                if not sub.empty:
                    cols = [c for c in [
                        "CodigoExterno", "Codigoitem", "NombreOrganismo", "FechaPublicacion",
                        "FechaEnvioOferta", "RutProveedor", "NombreProveedor",
                        "Estado Oferta", "MontoUnitarioOferta", "Valor Total Ofertado",
                        "Oferta seleccionada", "CantidadAdjudicada",
                    ] if c in sub.columns]
                    print(sub[cols].to_string(index=False))
                    break


def medir_en_spark(spark, csv_path: Path, multiline: bool):
    from pyspark.sql import functions as F

    t0 = time.perf_counter()
    df_raw = (
        spark.read
        .option("header", "true")
        .option("sep", ";")
        .option("encoding", "cp1252")
        .option("quote", '"')
        .option("escape", '"')
        .option("multiLine", "true" if multiline else "false")
        .csv(str(csv_path))
    )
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

    n_tot = df.count()
    onu2 = F.substring(F.trim(F.col("codigoproductoonu")), 1, 2)
    df_salud = df.filter(onu2.isin("51", "42"))
    n_salud = df_salud.count()

    monto = F.regexp_replace(F.trim(F.col("montounitariooferta")), ",", ".").cast("double")
    mon = F.lower(F.trim(F.col("moneda de la oferta")))
    of_sel = F.lower(F.trim(F.col("oferta seleccionada")))

    df_val = df_salud.filter(
        (F.lower(F.trim(F.col("estado"))) == "adjudicada")
        & (F.lower(F.trim(F.col("estado oferta"))) == "aceptada")
        & of_sel.isin("seleccionada", "no seleccionada", "no sleccionada", "perdedora")
        & (mon.contains("peso") | mon.contains("fomento") | mon.isin("clp", "uf", "clf"))
        & (monto > 0)
        & (F.length(F.trim(F.col("codigoitem"))) > 0)
        & (F.length(F.trim(F.col("rutproveedor"))) > 0)
    )
    n_val = df_val.count()

    # Contar items ideales (>=3 oferentes distintos, 1 ganadora, >=2 perdedoras)
    df_ded = df_val.select(
        F.trim(F.col("codigoexterno")).alias("ce"),
        F.trim(F.col("codigoitem")).alias("ci"),
        F.trim(F.col("rutproveedor")).alias("rut"),
        F.when(of_sel == "seleccionada", F.lit(1)).otherwise(F.lit(0)).alias("gan"),
    ).groupBy("ce", "ci", "rut").agg(F.max("gan").alias("gan"))

    n_ideales = (
        df_ded.groupBy("ce", "ci")
        .agg(
            F.count("*").alias("n_of"),
            F.sum("gan").alias("n_gan"),
            F.sum(1 - F.col("gan")).alias("n_per"),
        )
        .filter((F.col("n_of") >= 3) & (F.col("n_gan") == 1) & (F.col("n_per") >= 2))
        .count()
    )

    # Verificar presencia de 4309-190-LP12 en 2012-7
    n_4309 = df_val.filter(F.trim(F.col("codigoexterno")) == "4309-190-LP12").count()
    return {
        "filas_tot": n_tot,
        "filas_salud": n_salud,
        "filas_val": n_val,
        "items_ideales": n_ideales,
        "filas_4309": n_4309,
        "seg": round(time.perf_counter() - t0, 1),
    }


def main():
    verificar_sanderson_621_163()

    print("\n=== 2. COMPARACION PYSPARK multiLine=false VS multiLine=true (5 MESES, 1 POR ANO) ===")
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    spark = create_spark_session(app_name="Audit_MultiLine_CSV", cores=4, driver_memory="4g", shuffle_partitions=16)
    rows = []
    try:
        for yr, mo in SAMPLE_MONTHS:
            zp = RAW_DIR / f"{yr}-{mo}.zip"
            bdir = TMP_DIR / f"{yr}-{mo}"
            if bdir.exists():
                shutil.rmtree(bdir)
            bdir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                cn = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
                zf.extract(cn, bdir)
            csv_p = bdir / cn

            try:
                r_false = medir_en_spark(spark, csv_p, multiline=False)
                r_true = medir_en_spark(spark, csv_p, multiline=True)
                diff_id = r_true["items_ideales"] - r_false["items_ideales"]
                pct_loss = (diff_id / r_true["items_ideales"] * 100) if r_true["items_ideales"] else 0.0
                row = {
                    "mes": f"{yr}-{mo:02d}",
                    "tot_false": r_false["filas_tot"],
                    "tot_true": r_true["filas_tot"],
                    "salud_false": r_false["filas_salud"],
                    "salud_true": r_true["filas_salud"],
                    "ideales_false": r_false["items_ideales"],
                    "ideales_true": r_true["items_ideales"],
                    "perdidos": diff_id,
                    "pct_perdida": round(pct_loss, 2),
                    "t_false_s": r_false["seg"],
                    "t_true_s": r_true["seg"],
                    "4309_false": r_false["filas_4309"],
                    "4309_true": r_true["filas_4309"],
                }
                rows.append(row)
                print(
                    f"  {row['mes']} | ideales: {row['ideales_false']:,} (false) vs {row['ideales_true']:,} (true) "
                    f"| perdidos={row['perdidos']:+,} ({row['pct_perdida']:+.2f}%) "
                    f"| tiempo: {row['t_false_s']}s vs {row['t_true_s']}s",
                    flush=True,
                )
            finally:
                shutil.rmtree(bdir, ignore_errors=True)
    finally:
        spark.stop()
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    df_res = pd.DataFrame(rows)
    print("\nResumen completo:")
    print(df_res.to_string(index=False))
    tot_f = df_res["ideales_false"].sum()
    tot_t = df_res["ideales_true"].sum()
    print(f"\nPERDIDA AGREGADA EN 5 MESES: {tot_t - tot_f:+,} items ideales ({(tot_t - tot_f)/tot_t*100:.2f}%)")


if __name__ == "__main__":
    main()
