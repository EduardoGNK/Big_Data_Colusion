"""
Configuracion compartida de PySpark local para Windows (JDK 17 + HADOOP_HOME local).
"""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
HADOOP_DIR = BASE_DIR / "tools" / "hadoop"


def configurar_entorno_spark():
    # 1. Asegurar JDK 17 (64-bit)
    if not os.environ.get("JAVA_HOME") or "1.8" in os.environ.get("JAVA_HOME", ""):
        adoptium = Path(r"C:\Program Files\Eclipse Adoptium")
        if adoptium.exists():
            jdks = sorted(adoptium.glob("jdk-17*"), reverse=True)
            if jdks:
                os.environ["JAVA_HOME"] = str(jdks[0])
                os.environ["PATH"] = f"{jdks[0] / 'bin'};{os.environ.get('PATH', '')}"

    # 2. Configurar HADOOP_HOME local (winutils.exe + hadoop.dll)
    if HADOOP_DIR.exists():
        os.environ["HADOOP_HOME"] = str(HADOOP_DIR)
        os.environ["hadoop.home.dir"] = str(HADOOP_DIR)
        bin_dir = str(HADOOP_DIR / "bin")
        if bin_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = f"{bin_dir};{os.environ.get('PATH', '')}"

    # 3. Asegurar que Spark use el Python del .venv
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


def create_spark_session(
    app_name: str = "BigData_Medicamentos",
    cores: int = 4,
    driver_memory: str = "4g",
    shuffle_partitions: int = 16,
):
    configurar_entorno_spark()
    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder
        .appName(app_name)
        .master(f"local[{cores}]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.ui.showConsoleProgress", "false")
    )
    if HADOOP_DIR.exists():
        builder = builder.config("spark.hadoop.hadoop.home.dir", str(HADOOP_DIR))

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
