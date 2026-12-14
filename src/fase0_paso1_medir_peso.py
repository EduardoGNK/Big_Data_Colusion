"""
Fase 0 - Paso 1: Medir peso comprimido, CSV descomprimido y Parquet de 1 mes reciente.
Uso:
    python src/fase0_paso1_medir_peso.py
Requisitos:
    - Colocar 1 archivo mensual (.zip) descargado de datos-abiertos.chilecompra.cl/descargas
      dentro de data/raw/
    - Paquetes opcionales para conversion a Parquet: pandas y pyarrow
"""

import csv
import os
import platform
import shutil
import sys
import time
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
TMP_DIR = BASE_DIR / "data" / "tmp" / "paso1"


def mb(num_bytes: int) -> float:
    return num_bytes / (1024 * 1024)


def detectar_encoding_y_delimitador(csv_path: Path):
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]
    sample_text = None
    used_enc = None
    for enc in encodings:
        try:
            with open(csv_path, "r", encoding=enc) as f:
                sample_text = f.read(65536)
            used_enc = enc
            break
        except UnicodeDecodeError:
            continue

    if sample_text is None:
        return "latin-1", ";"

    first_line = sample_text.splitlines()[0] if sample_text else ""
    candidatos = [";", ",", "\t", "|"]
    delim = max(candidatos, key=lambda d: first_line.count(d))
    return used_enc, delim


def convertir_a_parquet_por_bloques(csv_path: Path, parquet_path: Path, encoding: str, sep: str):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.perf_counter()
    writer = None
    total_rows = 0
    num_cols = 0

    try:
        chunks = pd.read_csv(
            csv_path,
            sep=sep,
            encoding=encoding,
            dtype=str,
            chunksize=100_000,
            low_memory=False,
            on_bad_lines="warn",
        )
        for chunk in chunks:
            if num_cols == 0:
                num_cols = len(chunk.columns)
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(parquet_path, table.schema, compression="snappy")
            writer.write_table(table)
            total_rows += len(chunk)
    finally:
        if writer is not None:
            writer.close()

    elapsed = time.perf_counter() - t0
    return total_rows, num_cols, elapsed


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Info basica de entorno y disco
    disk = shutil.disk_usage(BASE_DIR)
    print("=== ENTORNO Y DISCO ===")
    print(f"SO: {platform.platform()} | Python: {sys.version.split()[0]}")
    print(f"CPU logicos: {os.cpu_count()}")
    print(
        f"Disco ({BASE_DIR.drive or BASE_DIR}): "
        f"{disk.free / (1024**3):.2f} GB libres de {disk.total / (1024**3):.2f} GB"
    )

    # 2. Buscar archivo .zip o .7z en data/raw/
    archives = sorted(
        list(RAW_DIR.glob("*.zip")) + list(RAW_DIR.glob("*.7z")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not archives:
        print("\n[!] No se encontro ningun archivo .zip ni .7z en data/raw/.")
        print("    Descarga 1 archivo mensual de licitaciones desde:")
        print("    https://datos-abiertos.chilecompra.cl/descargas")
        print(f"    y guardalo en: {RAW_DIR}")
        sys.exit(1)

    zip_path = archives[0]
    zip_size = zip_path.stat().st_size
    print("\n=== ARCHIVO COMPRIMIDO ===")
    print(f"Archivo: {zip_path.name}")
    print(f"Peso comprimido: {mb(zip_size):.2f} MB")

    # 3. Limpiar TMP_DIR y extraer
    for item in TMP_DIR.iterdir():
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)

    print(f"\nExtrayendo {zip_path.suffix} en data/tmp/paso1/ ...")
    if zip_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(TMP_DIR)
    elif zip_path.suffix.lower() == ".7z":
        try:
            import py7zr
            with py7zr.SevenZipFile(zip_path, mode="r") as zf:
                zf.extractall(path=TMP_DIR)
        except ImportError:
            print("[!] El archivo es .7z y falta py7zr. Instala con: pip install py7zr")
            sys.exit(1)

    extracted = [p for p in TMP_DIR.rglob("*") if p.is_file()]
    print(f"Archivos extraidos ({len(extracted)}):")
    csv_files = []
    total_uncompressed = 0
    for f in extracted:
        sz = f.stat().st_size
        total_uncompressed += sz
        print(f"  - {f.relative_to(TMP_DIR)} ({mb(sz):.2f} MB)")
        if f.suffix.lower() in {".csv", ".txt"}:
            csv_files.append(f)

    print(f"Peso total descomprimido: {mb(total_uncompressed):.2f} MB")

    if not csv_files:
        print("\n[!] No se encontraron archivos .csv/.txt dentro del ZIP.")
        sys.exit(1)

    # 4. Verificar pandas y pyarrow antes de convertir
    try:
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
    except ImportError as e:
        print(f"\n[!] Falta paquete para convertir a Parquet: {e}")
        print("    Instala con: pip install pandas pyarrow")
        sys.exit(1)

    print("\n=== CONVERSION A PARQUET (SNAPPY) ===")
    total_parquet = 0
    for csv_path in csv_files:
        enc, delim = detectar_encoding_y_delimitador(csv_path)
        parquet_path = TMP_DIR / f"{csv_path.stem}.parquet"
        rows, cols, secs = convertir_a_parquet_por_bloques(csv_path, parquet_path, enc, delim)
        pq_size = parquet_path.stat().st_size
        csv_size = csv_path.stat().st_size
        total_parquet += pq_size
        ratio_csv_pq = (csv_size / pq_size) if pq_size > 0 else 0
        print(f"CSV: {csv_path.name}")
        print(f"  Encoding detectado: {enc} | Delimitador: {repr(delim)}")
        print(f"  Filas: {rows:,} | Columnas: {cols}")
        print(f"  Peso CSV: {mb(csv_size):.2f} MB -> Parquet: {mb(pq_size):.2f} MB "
              f"(compresion {ratio_csv_pq:.2f}x) en {secs:.1f} s")

    print("\n=== RESUMEN PARA ESTIMACION DE DISCO ===")
    print(f"1 mes -> ZIP: {mb(zip_size):.2f} MB | CSV: {mb(total_uncompressed):.2f} MB | Parquet: {mb(total_parquet):.2f} MB")
    print(f"Proyeccion 12 meses (solo Parquet): {(mb(total_parquet) * 12) / 1024:.2f} GB")
    print(f"Proyeccion 36 meses (solo Parquet): {(mb(total_parquet) * 36) / 1024:.2f} GB")


if __name__ == "__main__":
    main()
