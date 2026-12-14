"""
Fase 1 - Paso 1:
  1) Descargar automaticamente los meses faltantes de 2011-2015 (60 meses) en data/raw/
     reutilizando los 12 meses de 2012 ya descargados.
  2) Auditar el encabezado (esquema) de los 60 archivos ZIP para detectar cualquier
     cambio de columnas entre 2011 y 2015 antes de construir el ETL en PySpark.
  3) Descargar las series UF e IPC 2011-2015 desde mindicador.cl (datos Banco Central)
     y guardarlas en data/raw/uf_2011_2015.csv e ipc_2011_2015.csv.
  4) Generar la clave secreta local HMAC-SHA256 en data/private_keys/hmac_secret.key
     (solo si no existe; nunca se imprime en pantalla ni se sube a Git).

Uso:
    python src/spark_etl/fase1_paso1_descargar_datos.py
"""

import json
import secrets
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
KEY_DIR = BASE_DIR / "data" / "private_keys"
RESULTS_DIR = BASE_DIR / "results" / "tables"

YEARS = [2011, 2012, 2013, 2014, 2015]
HEADERS = {"User-Agent": "Mozilla/5.0 (BigData-UDP-Fase1)"}


def norm_col(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.strip().lower().split())


def download_with_retry(url: str, dest: Path, retries: int = 3, timeout: int = 120):
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_dest, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp_dest.replace(dest)
            return dest.stat().st_size
        except Exception as e:
            if tmp_dest.exists():
                tmp_dest.unlink()
            if attempt == retries:
                raise e
            time.sleep(2 * attempt)


def inspect_header(zip_path: Path):
    with zipfile.ZipFile(zip_path, "r") as zf:
        csvs = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt"))]
        if not csvs:
            return None, [], None
        with zf.open(csvs[0]) as f:
            raw_line = f.readline()
        line = raw_line.decode("cp1252", errors="replace").strip()
        sep = max([";", ",", "\t"], key=lambda d: line.count(d))
        cols = [c.strip().strip('"') for c in line.split(sep)]
        return csvs[0], cols, sep


def descargar_indicadores():
    print("\n=== 3. DESCARGA DE SERIES UF E IPC (2011-2015) ===")
    for ind in ("uf", "ipc"):
        rows = []
        for year in YEARS:
            url = f"https://mindicador.cl/api/{ind}/{year}"
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in data.get("serie", []):
                rows.append({
                    "anio": year,
                    "fecha": str(item["fecha"])[:10],
                    "valor": float(item["valor"]),
                })
        df_ind = pd.DataFrame(rows).drop_duplicates(subset=["fecha"]).sort_values("fecha")
        out_csv = RAW_DIR / f"{ind}_2011_2015.csv"
        df_ind.to_csv(out_csv, index=False)
        print(
            f"  {ind.upper()}: {len(df_ind):,} registros "
            f"({df_ind['fecha'].min()} a {df_ind['fecha'].max()}) -> {out_csv.relative_to(BASE_DIR)}"
        )


def asegurar_clave_hmac():
    print("\n=== 4. CLAVE SECRETA HMAC-SHA256 (SOLO LOCAL) ===")
    KEY_DIR.mkdir(parents=True, exist_ok=True)
    key_path = KEY_DIR / "hmac_secret.key"
    if key_path.exists() and key_path.stat().st_size >= 32:
        print(f"  Clave HMAC ya existe en {key_path.relative_to(BASE_DIR)} (no se sobrescribe).")
    else:
        key_path.write_text(secrets.token_hex(32), encoding="utf-8")
        print(f"  Clave HMAC generada (256 bits) en {key_path.relative_to(BASE_DIR)} (excluida de Git).")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. DESCARGA AUTOMATICA DE LICITACIONES 2011-2015 (60 MESES) ===")
    total_bytes = 0
    downloaded = 0
    skipped = 0
    failed = []
    zip_files = []

    t0 = time.perf_counter()
    for year in YEARS:
        for month in range(1, 13):
            fname = f"{year}-{month}.zip"
            dest = RAW_DIR / fname
            url = f"https://transparenciachc.blob.core.windows.net/lic-da/{fname}"
            if dest.exists() and dest.stat().st_size > 100_000:
                skipped += 1
                total_bytes += dest.stat().st_size
                zip_files.append((year, month, dest))
                continue
            try:
                sz = download_with_retry(url, dest)
                downloaded += 1
                total_bytes += sz
                zip_files.append((year, month, dest))
                print(f"  [OK] {fname:<12} ({sz / (1024*1024):5.1f} MB)", flush=True)
            except Exception as e:
                failed.append((fname, str(e)))
                print(f"  [ERROR] {fname}: {e}", flush=True)

    elapsed = time.perf_counter() - t0
    print(
        f"\nResumen descarga: {downloaded} descargados, {skipped} ya existian, "
        f"{len(failed)} errores | Total ZIP: {total_bytes / (1024**3):.2f} GB en {elapsed:.1f} s"
    )
    if failed:
        print("Archivos fallidos:", failed)

    print("\n=== 2. AUDITORIA DE ESQUEMAS EN TODOS LOS MESES (2011-2015) ===")
    schema_groups = defaultdict(list)
    seps = set()
    for year, month, zp in zip_files:
        _, cols, sep = inspect_header(zp)
        seps.add(sep)
        sig = tuple(norm_col(c) for c in cols)
        schema_groups[sig].append(f"{year}-{month}")

    print(f"Delimitadores detectados: {seps}")
    print(f"Variantes de esquema normalizado encontradas: {len(schema_groups)}")
    sigs = list(schema_groups.items())
    base_sig = set(sigs[0][0]) if sigs else set()
    for idx, (sig, months) in enumerate(sigs, 1):
        print(f"  Variante {idx}: {len(sig)} columnas | {len(months)} meses ({months[0]} .. {months[-1]})")
        if idx > 1:
            only_v = sorted(set(sig) - base_sig)
            missing_v = sorted(base_sig - set(sig))
            print(f"    + Solo en Variante {idx}: {only_v}")
            print(f"    - Faltan respecto a Variante 1: {missing_v}")

    # Verificar que las columnas criticas estan en TODAS las variantes
    criticas = {
        "codigoexterno", "estado", "nombreorganismo", "fechapublicacion",
        "codigoitem", "codigoproductoonu", "rubro1", "rubro2",
        "rutproveedor", "estado oferta", "moneda de la oferta",
        "montounitariooferta", "valor total ofertado", "oferta seleccionada",
        "cantidadadjudicada",
    }
    todas_ok = all(criticas.issubset(set(sig)) for sig, _ in sigs)
    print(f"Columnas criticas presentes en los {len(zip_files)} meses: {'SI' if todas_ok else 'NO (REVISAR)'}")

    descargar_indicadores()
    asegurar_clave_hmac()


if __name__ == "__main__":
    main()
