"""
Fase 0 - Paso 3: Verificar cobertura historica en lic-da y OCDS, bajar meses de los
anos de los casos sancionados (o el primer ano disponible para comparar esquema),
y verificar fuente descargable de UF/IPC.

Uso:
    python src/fase0_paso3_cobertura_historica.py
"""

import json
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
TMP_DIR = BASE_DIR / "data" / "tmp" / "paso3"
HEADERS = {"User-Agent": "Mozilla/5.0 (BigData-UDP-Fase0)"}


def head_status(url: str, timeout: int = 10):
    req = urllib.request.Request(url, method="HEAD", headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            size = resp.headers.get("Content-Length")
            return resp.status, (int(size) / (1024 * 1024) if size else None)
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception as e:
        return f"ERR:{type(e).__name__}", None


def download_file(url: str, dest: Path, timeout: int = 60):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as f:
        f.write(resp.read())
    return dest.stat().st_size / (1024 * 1024)


def inspect_zip_header(zip_path: Path):
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt"))]
        if not names:
            return None, []
        with zf.open(names[0]) as f:
            raw_line = f.readline()
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                line = raw_line.decode(enc).strip()
                break
            except UnicodeDecodeError:
                continue
        delim = max([";", ",", "\t"], key=lambda d: line.count(d))
        cols = [c.strip().strip('"') for c in line.split(delim)]
        return names[0], cols


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. COBERTURA HISTORICA EN lic-da (HEAD 2007-2016) ===")
    available = []
    for year in range(2007, 2017):
        row = []
        for month in (1, 7):
            url = f"https://transparenciachc.blob.core.windows.net/lic-da/{year}-{month}.zip"
            st, mb = head_status(url)
            if st == 200:
                available.append((year, month, url, mb))
                row.append(f"m{month}=OK({mb:.1f}MB)" if mb else f"m{month}=OK")
            else:
                row.append(f"m{month}={st}")
        print(f"  {year}: " + " | ".join(row))

    print("\n=== 2. COBERTURA DETALLADA 2012 (CASO BAXTER/SANDERSON) ===")
    avail_2012 = []
    for month in range(1, 13):
        url = f"https://transparenciachc.blob.core.windows.net/lic-da/2012-{month}.zip"
        st, mb = head_status(url)
        if st == 200:
            avail_2012.append((month, url, mb))
            print(f"  2012-{month}: OK ({mb:.1f} MB)" if mb else f"  2012-{month}: OK")
        else:
            print(f"  2012-{month}: {st}")

    print("\n=== 3. PRUEBA RAPIDA API OCDS PARA 2012 (5 registros) ===")
    ocds_url = "https://api.mercadopublico.cl/APISOCDS/OCDS/listaOCDSAgnoMes/2012/6/0/5"
    try:
        req = urllib.request.Request(ocds_url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(data, dict):
            print("  OCDS 2012-06: OK | Claves:", list(data.keys())[:10])
            for k in ("data", "Data", "releases", "Cantidad"):
                if k in data:
                    val = data[k]
                    print(f"    {k}: tipo={type(val).__name__}, len/val={len(val) if isinstance(val, list) else val}")
        else:
            print(f"  OCDS 2012-06: OK | tipo={type(data).__name__}, len={len(data)}")
    except Exception as e:
        print(f"  OCDS 2012-06: ERROR ({type(e).__name__}: {e})")

    print("\n=== 4. DESCARGA DE MUESTRA HISTORICA Y COMPARACION DE ESQUEMA ===")
    targets = []
    if avail_2012:
        # Bajar 2 meses de 2012
        for m, url, _ in avail_2012[:2]:
            targets.append((f"2012-{m}.zip", url))
    elif available:
        # Si 2012 no esta en lic-da, bajar el primer mes disponible (ej. 2015)
        y, m, url, _ = available[0]
        targets.append((f"{y}-{m}.zip", url))

    # Leer columnas de referencia de 2026-5
    ref_zip = RAW_DIR / "2026-5.zip"
    ref_cols = []
    if ref_zip.exists():
        _, ref_cols = inspect_zip_header(ref_zip)

    for fname, url in targets:
        dest = RAW_DIR / fname
        if not dest.exists():
            print(f"  Descargando {fname} ...")
            sz = download_file(url, dest)
            print(f"    Guardado en data/raw/{fname} ({sz:.2f} MB)")
        else:
            print(f"  Ya existe data/raw/{fname}")
        inner, cols = inspect_zip_header(dest)
        print(f"    Archivo interno: {inner} | Columnas: {len(cols)}")
        if ref_cols and cols:
            only_old = [c for c in cols if c not in ref_cols]
            only_new = [c for c in ref_cols if c not in cols]
            print(f"    Coinciden con 2026-5: {len(set(cols) & set(ref_cols))}")
            print(f"    Solo en {fname} ({len(only_old)}): {only_old[:15]}")
            print(f"    Solo en 2026-5 ({len(only_new)}): {only_new[:15]}")

    print("\n=== 5. VERIFICACION FUENTE SERIE UF/IPC (mindicador.cl) ===")
    for ind in ("uf", "ipc"):
        u = f"https://mindicador.cl/api/{ind}/2024"
        try:
            req = urllib.request.Request(u, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=15) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            serie = d.get("serie", [])
            print(f"  mindicador.cl/{ind}/2024: OK | registros={len(serie)} | ejemplo={serie[0] if serie else None}")
        except Exception as e:
            print(f"  mindicador.cl/{ind}/2024: ERROR ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
