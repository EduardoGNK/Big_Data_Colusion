"""
Fase 0 - Paso 4: Descargar los meses restantes de 2012 y buscar licitaciones de
CENABAST (suero fisiologico: Baxter/Sanderson; inyectables/ampollas: Fresenius Kabi/Sanderson),
contando sus ofertas validas por item para evaluar la Decision D2.

Uso:
    python src/fase0_paso4_buscar_cenabast.py
"""

import unicodedata
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
HEADERS = {"User-Agent": "Mozilla/5.0 (BigData-UDP-Fase0)"}


def norm_col(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.strip().lower().split())


def ensure_year_downloaded(year: int):
    paths = []
    for month in range(1, 13):
        dest = RAW_DIR / f"{year}-{month}.zip"
        if not dest.exists():
            url = f"https://transparenciachc.blob.core.windows.net/lic-da/{year}-{month}.zip"
            print(f"Descargando {dest.name} ...", flush=True)
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
                f.write(resp.read())
        paths.append(dest)
    return paths


def scan_cenabast_in_zip(zip_path: Path):
    hits = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt"))]
        if not csv_names:
            return pd.DataFrame()
        with zf.open(csv_names[0]) as f:
            header_raw = f.readline().decode("cp1252", errors="replace").strip()
            sep = max([";", ",", "\t"], key=lambda d: header_raw.count(d))
            raw_cols = [c.strip().strip('"') for c in header_raw.split(sep)]

        norm_map = {c: norm_col(c) for c in raw_cols}
        wanted_norm = {
            "codigoexterno", "nombre", "estado", "nombreorganismo",
            "fechapublicacion", "fechaadjudicacion", "codigoitem",
            "codigoproductoonu", "nombre producto generico", "nombre producto genrico",
            "descripcion linea adquisicion", "unidadmedida", "cantidad",
            "rutproveedor", "nombreproveedor", "razonsocialproveedor",
            "estado oferta", "moneda de la oferta", "montounitariooferta",
            "valor total ofertado", "oferta seleccionada", "cantidadadjudicada",
            "link",
        }
        usecols = [c for c, nc in norm_map.items() if nc in wanted_norm]

        with zf.open(csv_names[0]) as f:
            reader = pd.read_csv(
                f,
                sep=sep,
                encoding="cp1252",
                encoding_errors="replace",
                usecols=usecols,
                dtype=str,
                chunksize=100_000,
                low_memory=False,
                on_bad_lines="skip",
            )
            for chunk in reader:
                chunk.columns = [norm_col(c) for c in chunk.columns]
                org = chunk.get("nombreorganismo", pd.Series("", index=chunk.index)).fillna("").str.upper()
                mask = org.str.contains("CENABAST|CENTRAL DE ABASTECIMIENTO", regex=True)
                if mask.any():
                    sub = chunk.loc[mask].copy()
                    sub["archivo_mes"] = zip_path.name
                    hits.append(sub)

    return pd.concat(hits, ignore_index=True) if hits else pd.DataFrame()


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("=== 1. DESCARGA / VERIFICACION DE LOS 12 MESES DE 2012 ===")
    zips_2012 = ensure_year_downloaded(2012)
    print(f"Listos {len(zips_2012)} archivos de 2012 en data/raw/.\n")

    print("=== 2. ESCANEO DE LICITACIONES DE CENABAST EN 2012 ===")
    frames = []
    for zp in zips_2012:
        df_m = scan_cenabast_in_zip(zp)
        print(f"  {zp.name:<12}: {len(df_m):>6,} filas de Cenabast")
        if not df_m.empty:
            frames.append(df_m)

    if not frames:
        print("\n[!] NO se encontraron filas de CENABAST en todo 2012.")
        return

    df = pd.concat(frames, ignore_index=True)
    print(f"\nTOTAL CENABAST 2012: {len(df):,} filas | "
          f"Licitaciones unicas: {df['codigoexterno'].nunique():,} | "
          f"Items unicos: {df['codigoitem'].nunique():,}")

    # Identificar proveedores clave
    prov_txt = (
        df.get("nombreproveedor", pd.Series("", index=df.index)).fillna("") + " " +
        df.get("razonsocialproveedor", pd.Series("", index=df.index)).fillna("")
    ).str.upper()

    for kw in ("SANDERSON", "BAXTER", "FRESENIUS"):
        m = prov_txt.str.contains(kw, regex=False)
        print(f"  Menciones '{kw}': {m.sum():,} filas | "
              f"{df.loc[m, 'codigoexterno'].nunique():,} licitaciones | "
              f"{df.loc[m, 'codigoitem'].nunique():,} items")

    # Filtrar items donde participen (BAXTER y SANDERSON) o (FRESENIUS y SANDERSON)
    # o cuya descripcion mencione suero/cloruro de sodio/ampolla/inyectable con alguno de ellos
    desc_col = "descripcion linea adquisicion"
    prod_col = "nombre producto generico" if "nombre producto generico" in df.columns else "nombre producto genrico"
    texto_item = (
        df.get("nombre", pd.Series("", index=df.index)).fillna("") + " " +
        df.get(prod_col, pd.Series("", index=df.index)).fillna("") + " " +
        df.get(desc_col, pd.Series("", index=df.index)).fillna("")
    ).str.upper()

    df["_prov"] = prov_txt
    df["_has_sanderson"] = prov_txt.str.contains("SANDERSON", regex=False)
    df["_has_baxter"] = prov_txt.str.contains("BAXTER", regex=False)
    df["_has_fresenius"] = prov_txt.str.contains("FRESENIUS", regex=False)
    df["_es_suero"] = texto_item.str.contains("SUERO|CLORURO DE SODIO|FISIOLOG", regex=True)
    df["_es_ampolla"] = texto_item.str.contains("AMPOLLA|INYECTABLE", regex=True)

    grp = df.groupby(["codigoexterno", "codigoitem"], dropna=False)

    def summarize_items(item_keys, titulo, max_rows=20):
        print(f"\n=== {titulo} (total items={len(item_keys)}) ===")
        if not item_keys:
            print("  (ninguno encontrado)")
            return
        rows_out = []
        for k in item_keys:
            sub = grp.get_group(k)
            valid = sub[sub["estado oferta"].fillna("").str.strip().str.lower() == "aceptada"]
            n_tot = len(sub)
            n_val_rut = valid["rutproveedor"].nunique()
            n_sel = (valid["oferta seleccionada"].fillna("").str.strip().str.lower() == "seleccionada").sum()
            n_nosel = (valid["oferta seleccionada"].fillna("").str.strip().str.lower() == "no seleccionada").sum()
            provs = ", ".join(sorted(set(sub["nombreproveedor"].fillna("").str.strip().str[:22])))
            desc = str(sub[desc_col].iloc[0] if desc_col in sub.columns else "")[:55]
            rows_out.append({
                "mes": sub["archivo_mes"].iloc[0],
                "codigoexterno": k[0],
                "codigoitem": k[1],
                "estado": sub["estado"].iloc[0],
                "ofertas_tot": n_tot,
                "oferentes_val": n_val_rut,
                "sel": n_sel,
                "nosel": n_nosel,
                "desc": desc,
                "provs": provs[:75],
            })
        res = pd.DataFrame(rows_out)
        print("Distribucion de oferentes validos distintos por item:")
        print(res["oferentes_val"].value_counts().sort_index().to_string())
        print(f"\nPrimeros {min(max_rows, len(res))} items:")
        print(res.head(max_rows).to_string(index=False))

    # 1) Items con BAXTER y SANDERSON juntos
    keys_bs = [
        k for k, g in grp
        if g["_has_baxter"].any() and g["_has_sanderson"].any()
    ]
    summarize_items(keys_bs, "A) ITEMS CENABAST 2012 CON BAXTER + SANDERSON")

    # 2) Items de SUERO FISIOLOGICO / CLORURO DE SODIO con BAXTER o SANDERSON
    keys_suero = [
        k for k, g in grp
        if g["_es_suero"].any() and (g["_has_baxter"].any() or g["_has_sanderson"].any())
    ]
    summarize_items(keys_suero, "B) ITEMS CENABAST 2012 DE SUERO/CLORURO DE SODIO (BAXTER O SANDERSON)")

    # 3) Items con FRESENIUS y SANDERSON juntos
    keys_fs = [
        k for k, g in grp
        if g["_has_fresenius"].any() and g["_has_sanderson"].any()
    ]
    summarize_items(keys_fs, "C) ITEMS CENABAST 2012 CON FRESENIUS + SANDERSON")


if __name__ == "__main__":
    main()
