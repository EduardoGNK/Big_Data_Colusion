"""
Fase 0 - Paso 6: Seleccionar 10 items reales de medicamentos/insumos (5 de 2026-5 y
5 de 2012-1, incluyendo Cenabast) con su Link directo a Mercado Publico para
verificacion manual contra la ficha publica.

Uso:
    python src/fase0_paso6_muestra_manual.py
"""

import math
import unicodedata
import zipfile
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
TMP_PASO1 = BASE_DIR / "data" / "tmp" / "paso1"
OUT_TXT = BASE_DIR / "docs" / "tmp_paso6_muestra10.txt"


def norm_col(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.strip().lower().split())


def parse_monto(series: pd.Series) -> pd.Series:
    s = series.fillna("").astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def es_ganadora(val: str) -> bool:
    return str(val).strip().lower() == "seleccionada"


def es_perdedora(val: str) -> bool:
    return str(val).strip().lower() in {"no seleccionada", "perdedora"}


def seleccionar_muestra(df: pd.DataFrame, n_items: int, prefer_cenabast: bool = False):
    df = df.copy()
    df["onu2"] = df["codigoproductoonu"].fillna("").astype(str).str.strip().str[:2]
    df["monto_u"] = parse_monto(df["montounitariooferta"])
    df["monto_tot"] = parse_monto(df["valor total ofertado"])
    df = df[
        df["onu2"].isin({"51", "42"})
        & (df["estado"].fillna("").str.strip().str.lower() == "adjudicada")
        & (df["estado oferta"].fillna("").str.strip().str.lower() == "aceptada")
        & (df["monto_u"] > 0)
    ]

    elegibles = []
    for (cod_ext, cod_item), g in df.groupby(["codigoexterno", "codigoitem"]):
        n_of = g["rutproveedor"].nunique()
        n_sel = g["oferta seleccionada"].apply(es_ganadora).sum()
        n_per = g["oferta seleccionada"].apply(es_perdedora).sum()
        if n_of >= 3 and n_sel == 1 and n_per >= 2:
            org = str(g["nombreorganismo"].iloc[0]).upper()
            is_cena = ("CENABAST" in org) or ("CENTRAL DE ABASTECIMIENTO" in org)
            elegibles.append((is_cena, cod_ext, cod_item, n_of, g))

    if prefer_cenabast:
        elegibles.sort(key=lambda x: (not x[0], x[1], x[2]))
    else:
        # Mezclar ONU 51 y 42 de licitaciones distintas
        elegibles.sort(key=lambda x: (x[1], x[2]))

    selected = []
    seen_lics = set()
    for is_cena, cod_ext, cod_item, n_of, g in elegibles:
        if cod_ext in seen_lics and not prefer_cenabast:
            continue
        selected.append(g)
        seen_lics.add(cod_ext)
        if len(selected) >= n_items:
            break
    return selected


def formatear_item(idx: int, g: pd.DataFrame, origen: str) -> str:
    g = g.sort_values("monto_u")
    desc_col = "descripcion linea adquisicion"
    prod_col = "nombre producto generico" if "nombre producto generico" in g.columns else "nombre producto genrico"

    cod_ext = g["codigoexterno"].iloc[0]
    cod_item = g["codigoitem"].iloc[0]
    link = g["link"].iloc[0] if "link" in g.columns else f"http://www.mercadopublico.cl/Procurement/Modules/RFB/DetailsAcquisition.aspx?idlicitacion={cod_ext}"
    org = g["nombreorganismo"].iloc[0]
    onu = g["codigoproductoonu"].iloc[0]
    prod = g[prod_col].iloc[0] if prod_col in g.columns else ""
    desc = str(g[desc_col].iloc[0] if desc_col in g.columns else "")[:100]
    cant = g["cantidad"].iloc[0] if "cantidad" in g.columns else ""
    um = g["unidadmedida"].iloc[0] if "unidadmedida" in g.columns else ""
    mon = g["moneda de la oferta"].iloc[0] if "moneda de la oferta" in g.columns else ""

    # Calcular spread y CV preliminar (referencia)
    montos = sorted(g["monto_u"].dropna().tolist())
    spread = (montos[1] - montos[0]) / montos[0] if len(montos) >= 2 and montos[0] > 0 else float("nan")
    perdedoras = g[g["oferta seleccionada"].apply(es_perdedora)]["monto_u"].dropna()
    cv = (perdedoras.std(ddof=1) / perdedoras.mean()) if len(perdedoras) >= 2 and perdedoras.mean() > 0 else float("nan")

    lines = [
        f"--- ITEM {idx} ({origen}) ---",
        f"CodigoExterno : {cod_ext} | Codigoitem: {cod_item}",
        f"Link          : {link}",
        f"Organismo     : {org}",
        f"ONU / Producto: {onu} | {prod}",
        f"Descripcion   : {desc}",
        f"Cantidad / UM : {cant} {um} | Moneda: {mon}",
        f"Senales ref.  : spread={spread:.4f} | CV_perdedoras={cv:.4f}",
        "Ofertas (ordenadas por MontoUnitarioOferta):",
    ]
    for _, r in g.iterrows():
        lines.append(
            f"  - {str(r['nombreproveedor'])[:32]:<32} | "
            f"Unit={r['monto_u']:>12,.2f} | Total={r['monto_tot']:>14,.2f} | "
            f"Sel={str(r['oferta seleccionada']):<15} | CantAdj={r['cantidadadjudicada']}"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    # 1. 5 items de 2026-5
    df26 = pd.read_parquet(TMP_PASO1 / "lic_2026-5.parquet")
    df26.columns = [norm_col(c) for c in df26.columns]
    m26 = seleccionar_muestra(df26, n_items=5, prefer_cenabast=False)

    # 2. 5 items de 2012-1 (priorizando Cenabast)
    zp = RAW_DIR / "2012-1.zip"
    wanted = {
        "codigoexterno", "link", "estado", "nombreorganismo", "codigoitem",
        "codigoproductoonu", "nombre producto generico", "nombre producto genrico",
        "descripcion linea adquisicion", "unidadmedida", "cantidad",
        "rutproveedor", "nombreproveedor", "estado oferta", "moneda de la oferta",
        "montounitariooferta", "valor total ofertado", "oferta seleccionada",
        "cantidadadjudicada",
    }
    frames = []
    with zipfile.ZipFile(zp, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt"))][0]
        with zf.open(csv_name) as f:
            hdr = f.readline().decode("cp1252", errors="replace").strip()
            sep = max([";", ",", "\t"], key=lambda d: hdr.count(d))
            raw_cols = [c.strip().strip('"') for c in hdr.split(sep)]
        usecols = [c for c in raw_cols if norm_col(c) in wanted]
        with zf.open(csv_name) as f:
            for ch in pd.read_csv(f, sep=sep, encoding="cp1252", encoding_errors="replace",
                                  usecols=usecols, dtype=str, chunksize=100_000,
                                  low_memory=False, on_bad_lines="skip"):
                ch.columns = [norm_col(c) for c in ch.columns]
                onu2 = ch["codigoproductoonu"].fillna("").str.strip().str[:2]
                sub = ch[onu2.isin({"51", "42"})]
                if not sub.empty:
                    frames.append(sub)
    df12 = pd.concat(frames, ignore_index=True)
    m12 = seleccionar_muestra(df12, n_items=5, prefer_cenabast=True)

    blocks = []
    idx = 1
    for g in m26:
        blocks.append(formatear_item(idx, g, "2026-5"))
        idx += 1
    for g in m12:
        blocks.append(formatear_item(idx, g, "2012-1"))
        idx += 1

    output = "\n".join(blocks)
    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TXT.write_text(output, encoding="utf-8")
    print(output)
    print(f"[Guardado tambien en {OUT_TXT}]")


if __name__ == "__main__":
    main()
