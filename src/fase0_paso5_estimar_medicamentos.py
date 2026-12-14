"""
Fase 0 - Paso 5:
  1) Confirmar codigos ONU (prefijos) y Rubro1/Rubro2 reales de medicamentos e insumos medicos.
  2) Estimar cuantos items de medicamentos/insumos pasan el filtro >= 3 ofertas validas
     de oferentes distintos (y >= 2 perdedoras reales) en 2026-5 y en todo 2012.
  3) Diagnosticar por que algunos items de 621-17-LP12 en 2012-1 tuvieron sel=0, nosel=0.

Uso:
    python src/fase0_paso5_estimar_medicamentos.py
"""

import unicodedata
import zipfile
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
TMP_PASO1 = BASE_DIR / "data" / "tmp" / "paso1"


def norm_col(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.strip().lower().split())


def parse_monto(series: pd.Series) -> pd.Series:
    # Normalizar coma decimal (incluyendo notacion cientifica tipo '1,5e+08')
    s = series.fillna("").astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def evaluar_embudo(df: pd.DataFrame, etiqueta: str):
    df = df.copy()
    df["onu2"] = df["codigoproductoonu"].fillna("").astype(str).str.strip().str[:2]
    df["monto_num"] = parse_monto(df["montounitariooferta"])
    df["est_lic"] = df["estado"].fillna("").astype(str).str.strip().str.lower()
    df["est_of"] = df["estado oferta"].fillna("").astype(str).str.strip().str.lower()
    df["of_sel"] = df["oferta seleccionada"].fillna("").astype(str).str.strip().str.lower()

    print(f"\n=== EMBUDO MEDICAMENTOS E INSUMOS ({etiqueta}) ===")
    for nombre_grupo, prefijos in [
        ("Solo ONU 51 (Medicamentos/Farmaceuticos)", {"51"}),
        ("Solo ONU 42 (Equipos/Insumos Medicos)", {"42"}),
        ("Combinado ONU 51 + 42", {"51", "42"}),
    ]:
        sub = df[df["onu2"].isin(prefijos)]
        n_filas = len(sub)
        n_items = sub["codigoitem"].nunique()

        adj = sub[sub["est_lic"] == "adjudicada"]
        n_items_adj = adj["codigoitem"].nunique()

        val = adj[(adj["est_of"] == "aceptada") & (adj["monto_num"] > 0)]
        # Contar por item: oferentes distintos validos, seleccionadas, no seleccionadas
        g = val.groupby("codigoitem").agg(
            n_oferentes=("rutproveedor", "nunique"),
            n_sel=("of_sel", lambda s: (s == "seleccionada").sum()),
            n_nosel=("of_sel", lambda s: (s == "no seleccionada").sum()),
        )
        ge3 = g[g["n_oferentes"] >= 3]
        ge3_1gan = ge3[(ge3["n_sel"] == 1) & (ge3["n_nosel"] >= 2)]
        ge3_multi = ge3[(ge3["n_sel"] > 1) & (ge3["n_nosel"] >= 2)]
        ge3_sin_sel = ge3[ge3["n_sel"] == 0]

        print(f"  [{nombre_grupo}]")
        print(f"    Filas totales: {n_filas:,} | Items unicos: {n_items:,} | Items Adjudicada: {n_items_adj:,}")
        print(f"    Items con >=3 oferentes validos y monto>0 : {len(ge3):,}")
        print(f"      - Con 1 ganadora y >=2 perdedoras (ideal): {len(ge3_1gan):,}")
        print(f"      - Con >1 ganadoras y >=2 perdedoras      : {len(ge3_multi):,}")
        print(f"      - Con 0 marcadas 'Seleccionada'          : {len(ge3_sin_sel):,}")


def main():
    # 1. Revisar Rubro1 y prefijos ONU reales en 2026-5.parquet
    pq_2026 = TMP_PASO1 / "lic_2026-5.parquet"
    df26 = pd.read_parquet(pq_2026)
    df26.columns = [norm_col(c) for c in df26.columns]
    df26["onu2"] = df26["codigoproductoonu"].fillna("").astype(str).str.strip().str[:2]

    print("=== 1. VERIFICACION DE PREFIJOS ONU Y RUBRO1 EN 2026-5 ===")
    rubros = (
        df26.groupby(["onu2", "rubro1"], dropna=False)
        .size()
        .reset_index(name="filas")
        .sort_values("filas", ascending=False)
    )
    salud = rubros[
        rubros["onu2"].isin({"51", "42", "41"}) |
        rubros["rubro1"].fillna("").str.upper().str.contains("MEDIC|SALUD|FARMAC|LABORA|CLINIC", regex=True)
    ]
    print(salud.to_string(index=False))

    print("\nTop Rubro2 dentro de ONU 51 y 42 (2026-5):")
    r2 = (
        df26[df26["onu2"].isin({"51", "42"})]
        .groupby(["onu2", "rubro2"])
        .size()
        .reset_index(name="filas")
        .sort_values(["onu2", "filas"], ascending=[True, False])
    )
    print(r2.groupby("onu2").head(6).to_string(index=False))

    # Embudo en 2026-5
    evaluar_embudo(df26, "2026-5 (1 mes reciente)")

    # 2. Diagnostico de 621-17-LP12 en 2012-1.zip + embudo completo 2012 (solo ONU 51 y 42)
    print("\n=== 2. DIAGNOSTICO 621-17-LP12 (2012-1.zip) ===")
    zips_2012 = [RAW_DIR / f"2012-{m}.zip" for m in range(1, 13) if (RAW_DIR / f"2012-{m}.zip").exists()]
    wanted_norm = {
        "codigoexterno", "estado", "codigoitem", "codigoproductoonu", "rubro1",
        "rutproveedor", "nombreproveedor", "estado oferta", "estado final oferta",
        "montounitariooferta", "oferta seleccionada", "cantidadadjudicada",
    }

    frames_2012_salud = []
    for zp in zips_2012:
        with zipfile.ZipFile(zp, "r") as zf:
            csv_name = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt"))][0]
            with zf.open(csv_name) as f:
                header_raw = f.readline().decode("cp1252", errors="replace").strip()
                sep = max([";", ",", "\t"], key=lambda d: header_raw.count(d))
                raw_cols = [c.strip().strip('"') for c in header_raw.split(sep)]
            usecols = [c for c in raw_cols if norm_col(c) in wanted_norm]

            with zf.open(csv_name) as f:
                reader = pd.read_csv(
                    f, sep=sep, encoding="cp1252", encoding_errors="replace",
                    usecols=usecols, dtype=str, chunksize=100_000,
                    low_memory=False, on_bad_lines="skip",
                )
                for chunk in reader:
                    chunk.columns = [norm_col(c) for c in chunk.columns]
                    if zp.name == "2012-1.zip":
                        diag = chunk[chunk["codigoitem"] == "27001187"]
                        if not diag.empty:
                            cols_show = [c for c in [
                                "codigoexterno", "codigoitem", "nombreproveedor",
                                "estado oferta", "estado final oferta",
                                "oferta seleccionada", "cantidadadjudicada", "montounitariooferta"
                            ] if c in diag.columns]
                            print(diag[cols_show].to_string(index=False))

                    onu2 = chunk["codigoproductoonu"].fillna("").astype(str).str.strip().str[:2]
                    m = onu2.isin({"51", "42"})
                    if m.any():
                        frames_2012_salud.append(chunk.loc[m].copy())

    if frames_2012_salud:
        df12 = pd.concat(frames_2012_salud, ignore_index=True)
        evaluar_embudo(df12, f"2012 completo ({len(zips_2012)} meses)")


if __name__ == "__main__":
    main()
