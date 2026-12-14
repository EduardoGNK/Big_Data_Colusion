r"""
Auditoria forense en datos BRUTOS (antes de cualquier filtro) de los dos procesos
sancionados en Sentencia TDLC N° 172/2020 (Baxter y Sanderson, suero fisiologico 2012):
  1) 4309-190-LP12 (Hospital Guillermo Grant Benavente de Concepcion, julio 2012)
  2) Licitaciones Cenabast agosto 2012 de Sodio Cloruro 0.9% 100 ml (ej. 621-163-LP12)

Ademas mide la ausencia relacional (bid suppression) de Baxter vs Sanderson y B.Braun
en el mercado ONU 51191602 (cloruro de sodio / suero fisiologico) en 2011-2015.

Uso:
    .\.venv\Scripts\python.exe src/validation/auditoria_caso_suero_raw_y_ausencia.py
"""

import unicodedata
import zipfile
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean" / "med_ofertas"
PRIV_MAP = BASE_DIR / "data" / "private_keys" / "proveedores_map.parquet"
SCORES_PATH = BASE_DIR / "results" / "models" / "scores_universo.parquet"


def norm_col(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.strip().lower().split())


def buscar_en_raw_2012():
    print("=== 1. BUSQUEDA EN DATOS BRUTOS (data/raw/2012-*.zip, SIN FILTROS) ===")
    wanted = {
        "codigoexterno", "nombre", "estado", "nombreorganismo", "fechapublicacion",
        "codigoitem", "codigoproductoonu", "descripcion linea adquisicion",
        "rutproveedor", "nombreproveedor", "estado oferta", "moneda de la oferta",
        "montounitariooferta", "valor total ofertado", "oferta seleccionada",
        "cantidadadjudicada",
    }
    hits_conc = []
    hits_cena_ago = []

    for m in range(1, 13):
        zp = RAW_DIR / f"2012-{m}.zip"
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            cn = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt"))][0]
            with zf.open(cn) as f:
                hdr = f.readline().decode("cp1252", errors="replace").strip()
                raw_cols = [c.strip().strip('"') for c in hdr.split(";")]
            usecols = [c for c in raw_cols if norm_col(c) in wanted]
            with zf.open(cn) as f:
                for ch in pd.read_csv(f, sep=";", encoding="cp1252", encoding_errors="replace",
                                      usecols=usecols, dtype=str, chunksize=100_000,
                                      low_memory=False, on_bad_lines="skip"):
                    ch.columns = [norm_col(c) for c in ch.columns]
                    ce = ch["codigoexterno"].fillna("").str.strip().str.upper()

                    # 1) ID exacto Hospital Concepcion: 4309-190-LP12
                    m1 = ce == "4309-190-LP12"
                    if m1.any():
                        sub = ch.loc[m1].copy()
                        sub["archivo"] = zp.name
                        hits_conc.append(sub)

                    # 2) IDs Cenabast agosto 2012 suero 100ml (621-163-LP12 y similares)
                    m2 = ce.isin(["621-163-LP12", "621-160-LP12", "621-161-LP12", "621-164-LP12", "621-168-LP12"])
                    if m2.any():
                        sub = ch.loc[m2].copy()
                        sub["archivo"] = zp.name
                        hits_cena_ago.append(sub)

    cols_show = [
        "archivo", "codigoexterno", "codigoitem", "codigoproductoonu", "estado",
        "nombreproveedor", "estado oferta", "moneda de la oferta",
        "montounitariooferta", "oferta seleccionada", "cantidadadjudicada",
    ]

    print("\n--- A) Hospital Guillermo Grant Benavente de Concepcion: 4309-190-LP12 ---")
    if hits_conc:
        dfc = pd.concat(hits_conc, ignore_index=True)
        print(f"Total filas brutas encontradas: {len(dfc)} | Items unicos: {dfc['codigoitem'].nunique()}")
        # Filtrar filas relacionadas con suero / cloruro / 100 ml o mostrar resumen
        desc = dfc["descripcion linea adquisicion"].fillna("").str.upper()
        suero = dfc[desc.str.contains("CLORURO|SUERO|FISIOL", regex=True)]
        print(f"Filas de suero/cloruro de sodio en 4309-190-LP12: {len(suero)}")
        show_df = suero if not suero.empty else dfc.head(20)
        for cod_it, g in show_df.groupby("codigoitem"):
            print(f"\n  Item {cod_it} | Desc: {str(g['descripcion linea adquisicion'].iloc[0])[:85]}")
            print(g[cols_show].to_string(index=False))
    else:
        print("  [!] 4309-190-LP12 NO encontrada en data/raw/2012-*.zip")

    print("\n--- B) Cenabast agosto 2012: 621-163-LP12 (Sodio Cloruro 0.9% 100 ml) ---")
    if hits_cena_ago:
        dfa = pd.concat(hits_cena_ago, ignore_index=True)
        sub163 = dfa[dfa["codigoexterno"].str.upper() == "621-163-LP12"]
        print(f"Total filas brutas en 621-163-LP12: {len(sub163)}")
        if not sub163.empty:
            print(f"  Desc: {str(sub163['descripcion linea adquisicion'].iloc[0])[:90]}")
            print(sub163[cols_show].to_string(index=False))
    else:
        print("  [!] 621-163-LP12 NO encontrada en data/raw/2012-*.zip")

    # Verificar si alguno de esos dos IDs llego a scores_universo.parquet
    sc = pd.read_parquet(SCORES_PATH, columns=[
        "codigo_externo", "codigo_item", "n_ofertas", "spread", "cv_perdedoras",
        "pct_if", "pct_ocsvm", "alerta_if_2pct", "alerta_ocsvm_2pct",
    ])
    chk = sc[sc["codigo_externo"].isin(["4309-190-LP12", "621-163-LP12"])]
    print(f"\n--- C) Presencia en scores_universo.parquet (universo limpio final): {len(chk)} items ---")
    if not chk.empty:
        print(chk.to_string(index=False))


def medir_ausencia_relacional():
    print("\n=== 2. MEDICION RELACIONAL DE AUSENCIA (BID SUPPRESSION) EN ONU 51191602 (2011-2015) ===")
    pmap = pd.read_parquet(PRIV_MAP)
    pmap["nom_up"] = pmap["nombre_proveedor_raw"].fillna("").str.upper()

    labs = {}
    for lab in ("BAXTER", "SANDERSON", "BRAUN", "FRESENIUS", "BIOSANO"):
        labs[lab] = set(pmap.loc[pmap["nom_up"].str.contains(lab, regex=False), "prov_hmac"])

    df = pd.read_parquet(
        CLEAN_DIR,
        columns=["year", "codigo_externo", "codigo_item", "codigo_onu", "nombre_organismo",
                 "es_cenabast", "prov_hmac", "es_ganadora"],
        filters=[("codigo_onu", "==", "51191602")],
    ).drop_duplicates(["codigo_externo", "codigo_item", "prov_hmac"])

    df["item_uid"] = df["codigo_externo"].astype(str) + "|" + df["codigo_item"].astype(str)
    df["es_conc"] = df["nombre_organismo"].fillna("").str.upper().str.contains("CONCEP|GRANT|BENAVENTE", regex=True)

    for ambito, sub in [
        ("CENABAST (ONU 51191602 - Cloruro de Sodio)", df[df["es_cenabast"] == True]),
        ("HOSPITAL CONCEPCION (ONU 51191602)", df[df["es_conc"] == True]),
        ("TODO CHILECOMPRA SALUD (ONU 51191602)", df),
    ]:
        print(f"\n[{ambito}]")
        rows = []
        for yr in [2011, 2012, 2013, 2014, 2015]:
            sy = sub[sub["year"] == yr]
            tot_items = sy["item_uid"].nunique()
            row = {"year": yr, "items_tot": tot_items}
            for lab, hmacs in labs.items():
                n_part = sy.loc[sy["prov_hmac"].isin(hmacs), "item_uid"].nunique()
                n_win = sy.loc[sy["prov_hmac"].isin(hmacs) & sy["es_ganadora"], "item_uid"].nunique()
                row[f"{lab}_of"] = n_part
                row[f"{lab}_pct"] = round(n_part / tot_items * 100, 1) if tot_items else 0.0
                row[f"{lab}_win"] = n_win
            rows.append(row)
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    buscar_en_raw_2012()
    medir_ausencia_relacional()
