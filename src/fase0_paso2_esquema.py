"""
Fase 0 - Paso 2: Listar todas las columnas del archivo mensual reciente y verificar:
  - Identificadores de licitacion, item/lote, producto/ONU, organismo y oferente
  - Columna de monto ofertado por oferente (y cantidad/unidad/moneda)
  - Estado de oferta y adjudicatario / oferta seleccionada
  - Granularidad real de las filas (1 fila = 1 oferta por item?)
Uso:
    python src/fase0_paso2_esquema.py
"""

from pathlib import Path
import sys
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
TMP_DIR = BASE_DIR / "data" / "tmp" / "paso1"


def main():
    parquets = sorted(TMP_DIR.glob("*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not parquets:
        print(f"[!] No se encontro ningun .parquet en {TMP_DIR}. Ejecuta primero el Paso 1.")
        sys.exit(1)

    pq_path = parquets[0]
    df = pd.read_parquet(pq_path)
    n = len(df)
    print(f"=== ARCHIVO: {pq_path.name} | Filas: {n:,} | Columnas: {len(df.columns)} ===\n")

    print("=== 1. LISTADO COMPLETO DE COLUMNAS ===")
    print(f"{'#':>3} | {'Columna':<42} | {'%NoNulo':>7} | {'Unicos':>8} | Ejemplos")
    print("-" * 115)
    for i, col in enumerate(df.columns, 1):
        s = df[col]
        non_null = s.dropna()
        non_null = non_null[non_null.astype(str).str.strip() != ""]
        pct = (len(non_null) / n * 100) if n else 0.0
        uniq = non_null.nunique()
        ejemplos = [str(v).replace("\n", " ").strip()[:35] for v in non_null.drop_duplicates().head(2).tolist()]
        ej_str = " | ".join(ejemplos)
        print(f"{i:>3} | {col:<42} | {pct:>6.1f}% | {uniq:>8,} | {ej_str}")

    print("\n=== 2. DISTRIBUCION DE COLUMNAS CLAVE (ESTADO / OFERTA / ADJUDICACION / MONEDA) ===")
    keywords_cat = ("estado", "seleccion", "adjudic", "moneda", "tipo")
    for col in df.columns:
        low = col.lower()
        if any(k in low for k in keywords_cat):
            s = df[col].fillna("<NULO>").astype(str).str.strip()
            vc = s.value_counts().head(8)
            if len(vc) <= 25:
                print(f"\n[{col}] (unicos={s.nunique()}):")
                for val, cnt in vc.items():
                    print(f"  {val[:50]:<50} : {cnt:>8,} ({cnt/n*100:5.1f}%)")

    print("\n=== 3. VERIFICACION RAPIDA DE GRANULARIDAD ===")
    # Buscar posibles columnas de ID de licitacion y de proveedor/oferente sin asumir nombres exactos
    id_cands = [c for c in df.columns if "externo" in c.lower() or c.lower() in {"codigo", "idlicitacion"}]
    prov_cands = [c for c in df.columns if "rut" in c.lower() and ("prov" in c.lower() or "ofert" in c.lower())]
    print("Candidatas ID licitacion:", id_cands)
    print("Candidatas RUT oferente :", prov_cands)

    if id_cands:
        id_col = id_cands[0]
        rows_per_lic = df.groupby(id_col, dropna=True).size()
        print(f"Licitaciones unicas ({id_col}): {len(rows_per_lic):,}")
        print(f"Filas por licitacion -> mediana: {rows_per_lic.median():.1f}, p90: {rows_per_lic.quantile(0.9):.1f}, max: {rows_per_lic.max():,}")


if __name__ == "__main__":
    main()
