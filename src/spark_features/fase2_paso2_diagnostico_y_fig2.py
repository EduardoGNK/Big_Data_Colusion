r"""
Fase 2 - Paso 2 (cierre de Fase 2):
  1) Diagnosticar la cola extrema de spread (posibles errores de unidad / ofertas $1)
     y agregar columnas limpias para modelamiento (log1p + clipping robusto) y bandera
     flag_posible_error_unidad en data/features/med_signals_model.parquet.
  2) Verificar cobertura de los casos historicos de Cenabast (2011-2015) en la tabla
     de senales usando solo localmente data/private_keys/proveedores_map.parquet
     (sin exponer nombres de otros proveedores).
  3) Generar Fig. 2 del paper: results/figures/fig2_distribucion_senales.png
     (spread y CV crudos vs estandarizados por estrato de n_ofertas).

Uso:
    .\.venv\Scripts\python.exe src/spark_features/fase2_paso2_diagnostico_y_fig2.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent.parent
FEATURES_IN = BASE_DIR / "data" / "features" / "med_signals.parquet"
FEATURES_OUT = BASE_DIR / "data" / "features" / "med_signals_model.parquet"
PRIV_MAP = BASE_DIR / "data" / "private_keys" / "proveedores_map.parquet"
FIG_DIR = BASE_DIR / "results" / "figures"
TAB_DIR = BASE_DIR / "results" / "tables"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(FEATURES_IN)
    n = len(df)
    print(f"=== 1. DIAGNOSTICO DE EXTREMOS EN med_signals.parquet (n={n:,}) ===")

    # Heuristica de trabajo para detectar posibles errores de unidad / oferta simbolica ($1)
    flag_b1_bajo = df["b1"] <= 10.0
    flag_spread_ext = df["spread"] > 10.0  # b(2) > 11x b(1)
    df["flag_posible_error_unidad"] = (flag_b1_bajo | flag_spread_ext).astype("int8")

    print(f"  Items con b(1) <= 10 CLP (oferta simbolica/error) : {flag_b1_bajo.sum():,} ({flag_b1_bajo.mean()*100:.2f}%)")
    print(f"  Items con spread > 10.0 (b2 > 11*b1)              : {flag_spread_ext.sum():,} ({flag_spread_ext.mean()*100:.2f}%)")
    print(f"  Total con flag_posible_error_unidad               : {df['flag_posible_error_unidad'].sum():,} ({df['flag_posible_error_unidad'].mean()*100:.2f}%)")

    # Transformacion estable para modelos de kernel (One-Class SVM) e Isolation Forest:
    # 1) log1p(spread) y cv_perdedoras, estandarizados robustamente con clip en [-5, 10] (heuristica de trabajo)
    df["log_spread"] = np.log1p(df["spread"].clip(lower=0.0))
    df["log_n_ofertas"] = np.log(df["n_ofertas"].clip(lower=1))

    # Estandarizacion robusta de log_spread dentro de mercado_final (evita dominancia de outliers en SVM)
    grp_med = df.groupby("mercado_final")["log_spread"].transform("median")
    grp_q75 = df.groupby("mercado_final")["log_spread"].transform(lambda s: s.quantile(0.75))
    grp_q25 = df.groupby("mercado_final")["log_spread"].transform(lambda s: s.quantile(0.25))
    grp_std = df.groupby("mercado_final")["log_spread"].transform("std").fillna(0.0)
    iqr = (grp_q75 - grp_q25) / 1.3489795
    scale = np.where(iqr > 1e-9, iqr, np.where(grp_std > 1e-9, grp_std, 1.0))
    df["log_spread_rob_mfinal"] = ((df["log_spread"] - grp_med) / scale).clip(-5.0, 10.0)

    # Clipping robusto en [-5, 10] para spread_rob_mfinal y cv_rob_mfinal (heuristica de trabajo)
    df["spread_rob_mfinal_clip"] = df["spread_rob_mfinal"].clip(-5.0, 10.0)
    df["cv_rob_mfinal_clip"] = df["cv_rob_mfinal"].clip(-5.0, 10.0)
    df["spread_rob_n2_clip"] = df["spread_rob_n2"].clip(-5.0, 10.0)
    df["cv_rob_n2_clip"] = df["cv_rob_n2"].clip(-5.0, 10.0)

    # Guardar tabla final de features para Fase 3 (sin PII)
    df.to_parquet(FEATURES_OUT, index=False, compression="snappy")
    mb_out = FEATURES_OUT.stat().st_size / (1024**2)
    print(f"\nTabla lista para Fase 3 guardada en: {FEATURES_OUT.relative_to(BASE_DIR)} ({mb_out:.2f} MB)")

    # 2. Verificacion de casos historicos de Cenabast (2011-2015) usando mapeo local
    print("\n=== 2. COBERTURA DE CENABAST (2011-2015) EN med_signals_model.parquet ===")
    cena = df[df["es_cenabast"] == 1].copy()
    print(f"  Total items elegibles de Cenabast (2011-2015): {len(cena):,}")
    print("  Desglose por ano (Cenabast):")
    print(cena.groupby("year").agg(
        items=("codigo_item", "count"),
        onu51=("onu2", lambda s: (s == "51").sum()),
        spread_med=("spread", "median"),
        cv_med=("cv_perdedoras", "median"),
    ).to_string())

    if PRIV_MAP.exists():
        pmap = pd.read_parquet(PRIV_MAP)
        pmap["nom_up"] = pmap["nombre_proveedor_raw"].fillna("").str.upper()
        for lab in ("SANDERSON", "FRESENIUS", "BIOSANO", "BAXTER"):
            hmacs = set(pmap.loc[pmap["nom_up"].str.contains(lab, regex=False), "prov_hmac"])
            n_gan_cena = cena["prov_ganador_hmac"].isin(hmacs).sum()
            n_gan_all = df["prov_ganador_hmac"].isin(hmacs).sum()
            print(f"  Caso publico '{lab:<9}': gano {n_gan_cena:>3} items en Cenabast | {n_gan_all:>5,} items en todo salud (2011-2015)")

    # 3. Generar Fig. 2 del paper (distribucion de spread y CV por estrato de n_ofertas)
    print("\n=== 3. GENERANDO FIG. 2 DEL PAPER ===")
    df_clean_plot = df[df["flag_posible_error_unidad"] == 0]
    estratos = ["3", "4-5", "6+"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=160)

    # (a) Spread crudo (p0-p95 para legibilidad)
    ax = axes[0, 0]
    for est, col in zip(estratos, colors):
        vals = df_clean_plot.loc[df_clean_plot["estrato_ofertas"] == est, "spread"].clip(upper=2.5)
        ax.hist(vals, bins=45, density=True, histtype="step", linewidth=1.8, label=f"n={est}", color=col)
    ax.set_title("(a) Spread crudo por estrato de ofertas (recorte <= 2.5)")
    ax.set_xlabel("spread = (b(2) - b(1)) / b(1)")
    ax.set_ylabel("Densidad")
    ax.legend()
    ax.grid(alpha=0.25)

    # (b) CV crudo
    ax = axes[0, 1]
    for est, col in zip(estratos, colors):
        vals = df_clean_plot.loc[df_clean_plot["estrato_ofertas"] == est, "cv_perdedoras"].clip(upper=1.5)
        ax.hist(vals, bins=45, density=True, histtype="step", linewidth=1.8, label=f"n={est}", color=col)
    ax.set_title("(b) CV de perdedoras reales por estrato (recorte <= 1.5)")
    ax.set_xlabel("CV = sigma(L) / mu(L)")
    ax.set_ylabel("Densidad")
    ax.legend()
    ax.grid(alpha=0.25)

    # (c) log1p(spread) estandarizado robusto por mercado_final
    ax = axes[1, 0]
    for est, col in zip(estratos, colors):
        vals = df_clean_plot.loc[df_clean_plot["estrato_ofertas"] == est, "log_spread_rob_mfinal"].clip(-3, 5)
        ax.hist(vals, bins=45, density=True, histtype="step", linewidth=1.8, label=f"n={est}", color=col)
    ax.set_title("(c) log(1+spread) estandarizado en mercado comparable")
    ax.set_xlabel("z robusto (mediana / IQR)")
    ax.set_ylabel("Densidad")
    ax.legend()
    ax.grid(alpha=0.25)

    # (d) CV estandarizado robusto por mercado_final
    ax = axes[1, 1]
    for est, col in zip(estratos, colors):
        vals = df_clean_plot.loc[df_clean_plot["estrato_ofertas"] == est, "cv_rob_mfinal_clip"].clip(-3, 5)
        ax.hist(vals, bins=45, density=True, histtype="step", linewidth=1.8, label=f"n={est}", color=col)
    ax.set_title("(d) CV estandarizado en mercado comparable")
    ax.set_xlabel("z robusto (mediana / IQR)")
    ax.set_ylabel("Densidad")
    ax.legend()
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig_path = FIG_DIR / "fig2_distribucion_senales.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figura guardada en: {fig_path.relative_to(BASE_DIR)}")
    print("\n=== FASE 2 COMPLETADA ===")


if __name__ == "__main__":
    main()
