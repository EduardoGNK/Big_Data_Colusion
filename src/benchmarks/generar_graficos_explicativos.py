r"""
Genera 2 figuras explicativas adicionales para entender y presentar los resultados finales:
  - results/figures/fig1_embudo_y_volumen.png:
      (a) Embudo Big Data en PySpark (67.44M filas -> 3,847 alertas consenso q=2%)
      (b) Volumen anual de items elegibles (ONU 51 vs ONU 42, 2011-2015)
  - results/figures/fig6_cenabast_y_desacuerdos.png:
      (a) Evolucion anual en Cenabast (2011-2013 cartel activo vs 2014-2015 post-cartel):
          CV mediano de perdedoras y tasa de alertas conjuntas q=2%
      (b) Anatomia de desacuerdos (q=2%): perfil mediano de log(1+spread), CV y n_ofertas
          para No-alerta, Solo OCSVM, Solo IF y Alerta Conjunta.

Uso:
    .\.venv\Scripts\python.exe src/benchmarks/generar_graficos_explicativos.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SCORES_PATH = BASE_DIR / "results" / "models" / "scores_universo.parquet"
EMBUDO_CSV = BASE_DIR / "results" / "tables" / "embudo_exclusiones.csv"
FIG_DIR = BASE_DIR / "results" / "figures"
TAB_DIR = BASE_DIR / "results" / "tables"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(SCORES_PATH)
    emb = pd.read_csv(EMBUDO_CSV)

    # ------------------------------------------------------------------
    # FIGURA 1: Embudo Big Data + Volumen anual ONU 51 vs ONU 42
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)

    # Panel (a): Embudo en escala logaritmica
    ax = axes[0]
    n_brutas = int(emb.iloc[0]["conteo"])
    n_onu = int(emb.iloc[1]["conteo"])
    n_clean = int(emb.iloc[4]["conteo"])
    n_elig = len(df)
    n_consenso = int(df["alerta_conjunta_2pct"].sum())

    etapas = [
        "1. Filas brutas\ntodo ChileCompra",
        "2. Filas salud\n(ONU 51 + 42)",
        "3. Ofertas validas\nconsolidadas (HMAC)",
        "4. Items limpios\n(>=3 of., sin err. unid.)",
        "5. Alertas consenso\nOCSVM + IF (q=2%)",
    ]
    valores = [n_brutas, n_onu, n_clean, n_elig, n_consenso]
    colores = ["#4c72b0", "#55a868", "#8172b2", "#ccb974", "#c44e52"]

    y_pos = np.arange(len(etapas))[::-1]
    bars = ax.barh(y_pos, valores, color=colores, alpha=0.9)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(etapas, fontsize=9)
    ax.set_xlabel("Cantidad de registros / items (escala logaritmica)")
    ax.set_title("(a) Embudo Big Data: de 67,4M filas a 3.847 alertas")
    ax.set_xlim(1e3, 3e8)
    for bar, v in zip(bars, valores):
        ax.text(v * 1.18, bar.get_y() + bar.get_height() / 2, f"{v:,}",
                va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.grid(axis="x", which="both", alpha=0.25)

    # Panel (b): Items limpios por ano y rubro (ONU 51 vs ONU 42)
    ax = axes[1]
    by_yr = df.groupby(["year", "onu2"]).size().unstack(fill_value=0)
    yrs = by_yr.index.astype(str)
    ax.bar(yrs, by_yr.get("51", 0) / 1e3, label="ONU 51: Medicamentos", color="#1f77b4")
    ax.bar(yrs, by_yr.get("42", 0) / 1e3, bottom=by_yr.get("51", 0) / 1e3,
           label="ONU 42: Insumos medicos", color="#ff7f0e", alpha=0.85)
    ax.set_title("(b) Items elegibles limpios por ano (n=330.400)")
    ax.set_xlabel("Ano")
    ax.set_ylabel("Miles de items elegibles")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    f1 = FIG_DIR / "fig1_embudo_y_volumen.png"
    plt.savefig(f1, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURA 6: Cenabast 2011-2015 (cartel vs post-cartel) + Anatomia desacuerdos
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)

    # Panel (a): Cenabast anual
    ax = axes[0]
    cena = df[df["es_cenabast"] == 1].copy()
    c_yr = cena.groupby("year").agg(
        items=("codigo_item", "count"),
        cv_med=("cv_perdedoras", "median"),
        spread_med=("spread", "median"),
        tasa_conj_2pct=("alerta_conjunta_2pct", "mean"),
    ).reset_index()

    ax.axvspan(2010.7, 2013.5, color="#f8d7da", alpha=0.45, label="Periodo cartel ampollas (<=2013)")
    ax.axvspan(2013.5, 2015.3, color="#d4edda", alpha=0.45, label="Post-cartel (2014-2015)")
    l1 = ax.plot(c_yr["year"], c_yr["cv_med"], marker="o", linewidth=2.2, color="#1f77b4", label="CV mediano perdedoras")
    ax.set_xlabel("Ano (Cenabast, n total = 366 items limpios)")
    ax.set_ylabel("CV mediano de ofertas perdedoras", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.set_xticks([2011, 2012, 2013, 2014, 2015])
    ax.set_ylim(0, 0.30)

    ax2 = ax.twinx()
    l2 = ax2.plot(c_yr["year"], c_yr["tasa_conj_2pct"] * 100, marker="s", linestyle="--",
                  linewidth=2.0, color="#d62728", label="Tasa alerta conjunta q=2% (%)")
    ax2.set_ylabel("Tasa de alertas conjuntas q=2% (%)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0, 8.0)

    ax.set_title("(a) Cenabast 2011-2015: dispersion y alertas (descriptivo)")
    lines_a, labels_a = ax.get_legend_handles_labels()
    lines_b, labels_b = ax2.get_legend_handles_labels()
    ax.legend(lines_a + lines_b, labels_a + labels_b, fontsize=7.8, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel (b): Anatomia de desacuerdos en q=2%
    ax = axes[1]
    conds = [
        (df["alerta_ocsvm_2pct"] == 0) & (df["alerta_if_2pct"] == 0),
        (df["alerta_ocsvm_2pct"] == 1) & (df["alerta_if_2pct"] == 0),
        (df["alerta_ocsvm_2pct"] == 0) & (df["alerta_if_2pct"] == 1),
        (df["alerta_ocsvm_2pct"] == 1) & (df["alerta_if_2pct"] == 1),
    ]
    grupos = ["No alerta", "Solo OCSVM", "Solo IF", "Consenso\n(OCSVM+IF)"]
    df["grupo_alerta_2pct"] = np.select(conds, grupos, default="No alerta")

    anat = (
        df.groupby("grupo_alerta_2pct")
        .agg(
            items=("codigo_item", "count"),
            spread_med=("spread", "median"),
            cv_med=("cv_perdedoras", "median"),
            n_of_med=("n_ofertas", "median"),
            gano_barata=("gano_mas_barata", "mean"),
            log_sp_z_med=("log_spread_rob_mfinal", "median"),
            cv_z_med=("cv_rob_mfinal_clip", "median"),
        )
        .reindex(grupos)
    )
    anat.to_csv(TAB_DIR / "anatomia_desacuerdos_2pct.csv")

    x = np.arange(len(grupos))
    w = 0.27
    ax.bar(x - w, anat["log_sp_z_med"], width=w, label="z robusto log(1+spread)", color="#1f77b4")
    ax.bar(x, anat["cv_z_med"], width=w, label="z robusto CV perdedoras", color="#ff7f0e")
    ax.bar(x + w, anat["spread_med"], width=w, label="spread crudo mediano", color="#2ca02c")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(grupos, fontsize=9)
    ax.set_ylabel("Valor mediano de la senal")
    ax.set_title("(b) Anatomia de alertas y desacuerdos (q=2%, n=330.400)")
    ax.legend(fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    f6 = FIG_DIR / "fig6_cenabast_y_desacuerdos.png"
    plt.savefig(f6, bbox_inches="tight")
    plt.close(fig)

    print("=== ANATOMIA DE ALERTAS Y DESACUERDOS (q=2%) ===")
    print(anat.to_string())
    print(f"\nFiguras generadas:\n  - {f1.relative_to(BASE_DIR)}\n  - {f6.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
