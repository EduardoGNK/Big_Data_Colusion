r"""
Analisis explicativo y Fig. 7: Evaluacion honesta de la capacidad de verificacion
y deteccion en los casos historicos de Cenabast (co-participacion de >=2 laboratorios
sancionados: Sanderson, Fresenius Kabi, Biosano, Baxter) vs. resto de Cenabast y ONU 51.

Uso:
    .\.venv\Scripts\python.exe src/validation/generar_fig7_verificacion_honesta.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CLEAN_DIR = BASE_DIR / "data" / "clean" / "med_ofertas"
SCORES_PATH = BASE_DIR / "results" / "models" / "scores_universo.parquet"
PRIV_MAP = BASE_DIR / "data" / "private_keys" / "proveedores_map.parquet"
FIG_DIR = BASE_DIR / "results" / "figures"


def main():
    df = pd.read_parquet(SCORES_PATH)
    pmap = pd.read_parquet(PRIV_MAP)
    pmap["nom_up"] = pmap["nombre_proveedor_raw"].fillna("").str.upper()

    # Identificar HMACs de los 4 laboratorios de sentencias publicas TDLC 165/2018 y 172/2020
    lab_hmacs = set(
        pmap.loc[pmap["nom_up"].str.contains("SANDERSON|FRESENIUS|BIOSANO|BAXTER", regex=True), "prov_hmac"]
    )

    # Leer ofertas de Cenabast desde capa clean para contar co-participacion por item
    cena_offers = pd.read_parquet(
        CLEAN_DIR,
        columns=["codigo_externo", "codigo_item", "es_cenabast", "prov_hmac"],
        filters=[("es_cenabast", "==", True)],
    ).drop_duplicates(["codigo_externo", "codigo_item", "prov_hmac"])

    cena_offers["es_lab_sanc"] = cena_offers["prov_hmac"].isin(lab_hmacs).astype(int)
    co = cena_offers.groupby(["codigo_externo", "codigo_item"], as_index=False)["es_lab_sanc"].sum()
    co = co.rename(columns={"es_lab_sanc": "n_labs_sancionados"})

    cena = df[df["es_cenabast"] == 1].merge(co, on=["codigo_externo", "codigo_item"], how="left")
    cena["n_labs_sancionados"] = cena["n_labs_sancionados"].fillna(0).astype(int)

    # Grupos para comparacion honesta
    g_cartel_activo = cena[(cena["year"] <= 2013) & (cena["n_labs_sancionados"] >= 2)]
    g_cartel_post = cena[(cena["year"] >= 2014) & (cena["n_labs_sancionados"] >= 2)]
    g_otros_cena = cena[cena["n_labs_sancionados"] < 2]

    print("=== VERIFICACION HONESTA: CO-PARTICIPACION DE >=2 LABS SANCIONADOS EN CENABAST ===")
    for lbl, sub in [
        ("Cenabast 2011-2013 (>=2 labs sancionados)", g_cartel_activo),
        ("Cenabast 2014-2015 (>=2 labs sancionados)", g_cartel_post),
        ("Cenabast 2011-2015 (otros items, <2 labs)", g_otros_cena),
        ("Todo ONU 51 limpio (referencia global)", df[df["onu2"] == "51"]),
    ]:
        if len(sub) == 0:
            print(f"  {lbl}: n=0")
            continue
        print(
            f"  {lbl:<44} | n={len(sub):>6,} | "
            f"spread_med={sub['spread'].median():.3f} | cv_med={sub['cv_perdedoras'].median():.3f} | "
            f"pct_IF_med={sub['pct_if'].median():.3f} | pct_SVM_med={sub['pct_ocsvm'].median():.3f} | "
            f"Top5%_IF={(sub['pct_if']>=0.95).mean()*100:4.1f}% | Top5%_SVM={(sub['pct_ocsvm']>=0.95).mean()*100:4.1f}% | "
            f"Top10%_IF={(sub['pct_if']>=0.90).mean()*100:4.1f}%"
        )

    # Generar Fig. 7 explicativa (2 paneles)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)

    # Panel (a): Distribucion de percentiles de anomalia (IF y OCSVM) en Cenabast cartel activo (>=2 labs)
    ax = axes[0]
    data_box = [
        g_cartel_activo["pct_if"].to_numpy(),
        g_cartel_activo["pct_ocsvm"].to_numpy(),
        g_otros_cena["pct_if"].to_numpy(),
        g_otros_cena["pct_ocsvm"].to_numpy(),
    ]
    labels_box = [
        f"IF\n(>=2 labs, 11-13)\nn={len(g_cartel_activo)}",
        f"OCSVM\n(>=2 labs, 11-13)\nn={len(g_cartel_activo)}",
        f"IF\n(Otros Cenabast)\nn={len(g_otros_cena)}",
        f"OCSVM\n(Otros Cenabast)\nn={len(g_otros_cena)}",
    ]
    bp = ax.boxplot(data_box, tick_labels=labels_box, patch_artist=True, widths=0.55)
    for patch, col in zip(bp["boxes"], ["#ff7f0e", "#1f77b4", "#ffbb78", "#aec7e8"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.8)
    ax.axhline(0.95, color="#d62728", linestyle="--", linewidth=1.3, label="Umbral Top 5% (alerta)")
    ax.axhline(0.50, color="gray", linestyle=":", linewidth=1.0, label="Mediana global (0.50)")
    ax.set_ylabel("Percentil de score de anomalia (0 = normal, 1 = muy inusual)")
    ax.set_title("(a) Donde caen los items de Cenabast con >=2 labs sancionados")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Donde se ubican en el plano (log_spread_rob, cv_rob) los items de cartel activo vs fondo ONU 51
    ax = axes[1]
    bg = df[df["onu2"] == "51"].sample(n=15_000, random_state=42)
    ax.scatter(bg["log_spread_rob_mfinal"], bg["cv_rob_mfinal_clip"],
               s=5, alpha=0.14, color="#9e9e9e", label="Fondo ONU 51 (n=15.000 muestra)")
    ax.scatter(g_cartel_activo["log_spread_rob_mfinal"], g_cartel_activo["cv_rob_mfinal_clip"],
               s=32, alpha=0.85, color="#d62728", edgecolor="black", linewidth=0.4,
               label=f"Cenabast 11-13 (>=2 labs sanc., n={len(g_cartel_activo)})")
    ax.scatter(g_cartel_post["log_spread_rob_mfinal"], g_cartel_post["cv_rob_mfinal_clip"],
               s=28, alpha=0.80, color="#2ca02c", marker="s",
               label=f"Cenabast 14-15 (>=2 labs sanc., n={len(g_cartel_post)})")
    ax.axhline(0, color="black", linewidth=0.6, alpha=0.4)
    ax.axvline(0, color="black", linewidth=0.6, alpha=0.4)
    ax.set_xlim(-3.5, 8.0)
    ax.set_ylim(-3.5, 6.0)
    ax.set_xlabel("log(1 + spread) estandarizado en mercado comparable")
    ax.set_ylabel("CV de perdedoras estandarizado en mercado comparable")
    ax.set_title("(b) Ubicacion real de Cenabast en el espacio de senales")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_fig = FIG_DIR / "fig7_verificacion_cenabast_honesta.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigura 7 guardada en: {out_fig.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
