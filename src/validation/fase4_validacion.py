r"""
Fase 4: Validacion sin verdad terreno (4 chequeos complementarios, Seccion 4.6 del paper):
  (a) Verificacion de sentido comun con casos historicos sancionados enlazables
      (Cenabast 2011-2013 cartel activo vs 2014-2015 post-cartel, y laboratorios
      publicos sancionados usando solo localmente data/private_keys/proveedores_map.parquet).
  (b) Generacion de muestra ciega anonimizada (n=36 items ONU 51: 12 alertas conjuntas,
      12 desacuerdos y 12 no-alertas) para revision estructurada por el equipo / revisor externo.
  (c) Analisis de sensibilidad (mercado Nivel 1 vs Nivel 2, con/sin n_ofertas, periodo
      2011-2013 vs 2014-2015, ONU 51 solo vs ONU 51+42).
  (d) Inyeccion de patrones sinteticos estilizados de cover bidding sobre fondo real
      (reportando recuperacion en Top-q y AUROC sintetico, explicitamente no extrapolables
      a precision/recall real).

Uso:
    .\.venv\Scripts\python.exe src/validation/fase4_validacion.py
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SCORES_PATH = BASE_DIR / "results" / "models" / "scores_universo.parquet"
PRIV_MAP = BASE_DIR / "data" / "private_keys" / "proveedores_map.parquet"
TABLES_DIR = BASE_DIR / "results" / "tables"
FIGURES_DIR = BASE_DIR / "results" / "figures"
REVIEW_DIR = BASE_DIR / "results" / "review_samples"

BUDGETS = [0.01, 0.02, 0.05]


def jaccard_top_q(score_a: np.ndarray, score_b: np.ndarray, q: float = 0.02) -> float:
    k = max(1, int(round(len(score_a) * q)))
    top_a = set(np.argpartition(score_a, -k)[-k:])
    top_b = set(np.argpartition(score_b, -k)[-k:])
    union = len(top_a | top_b)
    return len(top_a & top_b) / union if union > 0 else 0.0


def chequeo_a_casos_historicos(df: pd.DataFrame):
    print("=== (a) VERIFICACION DE SENTIDO COMUN: CASOS HISTORICOS CENABAST ===")
    cena = df[df["es_cenabast"] == 1].copy()
    cena["periodo"] = np.where(cena["year"] <= 2013, "2011-2013 (cartel activo)", "2014-2015 (post-cartel)")

    res_periodo = (
        cena.groupby("periodo")
        .agg(
            items=("codigo_item", "count"),
            pct_ocsvm_med=("pct_ocsvm", "median"),
            pct_if_med=("pct_if", "median"),
            tasa_alerta_ocsvm_2pct=("alerta_ocsvm_2pct", "mean"),
            tasa_alerta_if_2pct=("alerta_if_2pct", "mean"),
            tasa_alerta_conj_2pct=("alerta_conjunta_2pct", "mean"),
            tasa_alerta_conj_5pct=("alerta_conjunta_5pct", "mean"),
            spread_med=("spread", "median"),
            cv_med=("cv_perdedoras", "median"),
        )
        .reset_index()
    )
    print(res_periodo.to_string(index=False))

    # Cruce solo local con laboratorios publicos sancionados (TDLC 165/2018 y 172/2020)
    rows_labs = []
    if PRIV_MAP.exists():
        pmap = pd.read_parquet(PRIV_MAP)
        pmap["nom_up"] = pmap["nombre_proveedor_raw"].fillna("").str.upper()
        for lab in ("SANDERSON", "BIOSANO", "FRESENIUS", "BAXTER"):
            hmacs = set(pmap.loc[pmap["nom_up"].str.contains(lab, regex=False), "prov_hmac"])
            for scope_name, sub_df in [
                ("Cenabast 2011-2013", cena[cena["year"] <= 2013]),
                ("Cenabast 2014-2015", cena[cena["year"] >= 2014]),
                ("Todo salud 2011-2015", df),
            ]:
                m = sub_df["prov_ganador_hmac"].isin(hmacs)
                if m.sum() == 0:
                    continue
                s = sub_df.loc[m]
                rows_labs.append({
                    "laboratorio_caso_publico": lab,
                    "ambito": scope_name,
                    "items_ganados": int(len(s)),
                    "pct_ocsvm_med": round(float(s["pct_ocsvm"].median()), 4),
                    "pct_if_med": round(float(s["pct_if"].median()), 4),
                    "alertas_ocsvm_2pct": int(s["alerta_ocsvm_2pct"].sum()),
                    "alertas_if_2pct": int(s["alerta_if_2pct"].sum()),
                    "alertas_conj_2pct": int(s["alerta_conjunta_2pct"].sum()),
                })
    df_labs = pd.DataFrame(rows_labs)
    if not df_labs.empty:
        print("\nResumen por laboratorio de casos publicos sancionados (ganador del item):")
        print(df_labs.to_string(index=False))

    res_periodo.to_csv(TABLES_DIR / "validacion_cenabast_periodos.csv", index=False)
    df_labs.to_csv(TABLES_DIR / "validacion_cenabast_historica.csv", index=False)
    return res_periodo, df_labs


def chequeo_b_muestra_revision_estructurada(df: pd.DataFrame):
    print("\n=== (b) MUESTRA CIEGA ANONIMIZADA PARA REVISION ESTRUCTURADA (n=36) ===")
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    df51 = df[df["onu2"] == "51"].copy()
    rng = np.random.default_rng(42)

    conj = df51[df51["alerta_conjunta_2pct"] == 1]
    solo_s = df51[(df51["alerta_ocsvm_2pct"] == 1) & (df51["alerta_if_2pct"] == 0)]
    solo_i = df51[(df51["alerta_ocsvm_2pct"] == 0) & (df51["alerta_if_2pct"] == 1)]
    no_al = df51[(df51["alerta_ocsvm_5pct"] == 0) & (df51["alerta_if_5pct"] == 0)]

    s_conj = conj.sample(n=min(12, len(conj)), random_state=42).assign(grupo_real="alerta_conjunta_2pct")
    s_solo_s = solo_s.sample(n=min(6, len(solo_s)), random_state=42).assign(grupo_real="desacuerdo_solo_ocsvm")
    s_solo_i = solo_i.sample(n=min(6, len(solo_i)), random_state=42).assign(grupo_real="desacuerdo_solo_if")
    s_no = no_al.sample(n=min(12, len(no_al)), random_state=42).assign(grupo_real="no_alerta")

    muestra = pd.concat([s_conj, s_solo_s, s_solo_i, s_no], ignore_index=True)
    muestra = muestra.sample(frac=1.0, random_state=42).reset_index(drop=True)
    muestra.insert(0, "id_revision", [f"REV_{i:02d}" for i in range(1, len(muestra) + 1)])

    # Plantilla ciega (sin revelar grupo_real ni scores de modelo, 100% anonimizada)
    cols_ciega = [
        "id_revision", "codigo_externo", "codigo_item", "year", "month",
        "codigo_onu", "nombre_producto", "unidad_norm", "tipo_comprador",
        "n_ofertas", "b1", "b2", "precio_ganador_clp_const", "gano_mas_barata",
        "spread", "cv_perdedoras", "prov_ganador_hmac", "link",
    ]
    plantilla = muestra[cols_ciega].copy()
    plantilla["categoria_revision"] = ""   # [Explicacion_competitiva | Error_datos_o_unidad | Patron_inusual_requiere_escrutinio | Indeterminado]
    plantilla["criterios_no_precio"] = ""  # [Si | No | No_verificable]
    plantilla["notas_revisor"] = ""

    out_ciega = REVIEW_DIR / "muestra_revision_estructurada_36.csv"
    out_llave = REVIEW_DIR / "llave_muestra_ciega.csv"
    plantilla.to_csv(out_ciega, index=False)
    muestra[["id_revision", "codigo_externo", "codigo_item", "grupo_real", "pct_ocsvm", "pct_if"]].to_csv(out_llave, index=False)
    print(f"  Plantilla ciega (36 items ONU 51, 0 PII) guardada en: {out_ciega.relative_to(BASE_DIR)}")
    print(f"  Llave ciega guardada en: {out_llave.relative_to(BASE_DIR)}")
    print("  Composicion oculta:", dict(muestra["grupo_real"].value_counts()))


def chequeo_c_sensibilidad(df: pd.DataFrame):
    print("\n=== (c) ANALISIS DE SENSIBILIDAD (n=20,000 ONU 51, q=2%) ===")
    df51 = df[df["onu2"] == "51"].sample(n=20_000, random_state=42).reset_index(drop=True)

    def fit_both(X_mat: np.ndarray):
        Xs = StandardScaler().fit_transform(X_mat)
        s_svm = -OneClassSVM(kernel="rbf", nu=0.02, gamma="scale").fit(Xs).decision_function(Xs)
        s_if = -IsolationForest(n_estimators=200, max_samples=256, random_state=42, n_jobs=-1).fit(Xs).decision_function(Xs)
        return s_svm, s_if

    # Base: mercado_final + log_n_ofertas
    f_base = ["log_spread_rob_mfinal", "cv_rob_mfinal_clip", "log_n_ofertas"]
    df51["log_n_ofertas"] = np.log(df51["n_ofertas"].clip(lower=1))
    s_svm_base, s_if_base = fit_both(df51[f_base].to_numpy())

    variantes = [
        ("Mercado Nivel 2 puro (sin Nivel 1)", df51[["spread_rob_n2_clip", "cv_rob_n2_clip", "log_n_ofertas"]].to_numpy()),
        ("Sin covariable log(n_ofertas)", df51[["log_spread_rob_mfinal", "cv_rob_mfinal_clip"]].to_numpy()),
    ]

    rows = []
    for nombre, X_var in variantes:
        sv, sif = fit_both(X_var)
        rows.append({
            "variante": nombre,
            "jaccard_ocsvm_vs_base_2pct": round(jaccard_top_q(s_svm_base, sv, 0.02), 4),
            "spearman_ocsvm_vs_base": round(float(spearmanr(s_svm_base, sv)[0]), 4),
            "jaccard_if_vs_base_2pct": round(jaccard_top_q(s_if_base, sif, 0.02), 4),
            "spearman_if_vs_base": round(float(spearmanr(s_if_base, sif)[0]), 4),
            "jaccard_ocsvm_vs_if_en_variante": round(jaccard_top_q(sv, sif, 0.02), 4),
        })

    # Sensibilidad por subperiodo (2011-2013 vs 2014-2015) y por rubro (ONU 51 vs ONU 42)
    for lbl, sub in [
        ("Subperiodo 2011-2013 (ONU 51)", df[(df["onu2"] == "51") & (df["year"] <= 2013)]),
        ("Subperiodo 2014-2015 (ONU 51)", df[(df["onu2"] == "51") & (df["year"] >= 2014)]),
        ("Solo ONU 42 (Insumos medicos)", df[df["onu2"] == "42"]),
    ]:
        j_2 = jaccard_top_q(sub["score_ocsvm"].to_numpy(), sub["score_if"].to_numpy(), 0.02)
        rho = float(spearmanr(sub["score_ocsvm"], sub["score_if"])[0])
        rows.append({
            "variante": lbl,
            "jaccard_ocsvm_vs_base_2pct": np.nan,
            "spearman_ocsvm_vs_base": np.nan,
            "jaccard_if_vs_base_2pct": np.nan,
            "spearman_if_vs_base": np.nan,
            "jaccard_ocsvm_vs_if_en_variante": round(j_2, 4),
            "spearman_ocsvm_vs_if": round(rho, 4),
        })

    df_sens = pd.DataFrame(rows)
    df_sens.to_csv(TABLES_DIR / "validacion_sensibilidad_fase4.csv", index=False)
    print(df_sens.to_string(index=False))
    return df_sens


def chequeo_d_inyeccion_sintetica(df: pd.DataFrame):
    print("\n=== (d) INYECCION SINTETICA DE PATRONES DE COVER BIDDING (SOBRE FONDO REAL) ===")
    print("  Nota: Tasas de recuperacion sintetica != precision/recall en el mundo real.")
    df51 = df[df["onu2"] == "51"].sample(n=20_000, random_state=42).reset_index(drop=True)
    df51["log_n_ofertas"] = np.log(df51["n_ofertas"].clip(lower=1))
    X_bg = df51[["log_spread_rob_mfinal", "cv_rob_mfinal_clip", "log_n_ofertas"]].to_numpy(dtype=np.float64)

    n_inj = 200  # 1% de inyeccion (heuristica de trabajo)
    rng = np.random.default_rng(123)
    log_n_inj = rng.choice(X_bg[:, 2], size=n_inj, replace=True)

    escenarios = {
        "S1_cover_bidding_concentrado": np.column_stack([
            rng.uniform(2.5, 4.5, size=n_inj),   # spread alto
            rng.uniform(-2.5, -1.2, size=n_inj), # CV perdedoras muy concentrado
            log_n_inj,
        ]),
        "S2_brecha_y_dispersion_extrema": np.column_stack([
            rng.uniform(3.0, 5.0, size=n_inj),   # spread muy alto
            rng.uniform(1.8, 3.5, size=n_inj),   # CV perdedoras alto
            log_n_inj,
        ]),
        "S3_mixto_50_50": np.vstack([
            np.column_stack([rng.uniform(2.5, 4.5, size=n_inj // 2), rng.uniform(-2.5, -1.2, size=n_inj // 2), log_n_inj[:n_inj // 2]]),
            np.column_stack([rng.uniform(3.0, 5.0, size=n_inj // 2), rng.uniform(1.8, 3.5, size=n_inj // 2), log_n_inj[n_inj // 2:]]),
        ]),
    }

    rows = []
    for esc_name, X_inj in escenarios.items():
        X_comb = np.vstack([X_bg, X_inj])
        y_syn = np.concatenate([np.zeros(len(X_bg), dtype=int), np.ones(n_inj, dtype=int)])
        Xs = StandardScaler().fit_transform(X_comb)

        s_svm = -OneClassSVM(kernel="rbf", nu=0.02, gamma="scale").fit(Xs).decision_function(Xs)
        s_if = -IsolationForest(n_estimators=200, max_samples=256, random_state=42, n_jobs=-1).fit(Xs).decision_function(Xs)

        for mod_name, sc in [("One-Class SVM", s_svm), ("Isolation Forest", s_if)]:
            auc = roc_auc_score(y_syn, sc)
            rec = {}
            for q in BUDGETS:
                k = max(1, int(round(len(sc) * q)))
                top_idx = np.argpartition(sc, -k)[-k:]
                rec[f"rec_top_{int(q*100)}pct"] = round(float(y_syn[top_idx].sum() / n_inj), 4)
            rows.append({
                "escenario_sintetico": esc_name,
                "modelo": mod_name,
                "n_fondo": len(X_bg),
                "n_inyectados": n_inj,
                "auroc_sintetico": round(float(auc), 4),
                **rec,
            })

    df_syn = pd.DataFrame(rows)
    df_syn.to_csv(TABLES_DIR / "validacion_sintetica_fase4.csv", index=False)
    print(df_syn.to_string(index=False))
    return df_syn


def generar_fig4(df_sens: pd.DataFrame, df_syn: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)

    # Panel (a): Recuperacion sintetica en Top 2% y Top 5%
    ax = axes[0]
    escs = df_syn["escenario_sintetico"].unique()
    x = np.arange(len(escs))
    w = 0.35
    svm_r2 = [df_syn[(df_syn["escenario_sintetico"] == e) & (df_syn["modelo"] == "One-Class SVM")]["rec_top_2pct"].iloc[0] for e in escs]
    if_r2 = [df_syn[(df_syn["escenario_sintetico"] == e) & (df_syn["modelo"] == "Isolation Forest")]["rec_top_2pct"].iloc[0] for e in escs]
    ax.bar(x - w / 2, svm_r2, width=w, label="One-Class SVM", color="#1f77b4")
    ax.bar(x + w / 2, if_r2, width=w, label="Isolation Forest", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(["S1: Cover\nconcentrado", "S2: Brecha+\nCV extremo", "S3: Mixto\n50/50"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Tasa de recuperacion en Top 2% (sintetica)")
    ax.set_title("(a) Recuperacion bajo inyeccion sintetica (q=2%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Acuerdo OCSVM vs IF (Jaccard q=2%) por variante/subconjunto
    ax = axes[1]
    labels = [
        "Nivel 2 puro",
        "Sin log(n_of)",
        "ONU 51\n2011-2013",
        "ONU 51\n2014-2015",
        "Solo ONU 42",
    ]
    vals = df_sens["jaccard_ocsvm_vs_if_en_variante"].tolist()[:len(labels)]
    ax.barh(labels, vals, color="#2ca02c", alpha=0.85)
    ax.set_xlim(0, 0.7)
    ax.set_xlabel("Indice de Jaccard OCSVM vs. IF (q=2%)")
    ax.set_title("(b) Sensibilidad del acuerdo entre modelos")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    out_fig = FIGURES_DIR / "fig4_sensibilidad_y_sinteticos.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigura 4 guardada en: {out_fig.relative_to(BASE_DIR)}")


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    df = pd.read_parquet(SCORES_PATH)
    chequeo_a_casos_historicos(df)
    chequeo_b_muestra_revision_estructurada(df)
    df_sens = chequeo_c_sensibilidad(df)
    df_syn = chequeo_d_inyeccion_sintetica(df)
    generar_fig4(df_sens, df_syn)

    print(f"\n=== FASE 4 COMPLETADA EN {time.perf_counter() - t0:.1f} s ===")


if __name__ == "__main__":
    main()
