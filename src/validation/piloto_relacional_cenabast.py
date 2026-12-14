r"""
Piloto Relacional (Opciones 1 + 3) en Cenabast 2011-2015, sin modificar data/clean/med_ofertas/.

REGLA ESTRICTA DE VALIDACION (PRE-REGISTRADA EN CODIGO):
  1) Todas las metricas, umbrales (heuristica de trabajo) y el score compuesto se fijan
     A PRIORI y se calculan 100% a ciegas usando solo prov_hmac.
  2) Referencia nula: 1,000 permutaciones de ganadores entre los oferentes de cada item
     (y dentro del mismo codigo_onu) para obtener p-valores empiricos.
  3) SOLO al final, sin ajustar ningun parametro, se verifica en que posicion/percentil
     aparecen los pares de los 4 laboratorios de las sentencias publicas TDLC
     (Sanderson, Fresenius Kabi, Biosano, Baxter). Todos los demas proveedores
     permanecen estrictamente anonimizados (PROV_XXXX).

Salidas:
  - results/tables/piloto_relacional_pares_cenabast.csv (100% anonimizado)
  - results/tables/piloto_relacional_perdedores_cenabast.csv (100% anonimizado)
  - results/figures/fig8_piloto_relacional_cenabast.png

Uso:
    .\.venv\Scripts\python.exe src/validation/piloto_relacional_cenabast.py
"""

import itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CLEAN_DIR = BASE_DIR / "data" / "clean" / "med_ofertas"
PRIV_MAP = BASE_DIR / "data" / "private_keys" / "proveedores_map.parquet"
TABLES_DIR = BASE_DIR / "results" / "tables"
FIGURES_DIR = BASE_DIR / "results" / "figures"

# Parametros fijados A PRIORI (heuristica de trabajo, NO ajustados post-hoc)
MIN_COPART_ITEMS = 5       # Minimo de items compartidos por par
MIN_DERROTAS_RIVAL = 5     # Minimo de derrotas frente a un mismo ganador (perdedor sistematico)
MARGEN_PEQ_MAX = 0.25      # Margen pequeno repetido: (0%, +25%] sobre el ganador
N_PERMUTACIONES = 1_000    # Permutaciones para referencia nula
RNG_SEED = 42


def cargar_cenabast_clean() -> pd.DataFrame:
    df = pd.read_parquet(
        CLEAN_DIR,
        columns=[
            "codigo_externo", "codigo_item", "year", "month", "onu2", "codigo_onu",
            "es_cenabast", "prov_hmac", "es_ganadora", "monto_unitario_clp_const",
        ],
        filters=[("es_cenabast", "==", True)],
    )
    # Deduplicar cross-mes (igual que Fase 2) sin alterar data/clean/
    df = df.sort_values(["year", "month"]).drop_duplicates(
        subset=["codigo_externo", "codigo_item", "prov_hmac"], keep="first"
    )
    # Mantener items con al menos 2 oferentes y exactamente 1 ganadora en Cenabast
    # (en analisis relacional de pares, los duopolios de 2 ofertas tambien importan!)
    g = df.groupby(["codigo_externo", "codigo_item"]).agg(
        n_of=("prov_hmac", "nunique"),
        n_gan=("es_ganadora", "sum"),
    )
    valid_keys = g[(g["n_of"] >= 2) & (g["n_gan"] == 1)].index
    df = df.set_index(["codigo_externo", "codigo_item"]).loc[valid_keys].reset_index()
    df["item_uid"] = df["codigo_externo"].astype(str) + "|" + df["codigo_item"].astype(str)
    return df


def calcular_metricas_pares(df: pd.DataFrame):
    # Mapeo de items por proveedor
    prov_items = df.groupby("prov_hmac")["item_uid"].apply(set).to_dict()
    prov_lics = df.groupby("prov_hmac")["codigo_externo"].apply(set).to_dict()

    # Estructura por item para calculo rapido y permutaciones
    items_data = []
    pair_records = defaultdict(list)

    for item_uid, grp in df.groupby("item_uid"):
        provs = grp["prov_hmac"].tolist()
        gains = grp["es_ganadora"].tolist()
        prices = grp["monto_unitario_clp_const"].tolist()
        onu = grp["codigo_onu"].iloc[0]
        yr = int(grp["year"].iloc[0])
        cod_ext = grp["codigo_externo"].iloc[0]

        win_idx = gains.index(True)
        winner = provs[win_idx]
        p_win = prices[win_idx]
        price_map = dict(zip(provs, prices))

        items_data.append((item_uid, onu, yr, provs, winner))

        for a, b in itertools.combinations(sorted(set(provs)), 2):
            pair_records[(a, b)].append({
                "item_uid": item_uid,
                "codigo_externo": cod_ext,
                "onu": onu,
                "year": yr,
                "winner": winner,
                "p_a": price_map[a],
                "p_b": price_map[b],
                "p_win": p_win,
            })

    # Calcular metricas observadas para pares con >= MIN_COPART_ITEMS
    rows = []
    active_pairs = []
    for (a, b), recs in pair_records.items():
        n_shared = len(recs)
        if n_shared < MIN_COPART_ITEMS:
            continue
        active_pairs.append((a, b))

        # 1) Co-participacion: Jaccard en items y en licitaciones
        j_items = len(prov_items[a] & prov_items[b]) / len(prov_items[a] | prov_items[b])
        j_lics = len(prov_lics[a] & prov_lics[b]) / len(prov_lics[a] | prov_lics[b])

        # 2) Reparto de victorias y especializacion por producto (codigo_onu)
        w_a = sum(1 for r in recs if r["winner"] == a)
        w_b = sum(1 for r in recs if r["winner"] == b)
        w_ab = w_a + w_b
        dom_par = w_ab / n_shared
        equilibrio = (1.0 - abs(w_a - w_b) / w_ab) if w_ab > 0 else 0.0

        onu_a = {r["onu"] for r in recs if r["winner"] == a}
        onu_b = {r["onu"] for r in recs if r["winner"] == b}
        union_onu = onu_a | onu_b
        # Especializacion (1 = se reparten productos sin cruzarse; 0 = compiten en los mismos)
        if len(onu_a) > 0 and len(onu_b) > 0:
            espec_prod = 1.0 - (len(onu_a & onu_b) / len(union_onu))
        else:
            espec_prod = 0.0

        # 3) Margenes pequenos repetidos cuando uno gana y el otro pierde
        margenes = []
        for r in recs:
            if r["winner"] == a and r["p_a"] > 0:
                margenes.append((r["p_b"] - r["p_a"]) / r["p_a"])
            elif r["winner"] == b and r["p_b"] > 0:
                margenes.append((r["p_a"] - r["p_b"]) / r["p_b"])
        marg_arr = np.array(margenes, dtype=float) if margenes else np.array([])
        if len(marg_arr) > 0:
            prop_marg_peq = float(np.mean((marg_arr > 0.0) & (marg_arr <= MARGEN_PEQ_MAX)))
            marg_med = float(np.median(marg_arr))
            marg_iqr = float(np.quantile(marg_arr, 0.75) - np.quantile(marg_arr, 0.25))
        else:
            prop_marg_peq, marg_med, marg_iqr = 0.0, np.nan, np.nan

        n_11_13 = sum(1 for r in recs if r["year"] <= 2013)
        n_14_15 = sum(1 for r in recs if r["year"] >= 2014)

        rows.append({
            "prov_a": a,
            "prov_b": b,
            "n_items_compartidos": n_shared,
            "n_items_2011_2013": n_11_13,
            "n_items_2014_2015": n_14_15,
            "jaccard_items": round(j_items, 4),
            "jaccard_lics": round(j_lics, 4),
            "victorias_a": w_a,
            "victorias_b": w_b,
            "dominancia_par": round(dom_par, 4),
            "equilibrio_reparto": round(equilibrio, 4),
            "espec_productos": round(espec_prod, 4),
            "prop_margen_peq_25pct": round(prop_marg_peq, 4),
            "margen_mediano": round(marg_med, 4) if not np.isnan(marg_med) else np.nan,
            "margen_iqr": round(marg_iqr, 4) if not np.isnan(marg_iqr) else np.nan,
        })

    df_pairs = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # REFERENCIA NULA POR PERMUTACION (1,000 permutaciones)
    # Permutamos ganadores entre licitaciones del mismo mercado (codigo_onu):
    # para cada item, si el mismo codigo_onu aparece varias veces, reasignamos
    # aleatoriamente el ganador entre los oferentes del item (o permutando ganadores
    # dentro del mismo codigo_onu cuando participan en ese item).
    # ------------------------------------------------------------------
    rng = np.random.default_rng(RNG_SEED)
    active_set = set(active_pairs)

    # Pre-indexar items donde aparece cada par activo
    pair_to_items = defaultdict(list)
    for idx_it, (item_uid, onu, yr, provs, winner) in enumerate(items_data):
        pset = set(provs)
        for a, b in active_pairs:
            if a in pset and b in pset:
                pair_to_items[(a, b)].append(idx_it)

    # Agrupar items por codigo_onu para permutar ganadores dentro del mismo mercado
    onu_to_items = defaultdict(list)
    for idx_it, (_, onu, _, _, _) in enumerate(items_data):
        onu_to_items[onu].append(idx_it)

    # Ejecutar B permutaciones
    null_dom = {p: np.zeros(N_PERMUTACIONES) for p in active_pairs}
    null_eq = {p: np.zeros(N_PERMUTACIONES) for p in active_pairs}
    null_esp = {p: np.zeros(N_PERMUTACIONES) for p in active_pairs}

    for b_sim in range(N_PERMUTACIONES):
        # Asignar ganador nulo por item:
        # Si hay >=2 items en el mismo codigo_onu, permutamos los ganadores del mismo ONU
        # (y si el ganador permutado no oferto en ese item, sorteamos uniformemente entre
        # los oferentes reales del item, preservando la estructura de participacion).
        sim_winners = [None] * len(items_data)
        for onu, idxs in onu_to_items.items():
            orig_wins = [items_data[i][4] for i in idxs]
            perm_wins = rng.permutation(orig_wins)
            for i_it, cand_w in zip(idxs, perm_wins):
                provs = items_data[i_it][3]
                if cand_w in provs:
                    sim_winners[i_it] = cand_w
                else:
                    sim_winners[i_it] = provs[rng.integers(0, len(provs))]

        for pair in active_pairs:
            a, b = pair
            it_list = pair_to_items[pair]
            wa, wb = 0, 0
            oa, ob = set(), set()
            for i_it in it_list:
                w = sim_winners[i_it]
                if w == a:
                    wa += 1
                    oa.add(items_data[i_it][1])
                elif w == b:
                    wb += 1
                    ob.add(items_data[i_it][1])
            wab = wa + wb
            null_dom[pair][b_sim] = wab / len(it_list)
            null_eq[pair][b_sim] = (1.0 - abs(wa - wb) / wab) if wab > 0 else 0.0
            if oa and ob:
                null_esp[pair][b_sim] = 1.0 - (len(oa & ob) / len(oa | ob))
            else:
                null_esp[pair][b_sim] = 0.0

    # Agregar p-valores empiricos y z-scores contra el nulo
    p_dom, p_eq, p_esp, dom_null_med, esp_null_med = [], [], [], [], []
    for _, r in df_pairs.iterrows():
        pair = (r["prov_a"], r["prov_b"])
        nd, ne, ns = null_dom[pair], null_eq[pair], null_esp[pair]
        # p-valor empirico (cola superior, con correccion +1/(B+1))
        p_dom.append((np.sum(nd >= r["dominancia_par"] - 1e-12) + 1) / (N_PERMUTACIONES + 1))
        p_eq.append((np.sum(ne >= r["equilibrio_reparto"] - 1e-12) + 1) / (N_PERMUTACIONES + 1))
        p_esp.append((np.sum(ns >= r["espec_productos"] - 1e-12) + 1) / (N_PERMUTACIONES + 1))
        dom_null_med.append(float(np.mean(nd)))
        esp_null_med.append(float(np.mean(ns)))

    df_pairs["dom_nula_media"] = np.round(dom_null_med, 4)
    df_pairs["pval_dominancia"] = np.round(p_dom, 4)
    df_pairs["pval_equilibrio"] = np.round(p_eq, 4)
    df_pairs["esp_nula_media"] = np.round(esp_null_med, 4)
    df_pairs["pval_espec_prod"] = np.round(p_esp, 4)

    # Score relacional compuesto FIJADO A PRIORI (promedio de percentiles de 4 senales)
    df_pairs["score_relacional"] = (
        df_pairs["jaccard_lics"].rank(pct=True)
        + df_pairs["dominancia_par"].rank(pct=True)
        + df_pairs["equilibrio_reparto"].rank(pct=True)
        + df_pairs["prop_margen_peq_25pct"].rank(pct=True)
    ) / 4.0
    df_pairs = df_pairs.sort_values("score_relacional", ascending=False).reset_index(drop=True)
    df_pairs.insert(0, "rank_relacional", np.arange(1, len(df_pairs) + 1))
    df_pairs["percentil_relacional"] = np.round(1.0 - (df_pairs["rank_relacional"] - 1) / len(df_pairs), 4)
    return df_pairs


def calcular_perdedores_sistematicos(df: pd.DataFrame) -> pd.DataFrame:
    # Estadisticas globales por proveedor en Cenabast
    p_stats = df.groupby("prov_hmac").agg(
        total_ofertas=("item_uid", "count"),
        total_victorias=("es_ganadora", "sum"),
    )
    p_stats["tasa_victoria"] = p_stats["total_victorias"] / p_stats["total_ofertas"]

    # Emparejar cada oferta perdedora con la oferta ganadora de su mismo item
    gan = df[df["es_ganadora"]].set_index("item_uid")[["prov_hmac", "monto_unitario_clp_const"]].rename(
        columns={"prov_hmac": "prov_ganador", "monto_unitario_clp_const": "p_ganador"}
    )
    perd = df[~df["es_ganadora"]].merge(gan, on="item_uid", how="inner")
    perd = perd[perd["p_ganador"] > 0].copy()
    perd["margen_sobre_ganador"] = (perd["monto_unitario_clp_const"] - perd["p_ganador"]) / perd["p_ganador"]

    rows = []
    for (p_lose, p_win), g in perd.groupby(["prov_hmac", "prov_ganador"]):
        if len(g) < MIN_DERROTAS_RIVAL:
            continue
        m = g["margen_sobre_ganador"].to_numpy()
        prop_peq = float(np.mean((m > 0.0) & (m <= MARGEN_PEQ_MAX)))
        rows.append({
            "prov_perdedor": p_lose,
            "prov_ganador": p_win,
            "derrotas_ante_rival": len(g),
            "ofertas_totales_perdedor": int(p_stats.loc[p_lose, "total_ofertas"]),
            "tasa_victoria_perdedor": round(float(p_stats.loc[p_lose, "tasa_victoria"]), 4),
            "margen_mediano": round(float(np.median(m)), 4),
            "margen_iqr": round(float(np.quantile(m, 0.75) - np.quantile(m, 0.25)), 4),
            "prop_margen_0_25pct": round(prop_peq, 4),
        })

    df_lose = pd.DataFrame(rows)
    if not df_lose.empty:
        # Score de perdedor sistematico fijado A PRIORI:
        # muchas derrotas + baja tasa victoria + alta proporcion de margenes pequenos + bajo IQR
        df_lose["score_comparsa"] = (
            df_lose["derrotas_ante_rival"].rank(pct=True)
            + (1.0 - df_lose["tasa_victoria_perdedor"].rank(pct=True))
            + df_lose["prop_margen_0_25pct"].rank(pct=True)
            + (1.0 - df_lose["margen_iqr"].rank(pct=True))
        ) / 4.0
        df_lose = df_lose.sort_values("score_comparsa", ascending=False).reset_index(drop=True)
        df_lose.insert(0, "rank_comparsa", np.arange(1, len(df_lose) + 1))
    return df_lose


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = cargar_cenabast_clean()
    print(f"=== UNIVERSO CENABAST 2011-2015 (>=2 ofertas, 1 ganadora) ===")
    print(f"  Ofertas: {len(df):,} | Items unicos: {df['item_uid'].nunique():,} | "
          f"Licitaciones: {df['codigo_externo'].nunique():,} | Proveedores HMAC: {df['prov_hmac'].nunique():,}")

    # 1) Calculo 100% A CIEGAS (antes de mirar laboratorios sancionados)
    df_pairs = calcular_metricas_pares(df)
    df_lose = calcular_perdedores_sistematicos(df)

    # Guardar tablas 100% anonimizadas
    df_pairs.to_csv(TABLES_DIR / "piloto_relacional_pares_cenabast.csv", index=False)
    df_lose.to_csv(TABLES_DIR / "piloto_relacional_perdedores_cenabast.csv", index=False)

    print(f"\n=== 1. TOP 10 PARES RELACIONALES (100% ANONIMIZADO, total pares >=5 items = {len(df_pairs)}) ===")
    cols_p = [
        "rank_relacional", "prov_a", "prov_b", "n_items_compartidos",
        "jaccard_lics", "victorias_a", "victorias_b", "dominancia_par",
        "equilibrio_reparto", "prop_margen_peq_25pct", "pval_dominancia", "score_relacional",
    ]
    print(df_pairs[cols_p].head(10).to_string(index=False))

    print(f"\n=== 2. TOP 10 PARES PERDEDOR SISTEMATICO (100% ANONIMIZADO, total = {len(df_lose)}) ===")
    if not df_lose.empty:
        print(df_lose.head(10).to_string(index=False))

    # ------------------------------------------------------------------
    # 3) EVALUACION CIEGA CONTRA LABORATORIOS PUBLICOS SANCIONADOS (SOLO LECTURA)
    # ------------------------------------------------------------------
    pmap = pd.read_parquet(PRIV_MAP)
    pmap["nom_up"] = pmap["nombre_proveedor_raw"].fillna("").str.upper()

    lab_groups = {}
    for lab in ("SANDERSON", "FRESENIUS", "BIOSANO", "BAXTER"):
        hmacs = set(pmap.loc[pmap["nom_up"].str.contains(lab, regex=False), "prov_hmac"])
        for h in hmacs:
            lab_groups[h] = lab

    print("\n=== 3. VALIDACION CIEGA: DONDE SALEN LOS PARES DE LABORATORIOS SANCIONADOS? ===")
    sanc_rows = []
    for _, r in df_pairs.iterrows():
        la = lab_groups.get(r["prov_a"])
        lb = lab_groups.get(r["prov_b"])
        if la and lb and la != lb:
            sanc_rows.append({
                "par_publico": f"{la} <-> {lb}",
                "rank": int(r["rank_relacional"]),
                "de_total": len(df_pairs),
                "percentil": float(r["percentil_relacional"]),
                "n_items": int(r["n_items_compartidos"]),
                "jaccard_lics": float(r["jaccard_lics"]),
                "win_a_vs_b": f"{int(r['victorias_a'])} vs {int(r['victorias_b'])}",
                "dom_par": float(r["dominancia_par"]),
                "dom_nula": float(r["dom_nula_media"]),
                "pval_dom": float(r["pval_dominancia"]),
                "eq_rep": float(r["equilibrio_reparto"]),
                "espec_prod": float(r["espec_productos"]),
                "pval_esp": float(r["pval_espec_prod"]),
                "marg_peq": float(r["prop_margen_peq_25pct"]),
                "score": round(float(r["score_relacional"]), 4),
            })

    df_sanc = pd.DataFrame(sanc_rows)
    if df_sanc.empty:
        print("  Ningun par entre laboratorios sancionados alcanzo >= 5 items compartidos en Cenabast 2011-2015.")
    else:
        print(df_sanc.to_string(index=False))

    # Tambien verificar en perdedores sistematicos
    if not df_lose.empty:
        sanc_lose = []
        for _, r in df_lose.iterrows():
            la = lab_groups.get(r["prov_perdedor"])
            lb = lab_groups.get(r["prov_ganador"])
            if la and lb and la != lb:
                sanc_lose.append({
                    "perdedor -> ganador": f"{la} -> {lb}",
                    "rank_comparsa": int(r["rank_comparsa"]),
                    "de_total": len(df_lose),
                    "derrotas": int(r["derrotas_ante_rival"]),
                    "tasa_vic_perd": float(r["tasa_victoria_perdedor"]),
                    "marg_med": float(r["margen_mediano"]),
                    "marg_iqr": float(r["margen_iqr"]),
                    "prop_0_25pct": float(r["prop_margen_0_25pct"]),
                })
        print("\nPares sancionados en ranking de Perdedor Sistematico:")
        if sanc_lose:
            print(pd.DataFrame(sanc_lose).to_string(index=False))
        else:
            print("  Ninguno alcanzo >= 5 derrotas directas frente al mismo rival sancionado.")

    # ------------------------------------------------------------------
    # FIGURA 8: Mapa relacional de pares en Cenabast (2011-2015)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)

    is_sanc = df_pairs.apply(
        lambda r: (r["prov_a"] in lab_groups) and (r["prov_b"] in lab_groups) and (lab_groups[r["prov_a"]] != lab_groups[r["prov_b"]]),
        axis=1,
    )

    # Panel (a): Jaccard licitaciones vs Dominancia del par (tamano = n_items)
    ax = axes[0]
    other = df_pairs[~is_sanc]
    sanc_p = df_pairs[is_sanc]
    ax.scatter(other["jaccard_lics"], other["dominancia_par"],
               s=other["n_items_compartidos"] * 5 + 15, alpha=0.55, color="#7f7f7f",
               label=f"Otros pares Cenabast (n={len(other)})")
    if not sanc_p.empty:
        ax.scatter(sanc_p["jaccard_lics"], sanc_p["dominancia_par"],
                   s=sanc_p["n_items_compartidos"] * 6 + 40, alpha=0.95, color="#d62728",
                   edgecolor="black", linewidth=0.8, zorder=5,
                   label=f"Pares casos sancionados TDLC (n={len(sanc_p)})")
        for _, r in sanc_p.iterrows():
            lbl = f"{lab_groups[r['prov_a']][:4]}-{lab_groups[r['prov_b']][:4]} (#{int(r['rank_relacional'])})"
            ax.annotate(lbl, (r["jaccard_lics"], r["dominancia_par"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=8, fontweight="bold", color="#b2182b")
    ax.set_xlabel("Co-participacion (Jaccard de licitaciones compartidas)")
    ax.set_ylabel("Dominancia del par (fraccion ganada por A o B)")
    ax.set_title("(a) Pares en Cenabast 2011-2015: Co-participacion vs. Dominancia")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel (b): Distribucion del score relacional y posicion de los pares sancionados
    ax = axes[1]
    ax.hist(other["score_relacional"], bins=20, color="#4c72b0", alpha=0.7, label="Otros pares (n=" + str(len(other)) + ")")
    if not sanc_p.empty:
        for idx_s, (_, r) in enumerate(sanc_p.iterrows()):
            lbl = f"{lab_groups[r['prov_a']][:4]}-{lab_groups[r['prov_b']][:4]} (rank {int(r['rank_relacional'])}/{len(df_pairs)})"
            ax.axvline(r["score_relacional"], color="#d62728", linestyle="--" if idx_s % 2 else "-",
                       linewidth=2.0, label=lbl)
    ax.set_xlabel("Score relacional compuesto (fijado a priori, 0 a 1)")
    ax.set_ylabel("Cantidad de pares de proveedores")
    ax.set_title("(b) Posicion ciega de pares sancionados en el ranking relacional")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig8 = FIGURES_DIR / "fig8_piloto_relacional_cenabast.png"
    plt.savefig(fig8, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigura 8 guardada en: {fig8.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
