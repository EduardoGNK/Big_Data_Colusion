# Nuevos hallazgos y recomendaciones (validación externa, parte 3)

No se modificó `fase3b` ni se subió nada a `nacho`. Todo lo anterior se conserva. Mi entorno **no puede acceder** a ChileCompra, TDLC, Mendeley ni Zenodo (bloqueados), así que no pude recuperar ofertas históricas ni buscar datasets nuevos; eso queda indicado como pendiente.

## 1. Fuga residual entre coaliciones que comparten empresas (punto 6)
- En Japón, el **100 %** de las filas de prueba comparte al menos una empresa con entrenamiento/calibración al particionar por la empresa de menor id. En Suiza también (100 % de las filas con tripleta; solo el 48 % de las filas trae tripleta, el resto trae un identificador numérico).
- **Una partición sin empresas compartidas no es viable:** en Japón (unas 60 empresas muy conectadas) deja solo unas 150–180 filas de entrenamiento y 20–50 de prueba, y en Suiza casi nada. Por eso la evaluación anterior con partición **sí tenía fuga residual** (los detectores no usan etiquetas, pero la calibración sí).
- **Solución:** repetí todo **sin partición ni calibración con etiquetas**: hiperparámetros fijos a priori, detectores ajustados sin etiquetas y etiquetas solo para medir, con IC95 % por bootstrap de conglomerados (5 semillas de Isolation Forest, 300 remuestreos). Así no hay fuga posible. Las conclusiones no cambian.

### Resultados sin partición
**Japón (prevalencia 10 %, 50 conglomerados de empresa)**
| Método | ROC-AUC [IC95%] | PR-AUC [IC95%] | Precisión@5% [IC95%] |
|---|---|---|---|
| Regla: CV bajo | 0.86 [0.78, 0.91] | 0.40 [0.28, 0.49] | 0.46 [0.32, 0.58] |
| Regla: spread bajo (Diffperc) | 0.69 [0.64, 0.74] | 0.15 [0.11, 0.19] | 0.00 [0.00, 0.03] |
| Regla: RDnorm alto | 0.59 [0.52, 0.67] | 0.12 [0.07, 0.18] | 0.01 [0.00, 0.05] |
| Regla: CV bajo + spread bajo | 0.83 [0.76, 0.88] | 0.29 [0.20, 0.37] | 0.29 [0.18, 0.40] |
| Regla: CV bajo + RDnorm alto | 0.81 [0.76, 0.85] | 0.24 [0.17, 0.34] | 0.18 [0.10, 0.26] |
| SVM bilateral (original repo) | 0.37 [0.31, 0.44] | 0.09 [0.06, 0.14] | 0.08 [0.02, 0.21] |
| SVM orientado (gamma x0,1) | 0.85 [0.78, 0.89] | 0.33 [0.23, 0.41] | 0.36 [0.24, 0.49] |
| IF bilateral | 0.43 [0.36, 0.52] | 0.09 [0.06, 0.15] | 0.09 [0.03, 0.21] |
| IF orientado | 0.79 [0.72, 0.84] | 0.22 [0.16, 0.28] | 0.22 [0.08, 0.32] |
| Ensamble orientado (interseccion) | 0.84 [0.76, 0.88] | 0.30 [0.22, 0.37] | 0.34 [0.23, 0.47] |
| Ensamble bilateral (interseccion) | 0.60 [0.55, 0.66] | 0.13 [0.09, 0.20] | 0.09 [0.03, 0.22] |

**Italia (prevalencia 7 %, ≈8 carteles)**
| Método | ROC-AUC [IC95%] | PR-AUC [IC95%] | Precisión@5% [IC95%] |
|---|---|---|---|
| Regla: CV bajo | 0.86 [0.68, 0.92] | 0.52 [0.23, 0.67] | 0.64 [0.09, 0.80] |
| Regla: spread bajo (Diffperc) | 0.85 [0.70, 0.91] | 0.36 [0.12, 0.52] | 0.42 [0.08, 0.58] |
| Regla: RDnorm alto | 0.45 [0.41, 0.48] | 0.06 [0.01, 0.13] | 0.04 [0.00, 0.10] |
| Regla: CV bajo + spread bajo | 0.86 [0.69, 0.93] | 0.50 [0.22, 0.65] | 0.60 [0.09, 0.79] |
| Regla: CV bajo + RDnorm alto | 0.74 [0.60, 0.77] | 0.16 [0.02, 0.29] | 0.13 [0.02, 0.24] |
| SVM bilateral (original repo) | 0.48 [0.42, 0.62] | 0.07 [0.01, 0.14] | 0.12 [0.01, 0.23] |
| SVM orientado (gamma x0,1) | 0.86 [0.70, 0.91] | 0.46 [0.18, 0.61] | 0.55 [0.09, 0.74] |
| IF bilateral | 0.80 [0.69, 0.85] | 0.28 [0.10, 0.41] | 0.30 [0.07, 0.49] |
| IF orientado | 0.85 [0.69, 0.90] | 0.40 [0.15, 0.54] | 0.46 [0.09, 0.62] |
| Ensamble orientado (interseccion) | 0.85 [0.69, 0.91] | 0.43 [0.17, 0.58] | 0.51 [0.09, 0.69] |
| Ensamble bilateral (interseccion) | 0.80 [0.70, 0.85] | 0.29 [0.11, 0.42] | 0.32 [0.07, 0.51] |

**Suiza (prevalencia 58 %; solo sensibilidad)**
| Método | ROC-AUC [IC95%] | PR-AUC [IC95%] | Precisión@5% [IC95%] |
|---|---|---|---|
| Regla: CV bajo | 0.91 [0.87, 0.94] | 0.92 [0.88, 0.95] | 1.00 [0.97, 1.00] |
| Regla: spread bajo (Diffperc) | 0.79 [0.75, 0.82] | 0.82 [0.76, 0.86] | 0.95 [0.85, 0.99] |
| Regla: RDnorm alto | 0.69 [0.63, 0.73] | 0.73 [0.68, 0.78] | 0.84 [0.77, 0.92] |
| Regla: CV bajo + spread bajo | 0.88 [0.84, 0.91] | 0.90 [0.86, 0.93] | 0.99 [0.95, 1.00] |
| Regla: CV bajo + RDnorm alto | 0.86 [0.81, 0.90] | 0.89 [0.84, 0.92] | 0.97 [0.93, 1.00] |
| SVM bilateral (original repo) | 0.37 [0.33, 0.42] | 0.48 [0.46, 0.52] | 0.34 [0.21, 0.45] |
| SVM orientado (gamma x0,1) | 0.84 [0.79, 0.87] | 0.85 [0.80, 0.88] | 0.99 [0.92, 1.00] |
| IF bilateral | 0.36 [0.31, 0.38] | 0.49 [0.47, 0.52] | 0.44 [0.25, 0.56] |
| IF orientado | 0.83 [0.79, 0.87] | 0.85 [0.79, 0.89] | 0.97 [0.93, 1.00] |
| Ensamble orientado (interseccion) | 0.84 [0.79, 0.87] | 0.85 [0.80, 0.89] | 0.96 [0.91, 1.00] |
| Ensamble bilateral (interseccion) | 0.45 [0.42, 0.48] | 0.54 [0.51, 0.56] | 0.45 [0.26, 0.59] |

Archivos: `nosplit_*.csv` (todas las reglas, incluido RD1, RDalter, RDnorm bajo/alto).

### Qué dicen
- **"CV bajo" iguala o supera a los modelos orientados** en los tres países. Orientar sigue siendo imprescindible: sin orientar, el SVM del repo queda en 0,37–0,48 y la intersección bilateral en 0,45–0,80.
- **Relative Distance no ayuda como regla:** AUC 0,41–0,69 y con dirección inconsistente entre países (alto ayuda en Suiza, 0,69, y poco en Japón, 0,59; en Italia queda en 0,45–0,55). Combinada con CV empeora el resultado (ej. Japón 0,73–0,81 frente a 0,86 de CV solo).
- **Spread (Diffperc):** el spread *bajo* se asocia a cartel (0,69–0,85); combinarlo con CV bajo no mejora a CV solo.
- **Ensamble:** no supera al mejor detector orientado.

## 2. Indicadores de Fazekas, uno a uno (punto 7)
AUC dentro de cada país (ponderado) con IC95 % por bootstrap de carteles (73 conglomerados). Solo 6 de 23 indicadores tienen IC que excluye 0,5, y todos son débiles (≤0,66):

| Indicador | AUC intra-país [IC95 %] |
|---|---|
| `buyer_avg_bidder_yearly` | 0.66 [0.53, 0.73] |
| `benfords_market_yearly_avg` | 0.66 [0.53, 0.74] |
| `lot_bidscount_avg` | 0.62 [0.53, 0.75] |
| `bid_issubcontracted_avg` | 0.62 [0.53, 0.69] |
| `MAD_market` | 0.59 [0.51, 0.65] |
| `lot_bidscount` | 0.57 [0.54, 0.62] |

Los indicadores de comportamiento histórico del comprador/proveedor (`buyer_avg_bidder_yearly`) y de número de oferentes (`lot_bidscount`) aportan algo; los de precio relativo (`relative_value`) y de licitación única (`singleb_avg`) no. **No se descarta el dataset**, pero sus indicadores son señales débiles y el dataset no trae precios de ofertas. Archivo: `fazekas_indicadores_individuales.csv`.
Limitación: las etiquetas vinculan contratos con empresas y períodos de cartel, no con manipulación individual.

## 3. Evidencia chilena que **ya existe en el repo de Eduardo** (puntos 2, 5 y 9)
Revisé el repo y las figuras; no corrí su código (los datos no están en el repo).
- **Casos de suero (TDLC 172/2020):** `auditoria_caso_suero_raw_y_ausencia.py` y `auditoria_bug_multiline_csv.py` ya buscan `621-163-LP12` y `4309-190-LP12` en los ZIP crudos de 2012 y verifican la fila de Sanderson en `621-163-LP12`. **Los resultados impresos no están guardados en el repo**: hay que ejecutarlos en el PC de Eduardo y guardar la salida.
- **Cenabast 2011–2013 (≥2 laboratorios sancionados, n=76):** en la figura 7 los puntos caen sobre todo en la zona de **CV de perdedoras bajo** (z entre −1 y 0) y spread algo bajo. Coincide con los datasets internacionales. Los modelos bilaterales los ubican en una mediana de percentil ≈0,63 (IF) y ≈0,73 (SVM) y solo unos pocos superan el umbral del 5 % superior (la tabla `validacion_cenabast_historica.csv` muestra 0–1 alertas al 2 % en los casos de Cenabast 2011–13).
- **Piloto relacional (figura 8, pre-registrado, a ciegas):** de 4 pares de laboratorios sancionados entre 521 pares de Cenabast, Biosano–Sanderson queda **#2**, Fresenius–Biosano **#17**, Baxter–Sanderson **#124** y Fresenius–Sanderson **#350**. Es la evidencia chilena más prometedora y apoya incorporar indicadores de co-participación y dominancia.
- **Cenabast frente a municipal:** el ETL del repo filtra por rubro (ONU 51 y 42) en **todo ChileCompra 2011–2015** y marca Cenabast con la bandera `es_cenabast`. **No hay marca municipal**: la columna `sector` solo existe en archivos recientes (no en 2012). Para el universo municipal 2011–2015 habría que filtrar por `nombre_organismo` (por ejemplo, "MUNICIPALIDAD") y validar el filtro, o usar años recientes donde `sector` existe. No pude comprobar cuántas licitaciones quedarían.

## 4. Scripts nuevos (no integrados al repo; probados solo con datos de juguete)
En `chile_para_eduardo/`:
1. **`fase2b_indicadores_adicionales_pyspark.py`** — calcula por ítem `cv_total`, `rd` (Relative Distance), `cv_restantes`, `spread` y `cv_perdedoras` con la **misma deduplicación y el mismo filtro que Fase 2**. Verificado con un ejemplo de juguete (100, 108, 119, 131 → spread 0,08; CV total 0,1177; CV perdedoras 0,0964; RD 0,695, que coinciden con el cálculo manual).
2. **`fase4b_reglas_vs_modelos_cenabast.py`** — con los scores ya calculados en Fase 3, compara reglas simples, SVM, IF y ensamble (bilateral y orientado) contra los ítems de Cenabast 2011–13 ganados por laboratorios sancionados, en tres comparaciones (resto de Cenabast, Cenabast 2014–15, resto de ONU 51), con IC por conglomerado. Se probó con `--demo` (datos aleatorios): da AUC ≈0,5, como corresponde. Las etiquetas son **débiles** (ganar un ítem un laboratorio sancionado no prueba que el ítem fuera manipulado).

Orden en el PC de Eduardo: Fase 2b → (Fase 3 ya hecha) → Fase 4b; guardar la salida de las auditorías del suero.

## 5. Pendientes que no pude hacer
- Recuperar/leer las ofertas de `621-163-LP12` y `4309-190-LP12` (requiere los ZIP de Eduardo).
- Buscar datasets internacionales **con precios por oferente**: sin acceso web. A verificar a mano: el registro de Zenodo 17595875 (¿trae precios y ofertas perdedoras?) y los datos de replicación de Conley y Decarolis (2016); no verifiqué su contenido.
- Comparar CV total y CV de perdedoras **en Chile**, y evaluar Relative Distance en datos chilenos: listo el código, falta ejecutarlo.

## 6. Recomendaciones
1. Presentar **"CV bajo" como línea base** y los modelos orientados como alternativa que debe superarla.
2. Ejecutar Fase 2b y 4b en el PC de Eduardo: es la prueba que falta con datos chilenos.
3. Reforzar los indicadores **relacionales** (co-participación, dominancia) ya prometedores, en vez de seguir afinando SVM e IF con las mismas dos variables.
4. Definir el filtro municipal y verificar su cobertura antes de afirmar nada sobre municipales.
