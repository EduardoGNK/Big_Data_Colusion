# Diagnóstico y experimentos – Detección de colusión (Big_Data_Colusion)

**Alcance de lo que se pudo hacer:** revisé el repo de Eduardo (código y tablas de `results/`) y corrí experimentos nuevos sobre **licitaciones simuladas**. No pude descargar los datos de ChileCompra ni el dataset de Mendeley (dominios bloqueados en mi entorno). Por eso **ningún resultado de abajo mide precisión real en Chile**; solo compara metodologías en condiciones controladas.

## 1. Diagnóstico del repo (tabla pedida en la sección 15 del prompt)

| Propuesta | Estado actual | Evidencia en el repo | Viabilidad | Prioridad | Siguiente paso |
|---|---|---|---|---|---|
| Spread + CV perdedoras | Hecho | `fase2_paso1_senales_pyspark.py` (5 pruebas unitarias a mano) | – | – | Mantener como línea base E1 |
| Estandarización por mercado | Hecho | Mercado Nivel 1 (ONU+unidad+estrato) y fallback Nivel 2; escala robusta mediana/IQR | – | – | Mantener (en simulación es la mejora más grande) |
| One-Class SVM + Isolation Forest | Hecho | `fase3_modelamiento_comparacion.py`; SVM con `nu=0.02, gamma='scale'` | – | Alta | **Afinar gamma del SVM** (ver sección 2) |
| Comparación entre modelos | Hecho | Jaccard 0,25–0,33; Spearman 0,17–0,38 (`tabla3_comparacion_modelos.csv`) | – | – | – |
| Estabilidad de semillas / sensibilidad | Hecho | `estabilidad_semillas_fase3.csv`, `validacion_sensibilidad_fase4.csv` | – | – | – |
| Inyección sintética | Hecho, con problema | IF AUROC 0,95 pero **recall@1% = 0**; SVM AUROC 0,56 en S1 | – | Alta | Rehacer inyectando sobre ofertas crudas, no sobre z-scores extremos |
| Caso Cenabast / revisión de muestra | Hecho (piloto) | `validacion_cenabast_*.csv`, `muestra_revision_estructurada_36.csv` | – | – | – |
| CV de todas las ofertas, Relative Distance | **Falta** | No están en `FEATURES` (solo 3 variables) | Alta: se calcula con las ofertas que ya tienen | Alta | Agregar al paso 1 de Fase 2 |
| Asimetría, curtosis | Falta | – | Alta | Baja (en simulación no aportó) | Probar solo si hay tiempo |
| Ofertas idénticas, precio vs presupuesto | Falta | – | Media: el presupuesto puede no venir en los datos | Media | Revisar columnas disponibles |
| Indicadores de proveedores (rotación, HHI, co-participación) | Falta | HMAC del RUT ya existe en el ETL | Media-alta | Media | E4, requiere join por proveedor |
| Baja participación (≤2 ofertas) | **Excluida** | El filtro exige ≥3 oferentes | Alta | Alta para municipales | Ruta complementaria por comportamiento |
| Validación con datasets internacionales (Mendeley) | Falta | – | No pude acceder; hay que bajarlo | Alta (mayor credibilidad) | Descargarlo localmente y subirlo |
| Foco municipal | **Falta** | El repo filtra ONU 51 y 42 (medicamentos/insumos médicos) | Alta, es cambiar el filtro | **Máxima** | Alinear con el informe (ver sección 4) |
| Reproducibilidad | Parcial | Sin README ni `requirements.txt` | Alta | Media | Agregarlos |

## 2. Experimentos en datos simulados

**Diseño:** 8.000 licitaciones por corrida, 40 mercados con dispersión y número de oferentes distintos, 3 % colusivas, 3 semillas. Tres tipos de colusión: *cover bidding* (ganador más barato y perdedoras en grupo apretado), *tácito* (todas las ofertas casi iguales) y *mixto*. Tres intensidades (0,4 / 0,7 / 1,0). Presupuesto de alertas: 3 % (igual a la prevalencia). Los modelos se entrenan **sin etiquetas**; estas se usan solo para evaluar.

### Resultados (ROC-AUC promedio)

| Experimento | IF | SVM por defecto | SVM gamma×0,1 |
|---|---|---|---|
| E1 spread+CV perd. (sin segmentar, como el repo hoy) | 0,77 / 0,64 / 0,71 | 0,27 / 0,41 / 0,33 | – |
| E1 segmentado por mercado | 0,90 / 0,78 / 0,84 | 0,32 / 0,42 / 0,40 | 0,79 (prom.) |
| E2 + CV total + Relative Distance | 0,90 / 0,80 / 0,85 | 0,36 / 0,43 / 0,39 | **0,86** (prom.) |
| E3 + log n oferentes | 0,89 / 0,79 / 0,84 | 0,33 / 0,38 / 0,37 | 0,82 (prom.) |
| E3b + asimetría y curtosis | 0,88 / 0,76 / 0,82 | 0,62 / 0,55 / 0,60 | 0,81 (prom.) |

(Cada celda IF y SVM por defecto: cover / tácito / mixto. Las columnas de SVM afinado son promedio de los tres escenarios.)

### Hallazgos
1. **El One-Class SVM con `gamma='scale'` está mal calibrado.** En muchos casos queda *bajo 0,5* de AUC, o sea ordena las colusiones como más normales que el resto. Con gamma 10 veces más chico y `nu` 0,03–0,10 sube a 0,83–0,91 y alcanza a Isolation Forest (`tune_ocsvm.csv`). Coincide con la debilidad que ya muestra el repo (SVM AUROC 0,56 en su escenario S1).
2. **Segmentar por mercado es la mejora más grande.** IF pasa de 0,77 a 0,90 en cover bidding solo por estandarizar dentro del mercado. Esto respalda lo que ya hace Eduardo.
3. **CV total + Relative Distance aporta poco sobre E1 segmentado con IF** (≈ +0,00 a +0,02), pero **sí ayuda al SVM afinado** (0,79 → 0,86). Vale la pena incluirlas.
4. **El número de oferentes, la asimetría y la curtosis no mejoraron** (empeoran levemente). No las incorporaría permanentemente, como pedía el prompt.
5. **Alerta fuerte (intersección):** con E2 la precisión es ≈ 0,20 y la unión recupera ≈ 0,26 de las colusiones. Es unas 7 veces la tasa base (3 %), pero 4 de cada 5 alertas fuertes siguen siendo falsos positivos en este escenario. Hay que presentarlas como prioridad de revisión, nunca como prueba.
6. **Una regla simple es competitiva:** "CV de perdedoras bajo" tiene AUC 0,85 y precisión 0,26, casi igual que los modelos. Hay que incluirla siempre como línea base; si los modelos no la superan en datos reales, no justifican su complejidad.
7. **Un spread alto solo (RD alto) no detecta nada** (AUC 0,34–0,52). Consistente con la literatura: en cover bidding el spread es alto y la dispersión de perdedoras baja, así que el spread bajo no es la señal principal.
8. **La sensibilidad a la intensidad es fuerte:** con intensidad 0,4 el AUC cae a ≈ 0,73. Las colusiones sutiles son difíciles de detectar con estos indicadores.

### Limitaciones
- La simulación la diseñamos nosotros: los patrones colusivos están hechos a medida de los indicadores, y las conclusiones pueden no trasladarse a datos reales.
- La muestra es de 8.000 licitaciones y 3 semillas; los promedios tienen varianza que no reporté por celda.
- No se probaron los indicadores de proveedor (E4/E5) ni la ruta de baja participación.

## 3. Orden recomendado
1. Alinear el repo con el alcance municipal (cambiar filtro y re-ejecutar Fases 1–3).
2. Afinar el SVM (`gamma` ≈ 0,1 × scale, `nu` 0,03–0,10) y volver a medir Jaccard y estabilidad.
3. Agregar CV total y Relative Distance (E2) y la regla simple como línea base.
4. Descargar localmente el dataset de Mendeley y evaluar sin etiquetas, usándolas solo al final.
5. Rehacer la inyección sintética sobre ofertas crudas.
6. Ruta complementaria para licitaciones con ≤2 ofertas, con historial de proveedores.
7. README, `requirements.txt` y un solo script de ejecución.

## 4. Discrepancias a resolver con el equipo
- **El repo es de medicamentos/insumos médicos (ONU 51 y 42, Cenabast); el informe y el ppt dicen municipales.** Hay que decidir y unificar antes de presentar.
- El texto de ChatGPT dice que los datos masivos con ofertas cubren desde 2015, pero el repo usa 2011–2015 y `fase0_factibilidad.md` verificó `lic-da` desde 2007. Hay que confirmar cuál es correcta.
- Los casos chilenos que ChatGPT encontró no son colusión acreditada entre oferentes: San Bernardo (acuerdo extrajudicial de taxis colectivos), Curicó (bases restrictivas del municipio) y asfalto (absuelto, comprador MOP, no municipal). Sirven como contexto, **no como etiquetas positivas**. Su informe no verificó enlaces ni códigos de licitación; hay que abrirlos antes de citarlos.
- Las cifras del prompt (65 % de 1.084 licitaciones con ≤2 ofertas, códigos de Maipú-SMAPA) no las verifiqué.

## Archivos
- `sim_experimentos.py`, `sim_tuned.py`: simulación y experimentos E1–E3 (SVM por defecto y afinado).
- `tune.py`: barrido de gamma y nu del SVM.
- `full.csv`, `tuned.csv`, `tune_ocsvm.csv`: resultados crudos.
