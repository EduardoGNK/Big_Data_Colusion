# Big Data Colusión — priorización no supervisada de licitaciones (ChileCompra)

Pipeline en PySpark + scikit-learn para priorizar licitaciones con señales atípicas de posible colusión.
Las alertas son señales de prioridad para revisión, **no prueba de colusión**.

## Método
- Señales por ítem: *spread* = (b2−b1)/b1 y coeficiente de variación (CV) de las ofertas perdedoras, estandarizadas dentro de cada mercado comparable.
- Detectores no supervisados: One-Class SVM e Isolation Forest. "Alerta fuerte" = ambos coinciden.
- Validación sin etiquetas: sensibilidad, estabilidad entre semillas, inyección sintética, casos públicos de Cenabast y revisión de muestra.

## Estructura
| Carpeta | Contenido |
|---|---|
| `docs/` | Reporte de factibilidad (Fase 0) |
| `src/spark_etl/` | Fase 1: descarga y ETL en PySpark |
| `src/spark_features/` | Fase 2: señales y mercados |
| `src/modeling/` | Fase 3: comparación de modelos (+ `fase3b_*`: calibración del SVM y línea base) |
| `src/validation/` | Fase 4: validación |
| `src/benchmarks/` | Fase 5: escalabilidad |
| `results/` | Tablas, figuras y benchmarks |
| `mejoras_colusion/` | Diagnóstico y experimentos con datos simulados |

## Orden de ejecución
Fase 0 (pasos 1–6) → Fase 1 (pasos 1–4) → Fase 2 → Fase 2b → Fase 3 → Fase 3b → Fase 3c → Fase 4 → Fase 4b → Fase 5.

- `fase2b` (PySpark): CV total y Relative Distance por ítem.
- `fase3c`: metodología mejorada (alertas orientadas al lado CV bajo, SVM calibrado, regla simple como línea base). Conserva Fase 3 intacta.
- `fase4b`: compara reglas simples, SVM, IF y ensamble contra los casos de Cenabast (etiquetas débiles).
Los datos se descargan de `https://transparenciachc.blob.core.windows.net/lic-da/[año]-[mes].zip`.

## Alcance actual
El repo filtra medicamentos e insumos médicos (ONU 51 y 42). El proyecto objetivo son licitaciones municipales: pendiente cambiar el filtro del ETL y re-ejecutar.

## Mejoras propuestas (ver `mejoras_colusion/Diagnostico_y_experimentos.md`)
Resultados obtenidos con licitaciones **simuladas**, aún sin confirmar en datos reales:
1. Calibrar el SVM (gamma ≈ 0,1 × `scale`) — `src/modeling/fase3b_svm_gamma_y_baseline.py`.
2. Agregar CV de todas las ofertas y Relative Distance como señales.
3. Mantener la regla simple "CV de perdedoras bajo" como línea base.
4. Validar con el dataset académico de carteles (Mendeley x8jwmbcpgn).

## Requisitos
Python 3.11/3.12, Java 17, `pip install -r requirements.txt`.
