# Fase 0 — Reporte de Factibilidad

**Proyecto:** Priorización no supervisada de licitaciones de medicamentos e insumos médicos en ChileCompra (PySpark + scikit-learn)  
**Estado de Fase 0:** **COMPLETADA — VIABLE (D1, D2 y D3 aprobadas)**

---

## 1. Hardware y Entorno Verificados

| Parámetro | Valor real medido | Implicancia para Fase 1 |
|---|---|---|
| Sistema Operativo | Windows 11 (`10.0.22631`) | Usar `winutils` / configuración local estándar de PySpark en Windows. |
| CPU | 8 núcleos lógicos | `local[4]` o `local[6]` en Spark para dejar holgura al SO. |
| RAM | **15.93 GB total** (3.62 GB libres durante la prueba) | **Crítico:** mantener procesamiento por lotes mensuales y limitar `spark.driver.memory` (p. ej., 4g–6g) cerrando aplicaciones pesadas. |
| Disco (`H:`) | **327.14 GB libres** de 1.863 GB | Margen muy holgado para descargar y procesar una década completa de ChileCompra. |
| Python / Java actuales | Python `3.14.6` (`pandas 3.1.0`, `pyarrow 26.0.1`), Java `1.8.0_431` | Antes de Fase 1 conviene crear un entorno virtual con **Python 3.11/3.12 + Java 17** para compatibilidad estable con PySpark 3.5+. |

---

## 2. Fuentes de Datos Confirmadas y Pesos Medidos

### 2.1. Descarga masiva directa (`lic-da`)
* **Patrón oficial confirmado:** `https://transparenciachc.blob.core.windows.net/lic-da/[año]-[mes].zip` (mes sin cero inicial, ej. `2012-1.zip`, `2026-5.zip`).
* **Cobertura verificada por HTTP HEAD:** Todos los años probados de **2007 a 2016** (incluidos los 12 meses de 2012) y **2026-5** respondieron `200 OK`.
* **API OCDS:** Dio error SSL local (`CERTIFICATE_VERIFY_FAILED`); no es necesaria dado que `lic-da` cubre directamente desde 2007 con ofertas completas y sin límite de 1.000 registros.

### 2.2. Pesos reales medidos (`2026-5.zip`) y proyección de disco
* **Archivo:** `2026-5.zip` → interno `lic_2026-5.csv` (`cp1252`, separador `;`, **133.412 filas**, **110 columnas**).
* **Pesos:** ZIP = **14.63 MB** | CSV descomprimido = **253.38 MB** | Parquet Snappy = **16.93 MB** (compresión **14.96x**, conversión en 9.1 s).
* **Archivos 2012 (`2012-1.zip` a `2012-12.zip`):** 43.5 MB a 64.7 MB por mes comprimido (~658 MB el año completo en ZIP).
* **Proyección de disco (lotes mensuales borrando `data/tmp/` tras cada mes):** 36 meses ≈ 0.6–2.0 GB en Parquet; 10 años (120 meses) ≈ 2–7 GB en Parquet + ~4–6 GB en ZIP. Totalmente holgado frente a 327.14 GB libres.

### 2.3. Fuente de serie UF / IPC para CLP constantes
* **Fuente confirmada:** API pública `https://mindicador.cl/api/{uf|ipc}/{año}` (basada en series oficiales del Banco Central de Chile).
* **Verificación:** `mindicador.cl/api/uf/2024` devolvió 366 registros diarios (`OK`, ej. `38416.69`); `mindicador.cl/api/ipc/2024` devolvió 12 registros mensuales (`OK`).

---

## 3. Esquema Real Encontrado y Cambios Históricos (2012 vs. 2026)

### 3.1. Columnas clave confirmadas
| Rol en el pipeline | Columnas reales (`lic_2026-5.csv`) | Completitud (`2026-5`) | Notas técnicas |
|---|---|---|---|
| Licitación | `Codigo`, `CodigoExterno`, `Link` | 100.0% | `Link` abre directo la ficha pública en Mercado Público. |
| Ítem / lote | `Codigoitem`, `Correlativo` | 100.0% | Unidad de análisis base. |
| Producto / mercado | `CodigoProductoONU`, `Rubro1`, `Rubro2`, `Rubro3`, `Nombre producto genrico`, `Nombre linea Adquisicion`, `Descripcion linea Adquisicion`, `UnidadMedida`, `Cantidad` | 99.3%–100.0% | Los rubros ONU ya vienen integrados en el CSV (no requiere join externo). |
| Comprador | `CodigoOrganismo`, `NombreOrganismo`, `NombreUnidad`, `RegionUnidad`, `sector` (solo reciente) | 96.5%–100.0% | `sector` no existe en 2012. |
| Oferente (HMAC) | `CodigoProveedor`, `RutProveedor`, `NombreProveedor`, `RazonSocialProveedor` | 100.0% | Se aplicará `HMAC-SHA256` sobre `RutProveedor` normalizado con clave solo en `data/private_keys/`. |
| Monto ofertado | `MontoUnitarioOferta`, `Valor Total Ofertado`, `Cantidad Ofertada`, `Moneda de la Oferta` | 100.0% | **Riesgo detectado:** notación científica con coma decimal (ej. `1,5e+08`). Reemplazar `,` por `.` antes de castear a numérico. |
| Validez y adjudicación | `Estado`, `Estado Oferta` (`Aceptada`/`Rechazada`), `Oferta seleccionada`, `CantidadAdjudicada`, `MontoLineaAdjudica` | 100.0% | En `2026-5`: 80.9% de filas son `No Seleccionada` (ofertas perdedoras reales con monto poblado). |
| Evaluación | `CriteriosEvaluacion` | 92.2% (solo reciente) | No existe en 2012. |

### 3.2. Diferencias de esquema y dominio entre 2012 y 2026
* **Columnas:** `2012-1.zip` tiene **106 columnas**, `2026-5.zip` tiene **110 columnas**; **98 coinciden exactamente**.
* **Tildes eliminadas en 2026:** `Tipo de Adquisición` → `Tipo de Adquisicion`, `Moneda Adquisición` → `Moneda Adquisicion`, `Nombre producto genérico` → `Nombre producto genrico`, `Nombre línea Adquisición` → `Nombre linea Adquisicion`, `Descripción línea Adquisición` → `Descripcion linea Adquisicion`.
* **Columnas solo en 2012:** `ValorTiempoRenovacion`, `UnidadMedida.1`, `Estado final Oferta`.
* **Columnas solo en 2026:** `sector`, `CriteriosEvaluacion` y 5 campos de criterios ambientales/sociales.
* **Cambio de valores en `Oferta seleccionada`:** En 2026 usa `Seleccionada` / `No Seleccionada`; en 2012 aparece también el valor **`Perdedora`** (ej. ítem desierto `27001187` en `621-17-LP12`). En Fase 1 se normalizarán `{"no seleccionada", "perdedora"}` como no seleccionadas.

---

## 4. Códigos ONU Confirmados y Embudo de Volumen

### 4.1. Prefijos ONU verificados en `2026-5`
* **`51`** → `MEDICAMENTOS Y PRODUCTOS FARMACÉUTICOS` (10.082 filas en `2026-5`).
* **`42`** → `EQUIPAMIENTO Y SUMINISTROS MÉDICOS` (32.000 filas en `2026-5`).
* *(Excluidos del foco principal: `41` Equipamiento para laboratorios y `85` Salud, servicios sanitarios y alimentación).*

### 4.2. Conteos de elegibilidad (≥ 3 oferentes válidos distintos, `Estado == Adjudicada`, `Estado Oferta == Aceptada`, `MontoUnitarioOferta > 0`)

| Universo | Periodo | Filas totales | Ítems únicos | Ítems ≥ 3 oferentes válidos | **Ítems ideales (1 ganadora y ≥ 2 perdedoras)** | Ítems > 1 ganadora y ≥ 2 perdedoras | Ítems con 0 seleccionadas |
|---|---|---:|---:|---:|---:|---:|---:|
| **ONU 51** (Medicamentos) | `2026-5` (1 mes) | 10.082 | 2.726 | 1.321 | **1.217** | 4 | 97 |
| **ONU 42** (Insumos Méd.) | `2026-5` (1 mes) | 32.000 | 8.259 | 3.836 | **3.449** | 145 | 223 |
| **Combinado 51 + 42** | `2026-5` (1 mes) | 42.082 | 10.985 | 5.157 | **4.666** | 149 | 320 |
| **ONU 51** (Medicamentos) | **2012 completo** | 1.356.581 | 203.433 | 161.687 | **138.340** | 1.572 | 21.200 |
| **ONU 42** (Insumos Méd.) | **2012 completo** | 1.803.506 | 303.115 | 210.687 | **188.499** | 2.324 | 19.200 |
| **Combinado 51 + 42** | **2012 completo** | **3.160.087** | **506.548** | **372.374** | **326.839** | **3.896** | **40.400** |

---

## 5. Resultados de Decisiones D1, D2 y D3 + Validación Manual

* **D1 (Cobertura y columna de monto por oferente): APROBADA.** Los archivos mensuales `lic-da` contienen todas las ofertas (ganadoras y perdedoras) a nivel de ítem desde 2007 hasta 2026, con `MontoUnitarioOferta` y `Valor Total Ofertado` 100% poblados.
* **D2 (Casos sancionados de Cenabast en 2012): APROBADA (con verificación de IDs exactos en sentencias TDLC/CS pendiente).**
  * Cenabast aparece en 2012 con **2.517 filas, 666 licitaciones y 899 ítems**.
  * **Baxter + Sanderson:** 6 ítems coincidentes en Cenabast 2012 (`621-17-LP12` en suero fisiológico `SODIO CLORURO 0.9%` 500 ml y 250 ml, `621-27-LP12`, `621-32-LP12`), todos con **3 a 4 oferentes válidos distintos**. Nota: los dos ítems de `621-17-LP12` donde ofertó Baxter quedaron sin adjudicatario (`Perdedora`), mientras otro ítem de suero (`27001199`) sí fue adjudicado con 4 oferentes (Sanderson, Fresenius Kabi, B.Braun, Biosano).
  * **Fresenius Kabi + Sanderson:** **57 ítems** coincidentes en Cenabast 2012 (ampollas/inyectables como Clindamicina, Fentanilo, Midazolam, Lidocaína, Furosemida, etc.), de los cuales **51 de 57 (89.5%) tienen ≥ 3 oferentes válidos distintos**.
* **D3 (Tamaño de muestra de medicamentos): AMPLIAMENTE APROBADA.** Solo 2012 supera los **326.839 ítems ideales** (`ONU 51 + 42`), más de 300 veces el umbral heurístico mínimo de 1.000 ítems.
* **Verificación manual de 10 ítems (`docs/tmp_paso6_muestra10.txt`):**
  * **10/10 fichas públicas** (5 de `2026-5` y 5 de `2012-1` incluyendo Cenabast) abrieron correctamente en `mercadopublico.cl` y coincidieron en ID de licitación, organismo, estado (`Adjudicada`), código ONU, descripción y cantidad solicitada.
  * *Nota menor pendiente:* confirmar dentro del popup *"Cuadro de ofertas"* de 1–2 fichas si `MontoUnitarioOferta` en `lic-da` corresponde sistemáticamente a valor neto o con IVA (no bloquea Fase 1).

---

## 6. Qué Cambia o se Ajusta en el Plan para Fase 1 y Fase 2

1. **Consolidación de ofertas alternativas por proveedor (nuevo requisito obligatorio):** En el Ítem 6 (`5599-9-LP12`), un mismo proveedor (`LABORATORIOS RECALCINE S.A` y `DyMPharma`) presentó múltiples filas para el mismo ítem. En Fase 1/2 se debe consolidar a **1 oferta por `(Codigoitem, RutProveedor)`** (conservando la oferta `Seleccionada` si ganó, o la oferta válida más baja si perdió) antes de calcular `spread` y `CV`.
2. **Adjudicación evaluada a nivel de ítem, no solo de licitación:** Una licitación `Adjudicada` puede contener ítems desiertos (todas sus ofertas marcadas `Perdedora`/`No Seleccionada` y `CantidadAdjudicada = 0`). El filtro principal exigirá `n_seleccionadas == 1` y `n_perdedoras >= 2` a nivel de `Codigoitem` (reportando aparte ítems con múltiples adjudicatarios).
3. **Normalización de esquema y valores entre años:** Unificar nombres de columnas eliminando tildes y espacios extra, normalizar `Oferta seleccionada` (`{"no seleccionada", "perdedora"}` → perdedora) y reemplazar `,` por `.` en montos antes de castear (por notación científica `1,5e+08`).
4. **Separación analítica `ONU 51` vs. `ONU 42`:** Dado que `ONU 42` incluye compras no hospitalarias (ej. Ítem 1: talleres sensoriales de un SLEP), conviene mantener `ONU 51` (medicamentos puros) y `ONU 42` (insumos médicos) claramente etiquetados para poder analizarlos juntos y por separado en la sensibilidad.
5. **Problema de escala resuelto con datos reales:** Con >300.000 ítems elegibles en un solo año de salud, no será necesario recurrir a datos sintéticos para estresar One-Class SVM en el benchmark de escalabilidad.
6. **Ambiente PySpark antes de Fase 1:** Preparar un entorno virtual con Python 3.11/3.12 + Java 17 para ejecutar PySpark sin incompatibilidades con Python 3.14.
