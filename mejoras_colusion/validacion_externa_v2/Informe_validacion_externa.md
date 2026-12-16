# Validación externa profundizada (Imhof–Wallimann + Fazekas)

**Resumen en una línea:** ningún detector (One-Class SVM, Isolation Forest o su combinación, bilateral u orientado) supera de forma consistente a la regla simple "CV bajo". Por eso **no se modificó `fase3b`**: se conserva la regla simple como alternativa/línea base.

## 1. Equivalencia de los indicadores

| Indicador del dataset | Definición (literatura Imhof/Wallimann) | Nuestro indicador | ¿Equivalente? |
|---|---|---|---|
| `Diffperc` | (b₂−b₁)/b₁ en % | spread = (b₂−b₁)/b₁ | **Sí, salvo ×100** (verificado: `Spread`×100 ≥ `Diffperc` en el 100 % de las filas, coherente con unidades en %) |
| `cvbid` | CV de **todas** las ofertas del proyecto (en %) | CV de las ofertas **perdedoras** | **No idéntico**: incluye la oferta ganadora. Es un proxy cercano, no la misma fórmula |
| `Spread` | (b_max−b_min)/b_min | no lo usamos | Es otro indicador (rango), no confundir con nuestro "spread" |
| `RD`, `RDnorm`, `RDalter` | distancias relativas | no en el modelo actual | – |

Limitaciones: (a) los datasets no traen ofertas, así que **no se pudo recalcular nada** y las definiciones se toman de la literatura y de pruebas de consistencia internas; (b) cada fila es una **coalición de 3 empresas**, y los indicadores son la **mediana entre sus proyectos** (`median3*`), no un valor por licitación.

## 2. Hallazgos sobre los datos
- **Fuga de información en Italia:** `idfirm_` vale 0 en todas las filas sin cartel y ≥1 en las colusivas. **Nunca se usó como variable**; solo para agrupar (8 carteles).
- Suiza y Japón: `idfirm_` es la tripleta de empresas; se agrupó por la empresa de menor id (50 grupos en Japón).
- Suiza tiene 58 % de coaliciones colusivas: no cumple el supuesto de anomalías raras. **Se reporta solo como sensibilidad.** Italia (≈7 %) y Japón (≈10 %) son las pruebas válidas.

## 3. Diseño
- Variables: `median3cvbid` y `median3Diffperc` (log). Estandarización solo con entrenamiento.
- Partición **por grupo** (cartel en Italia; empresa en Suiza/Japón): entrenamiento 50 %, calibración 20 %, prueba 30 %. Los detectores se ajustan **sin etiquetas**. La calibración usa etiquetas para elegir gamma/nu (grilla 4×3) y la dirección del spread (**es una calibración supervisada declarada**); la regla CV bajo **no** usa etiquetas.
- 10 semillas; **IC95 % por bootstrap por conglomerados** (100 remuestreos por semilla, agrupados). Presupuesto de alertas: 5 % del conjunto de prueba.
- "Orientado" = solo cuentan las anomalías del lado CV bajo.
- La intersección/unión se implementan con el mínimo/máximo del percentil de ambos detectores, para respetar el mismo presupuesto del 5 %.

## 4. Resultados

### Italia (prevalencia de prueba ≈ 6 %; solo ~8 carteles, por eso los IC son muy anchos)
| Método | ROC-AUC [IC95%] | PR-AUC [IC95%] | Precisión@5% | Recall@5% |
|---|---|---|---|---|
| R1 CV bajo | 0.82 [0.42, 0.99] | 0.47 [0.05, 0.80] | 0.47 | 0.42 |
| R2 spread (dir. calib.) | 0.73 [0.10, 0.99] | 0.29 [0.02, 0.70] | 0.29 | 0.30 |
| R3 CV bajo + spread | 0.77 [0.44, 1.00] | 0.40 [0.04, 0.79] | 0.38 | 0.35 |
| 2D SVM bilateral (original) | 0.46 [0.32, 0.69] | 0.11 [0.00, 0.36] | 0.16 | 0.12 |
| 2D SVM bilateral (calibrado) | 0.80 [0.65, 0.98] | 0.33 [0.05, 0.69] | 0.34 | 0.29 |
| 2D SVM orientado (calibrado) | 0.82 [0.47, 1.00] | 0.44 [0.06, 0.77] | 0.44 | 0.39 |
| 2D IF bilateral | 0.79 [0.54, 0.98] | 0.31 [0.05, 0.68] | 0.31 | 0.27 |
| 2D IF orientado | 0.81 [0.46, 0.99] | 0.39 [0.06, 0.74] | 0.39 | 0.35 |
| 2D Comb. orientada: promedio rangos | 0.82 [0.46, 1.00] | 0.42 [0.06, 0.76] | 0.42 | 0.38 |
| 2D Comb. orientada: interseccion (min) | 0.82 [0.46, 1.00] | 0.43 [0.06, 0.76] | 0.42 | 0.38 |
| 1D SVM orientado (calibrado) | 0.82 [0.47, 0.99] | 0.47 [0.06, 0.79] | 0.47 | 0.42 |
| 1D IF orientado | 0.82 [0.46, 0.99] | 0.46 [0.06, 0.79] | 0.47 | 0.42 |

### Japón (prevalencia ≈ 10 %)
| Método | ROC-AUC [IC95%] | PR-AUC [IC95%] | Precisión@5% | Recall@5% |
|---|---|---|---|---|
| R1 CV bajo | 0.87 [0.67, 0.97] | 0.40 [0.15, 0.67] | 0.46 | 0.25 |
| R2 spread (dir. calib.) | 0.66 [0.28, 0.81] | 0.14 [0.06, 0.23] | 0.00 | 0.00 |
| R3 CV bajo + spread | 0.82 [0.63, 0.96] | 0.28 [0.11, 0.52] | 0.27 | 0.15 |
| 2D SVM bilateral (original) | 0.34 [0.20, 0.48] | 0.09 [0.03, 0.21] | 0.07 | 0.04 |
| 2D SVM bilateral (calibrado) | 0.80 [0.71, 0.89] | 0.24 [0.09, 0.41] | 0.11 | 0.05 |
| 2D SVM orientado (calibrado) | 0.85 [0.69, 0.96] | 0.33 [0.14, 0.57] | 0.34 | 0.19 |
| 2D IF bilateral | 0.40 [0.24, 0.71] | 0.10 [0.03, 0.23] | 0.07 | 0.04 |
| 2D IF orientado | 0.79 [0.61, 0.90] | 0.22 [0.09, 0.38] | 0.18 | 0.10 |
| 2D Comb. orientada: promedio rangos | 0.83 [0.67, 0.94] | 0.29 [0.12, 0.50] | 0.31 | 0.17 |
| 2D Comb. orientada: interseccion (min) | 0.83 [0.67, 0.94] | 0.29 [0.12, 0.50] | 0.31 | 0.17 |
| 1D SVM orientado (calibrado) | 0.88 [0.71, 0.97] | 0.40 [0.15, 0.67] | 0.46 | 0.25 |
| 1D IF orientado | 0.83 [0.64, 0.96] | 0.34 [0.13, 0.60] | 0.44 | 0.24 |

### Suiza (prevalencia ≈ 59 %; solo sensibilidad)
| Método | ROC-AUC [IC95%] | PR-AUC [IC95%] | Precisión@5% | Recall@5% |
|---|---|---|---|---|
| R1 CV bajo | 0.91 [0.78, 0.96] | 0.92 [0.76, 0.97] | 1.00 | 0.09 |
| R2 spread (dir. calib.) | 0.78 [0.63, 0.86] | 0.81 [0.60, 0.90] | 0.92 | 0.08 |
| R3 CV bajo + spread | 0.87 [0.72, 0.94] | 0.90 [0.71, 0.96] | 0.98 | 0.08 |
| 2D SVM bilateral (original) | 0.37 [0.28, 0.48] | 0.50 [0.45, 0.56] | 0.28 | 0.02 |
| 2D SVM bilateral (calibrado) | 0.67 [0.55, 0.75] | 0.69 [0.58, 0.78] | 0.62 | 0.05 |
| 2D SVM orientado (calibrado) | 0.83 [0.68, 0.90] | 0.85 [0.66, 0.92] | 0.97 | 0.08 |
| 2D IF bilateral | 0.35 [0.21, 0.43] | 0.50 [0.40, 0.57] | 0.40 | 0.03 |
| 2D IF orientado | 0.83 [0.67, 0.90] | 0.85 [0.64, 0.92] | 0.98 | 0.08 |
| 2D Comb. orientada: promedio rangos | 0.83 [0.67, 0.90] | 0.85 [0.64, 0.92] | 0.97 | 0.08 |
| 2D Comb. orientada: interseccion (min) | 0.83 [0.68, 0.90] | 0.85 [0.65, 0.92] | 0.96 | 0.08 |
| 1D SVM orientado (calibrado) | 0.84 [0.68, 0.91] | 0.86 [0.69, 0.93] | 0.98 | 0.08 |
| 1D IF orientado | 0.84 [0.69, 0.91] | 0.87 [0.69, 0.93] | 1.00 | 0.09 |

### Diferencia pareada frente a la regla "CV bajo" (IC95 % por conglomerados)
Ver `contrastes_vs_R1.csv`. Resumen de ΔROC-AUC (modelo − regla):

| Modelo | Italia | Japón | Suiza |
|---|---|---|---|
| 2D SVM orientado (calibrado) | +0.002 [-0.024,+0.056] | -0.010 [-0.046,+0.034] | -0.077 [-0.123,-0.040] |
| 2D IF orientado | -0.006 [-0.037,+0.048] | -0.075 [-0.147,+0.008] | -0.080 [-0.132,-0.046] |
| 2D Comb. orientada: promedio rangos | -0.001 [-0.027,+0.050] | -0.031 [-0.072,+0.024] | -0.079 [-0.130,-0.043] |
| 1D SVM orientado (calibrado) | +0.005 [-0.028,+0.061] | +0.012 [-0.001,+0.046] | -0.069 [-0.122,-0.035] |
| 1D IF orientado | +0.003 [-0.027,+0.046] | -0.030 [-0.112,+0.023] | -0.069 [-0.122,-0.036] |
| R3 CV bajo + spread | -0.040 [-0.460,+0.021] | -0.042 [-0.262,+0.069] | -0.041 [-0.093,-0.007] |
| 2D SVM bilateral (calibrado) | -0.009 [-0.162,+0.251] | -0.063 [-0.177,+0.172] | -0.235 [-0.381,-0.120] |
| 2D IF bilateral | -0.023 [-0.123,+0.125] | -0.460 [-0.693,-0.015] | -0.561 [-0.634,-0.479] |

## 5. Conclusiones
1. **Ningún modelo supera de forma consistente la regla "CV bajo".** En Italia y Japón las diferencias de ROC-AUC son ≈0 con IC que incluyen el cero; en PR-AUC y precisión la regla suele ser igual o mejor (en Japón es significativamente mejor que los modelos 2D). En Suiza la regla es claramente mejor.
2. **Orientar ayuda, salvo el IF bilateral en Italia:** el SVM original queda en 0,46 (Italia), 0,34 (Japón) y 0,37 (Suiza), y el IF bilateral en 0,40 (Japón) y 0,35 (Suiza), cerca o bajo el azar; en Italia el IF bilateral llega a 0,79 pero con PR-AUC menor que la regla. Orientados al lado CV bajo, los detectores suben a ≈0,8, pero solo alcanzan a la regla.
3. **El One-Class SVM original (`gamma='scale'`, nu=0,02) no sirve aquí;** calibrado funciona razonablemente.
4. **Ablación del spread:** agregar `Diffperc` al CV **no mejora** (regla CV+spread: peor que CV solo en los tres países) y los detectores 1D (solo CV) igualan o superan a los 2D. El spread no aporta valor adicional en estos datos.
5. **La hipótesis "spread alto + CV bajo" (cover bidding) no se sostiene aquí:** el spread alto discrimina bajo el azar (AUC 0,19–0,30); el **spread bajo** sí se asocia a cartel (0,70–0,81). Es decir, en estos carteles las ofertas son parecidas entre sí (CV bajo y Diffperc bajo).
6. **La combinación de detectores (intersección, promedio) no mejora a cada detector orientado por separado.**

## 6. ¿Por qué Fazekas da "peor que el azar"?
Verifiqué etiquetas y orientación: `is_cartel` es coherente con `cartel_id`, y el score es mayor = más anómalo. No hay inversión. Las causas son:
- **Prevalencia 42 %** (diseño caso–control: cartel y controles emparejados por `cartel_id`), muy lejos de "anomalías raras"; en países con prevalencia baja (país 3: 10 %; país 6: 35 %) el AUC sube a 0,61–0,64.
- **Mezcla de 7 países con escalas distintas:** sin normalizar el AUC es 0,47 (invertido 0,53); normalizando por país pasa a 0,60. Es decir, el "bajo el azar" depende de la escala y está dentro del ruido.
- Los indicadores no son de precio de ofertas (son de riesgo/comportamiento), y los controles están emparejados con los casos, lo que les quita señal.
Conclusión: Fazekas **no sirve para evaluar este tipo de detector no supervisado** y no hay evidencia de un error de implementación.

## 7. Decisión
Los modelos orientados **no** superan consistentemente a la regla simple, así que:
- **No se implementó la mejora orientada en `fase3b`.**
- Se recomienda presentar **"CV bajo"** como línea base y alternativa principal, y usar SVM/IF solo si aportan en datos chilenos reales.
- Si se quiere conservar el ensamble, hacerlo **orientado y con SVM calibrado**, aclarando que no supera a la regla.

## 8. Limitaciones
- Datos precalculados por coalición, sin ofertas originales: no equivalen a licitaciones individuales ni a nuestro CV de perdedoras.
- Italia tiene solo ~8 carteles: los IC son muy anchos; las conclusiones sobre Italia son débiles.
- Los carteles son anteriores y de otros países; la extrapolación a Chile no está probada.
- La calibración supervisada de los detectores les dio ventaja a los modelos; aun así no superaron la regla.
- Las 10 semillas comparten los mismos datos, no son independientes entre sí.

Archivos: `val_ext.py` (código), `res_*_resumen.csv`, `res_*_seeds.csv`, `contrastes_vs_R1.csv`.
