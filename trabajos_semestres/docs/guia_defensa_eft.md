# Guía de defensa · Evaluación Final Transversal (SCY1102)

**Proyecto:** Predicción de readmisión hospitalaria en menos de 30 días en pacientes diabéticos
**Equipo:** Leandro Ruiz · Miguel Tropa · Maicol Hernández · Francisco Moya
**Versión:** noviembre de 2026 · cifras verificadas contra `models/metrics_report.json`

Esta guía reúne lo que el equipo necesita para la defensa: las cifras oficiales, la evaluación financiera, la matriz de riesgos, el guion de 10 minutos y respuestas modelo para las preguntas cruzadas. Toda cifra del modelo proviene de los artefactos de `models/` y coincide con el notebook `Gestion_Proyecto_Datos.ipynb`, la app y los gráficos de `evidencia/graficos_ppt/`. Las cifras marcadas como **supuesto** no salen de los datos y deben validarse antes de presentarlas como hechos.

### Mapa de la pauta oficial SCY1102

| Indicador de la pauta | Peso | Dónde está en esta guía | Evidencia en el proyecto |
|---|---|---|---|
| Sesgos | 10 % | §2.4 riesgos éticos (E1 sesgo etario, E4 raza) · §3 diapositiva 9 · §4.4 | Gráfico 07 · app → Métricas y Auditoría · notebook §10 · `auditoria_equidad` en `metrics_report.json` |
| Finanzas | 10 % | §1 evaluación financiera completa (1.1-1.5) · §3 diapositiva 10 · §4.1 | Gráfico 02 · `data/control_horas_semana12.json` |
| Riesgos | 10 % | §2 matriz en 4 dimensiones (técnicos, legales, financieros, éticos) · §3 diapositiva 11 | L1 implementado como RNF-03 · pruebas de fuga y datos faltantes |
| Requerimientos | 15 % | §6 requerimientos RF-01 a RF-03 y RNF-01 a RNF-03, con su evidencia | `tests/` (109 pruebas) · app con 4 vistas |
| Alcance / Metodología | 15 % | §0 cifras oficiales · §3 diapositivas 2-4 (objetivo, datos, prevención de fuga) | `Gestion_Proyecto_Datos.ipynb` · `src/` · README |
| Defensa Técnica | 20 % | §4.2 y §4.3 (datos y modelo) · §3 diapositivas 5-8 · Anexo | Notebook · gráficos 03-06 · `python -m pytest` |
| Defensa Integral | 20 % | §3 guion completo (4 integrantes, 10 min) · §4 preguntas cruzadas · §0 errores a evitar · §5 pendientes | Ensayo cronometrado del guion |

---

## 0. Cifras oficiales (díganlas siempre igual)

| Tema | Cifra | Fuente |
|---|---|---|
| Dataset | 101.766 encuentros, 130 hospitales de EE. UU., 1999-2008 (UCI) | `data/raw/diabetic_data.csv` |
| Excluidos | 2.423 altas por fallecimiento u hospicio (2,4 %) | `src/data_prep.py` |
| Base de modelado | 99.343 encuentros de 69.990 pacientes únicos | `metrics_report.json` |
| Desbalance | 11,4 % readmitidos < 30 días (11.314) vs. 88,6 % (88.029): ≈ 1 de cada 9 | ídem |
| Partición | 60/20/20 agrupada por `patient_nbr`: 59.540 / 20.085 / 19.718 encuentros, **0 pacientes compartidos** | ídem + `pytest` |
| Umbral de decisión | **0,414**, máximo F2 en **validación** | `optimal_threshold.json` |
| Recall en test | **77,5 %** (1.696 de 2.188 readmisiones), meta ≥ 75 % cumplida | ídem |
| Precisión en test | **14,7 %**: ≈ 1 de cada 7 alertas es una readmisión real | ídem |
| ROC-AUC / PR-AUC / F2 | **0,676** / **0,227** / **0,417** (ROC-AUC con 4 decimales: 0,6755) | ídem |
| Matriz de confusión | VP 1.696 · FN 492 · FP 9.879 · VN 7.651 | ídem |
| Sobreajuste | ROC-AUC 0,709 (train) → 0,666 (val) → 0,676 (test): brecha **3,3 pts** | modelo aplicado a cada partición |
| Variables clave (SHAP) | Hospitalizaciones previas 28,6 % y destino al alta 18,6 % = **47,2 %** del impacto | `generar_graficos_ppt.py` |
| Equidad | Brecha de recall por raza **2,0 pts**; por edad **26,0 pts** (20-29 años: 89,1 % vs. 30-39 años: 63,1 %) | `auditoria_equidad` |
| Gestión | Plan 115 HH + 15 % de contingencia (17,25 HH); real 130 HH; desviación +15 HH en Limpieza | `data/control_horas_semana12.json` |
| Privacidad (RNF-03) | 0 identificadores (`patient_nbr`, `encounter_id`) en la tabla y en la descarga de lotes | `src/predict.py` + `tests/` |
| Calidad de software | 109 pruebas automatizadas (`python -m pytest`), 100 % aprobadas | `tests/` |

**Errores que no deben cometerse en la defensa**

- Decir "precisión de 77,5 %": 77,5 % es el **recall**; la precisión es 14,7 %.
- Decir "el modelo diagnostica": **prioriza el seguimiento**; la decisión es clínica.
- Decir que la partición por paciente "reduce el sobreajuste": la partición hace que la brecha se **mida sin fuga**; lo que contiene el sobreajuste es la regularización de XGBoost (profundidad 4, `min_child_weight` 5, `reg_lambda` 5, submuestreo 0,8).
- Presentar el retorno clínico como un hecho: es un **escenario con supuestos** (sección 1.4).
- Citar 0,675 o 14,6 %: son truncamientos antiguos. Lo correcto es 0,676 y 14,7 %.

---

## 1. Evaluación financiera completa

### 1.1 Costos del proyecto

| Ítem | Presupuesto | Ejecutado | Detalle |
|---|---|---|---|
| RRHH | 115 HH × $25.000 = **$2.875.000** | 130 HH × $25.000 = **$3.250.000** | Perfilado, limpieza, ICD-9/EDA, modelado, evaluación y app |
| Contingencia (15 %) | 17,25 HH × $25.000 = **$431.250** | $375.000 usados (15 HH) | Cubrió la desviación de Limpieza |
| Infraestructura | **$0** | **$0** | Ejecución local y Google Colab; entrenamiento ≈ 1 minuto en un notebook personal |
| Licencias | **$0** | **$0** | Stack open source: Python, pandas, scikit-learn, XGBoost, Streamlit, matplotlib |
| Agentes / APIs | **$0** | **$0** | Sin servicios de pago por uso |
| **Total** | **$3.306.250** | **$3.250.000** | Holgura final: **$56.250** (2,25 HH) |

### 1.2 Control presupuestario (semana 12)

| Actividad | Plan (HH) | Real (HH) | Desviación |
|---|---|---|---|
| T1 Perfilado | 15 | 15 | 0 |
| T2 Limpieza | 40 | 55 | **+15 (+37,5 %)** |
| T3 ICD-9 / EDA | 25 | 25 | 0 |
| T4 Modelado | 20 | 20 | 0 |
| T5 Evaluación / App | 15 | 15 | 0 |
| **Total** | **115** | **130** | **+15 HH = $375.000**, cubiertos por la contingencia de 17,25 HH ($431.250) |

> T3-T5 se registraron sin desviación (real = plan). Gráfico: `evidencia/graficos_ppt/02_control_horas_semana12.png`.

**Lectura:** el proyecto terminó dentro del presupuesto ($3.250.000 de $3.306.250). La limpieza tomó más de lo planificado por la cantidad de datos faltantes y códigos especiales (sección 2, riesgos T2 y T3). Lección para el próximo proyecto: reservar la contingencia principalmente para la preparación de datos.

**Sensibilidad de la tarifa:** si la tarifa real fuese ±20 % ($20.000-$30.000/HH), el presupuesto de RRHH variaría en ±$575.000.

### 1.3 Comparación costo-beneficio de tres alternativas (horizonte de 12 meses)

| Criterio | A. MVP open source local (elegida) | B. Cloud SaaS gestionado | C. No hacer nada / triaje manual |
|---|---|---|---|
| Desarrollo (RRHH) | $3.306.250 (ejecutado $3.250.000) | ≈ $3.306.250 (integración y configuración) | $0 |
| Infraestructura | $0 (local / Colab) | $180.000/mes = **$2.160.000/año** | $0 |
| Licencias | $0 | BI / AutoML comercial: **por cotizar** | $0 |
| Agentes / APIs | $0 | Pago por uso según volumen | $0 |
| **Costo año 1 (sin llamadas)** | **$3.306.250** | **≥ $5.466.250 + licencias** | **$0** |
| Llamadas por cada 1.000 altas | 587 (solo alertas) | 587 (mismo modelo) | 0 (no hacer nada) o 1.000 (llamar a todos) |
| Readmisiones alcanzables por cada 1.000 altas | 86 de 111 | 86 de 111 | 0 o 111 |
| Ventajas | Costo mínimo, datos sin salir del equipo en modo local, reproducible | Escala, disponibilidad 24/7, soporte | Sin inversión ni cambio de procesos |
| Desventajas | Sin alta disponibilidad; depende del equipo | Costo recurrente, datos clínicos en un tercero | Sin priorización: o no se interviene, o se satura al equipo |

**Recomendación:** A para el piloto. Pasar a B solo si el volumen o la exigencia de disponibilidad lo justifican: cuesta al menos $2.160.000 más al año y obliga a un convenio de tratamiento de datos clínicos con el proveedor.

### 1.4 Retorno clínico: llamadas de telemedicina vs. días-cama evitados

**Modelo de cálculo (por cada 1.000 altas de pacientes diabéticos):**

```
Costo     = llamadas × costo por llamada
Beneficio = readmisiones alcanzadas × efectividad × días de estadía × costo día-cama
Neto      = Beneficio − Costo           (respecto de "no hacer nada")
```

| Parámetro | Valor | Origen |
|---|---|---|
| Llamadas con el modelo | 587 por 1.000 altas (tasa de alerta 58,7 %) | **Dato real** (test) |
| Readmisiones alcanzadas con el modelo | 86 por 1.000 altas (recall 77,5 % de 111) | **Dato real** (test) |
| Readmisiones si se llama a todos | 111 por 1.000 altas | **Dato real** (prevalencia en test 11,1 %) |
| Días de estadía por readmisión | 4,4 días (media de `time_in_hospital`, 4,38) | **Dato real** (proxy) |
| Costo por llamada de telemedicina | $10.000 | **Supuesto**: ≈ 20 min de enfermería con registro |
| Costo día-cama | $300.000 | **Supuesto**: validar con arancel FONASA o costo GRD del hospital |
| Efectividad del seguimiento | 5 %, 10 % o 20 % de readmisiones evitadas | **Supuesto**: debe medirse en un piloto |

Ahorro por readmisión evitada: 4,38 días × $300.000 = **$1.313.700**.
Costo del problema sin intervención: 111 readmisiones × $1.313.700 ≈ **$146 millones por cada 1.000 altas**.

**Resultado por cada 1.000 altas:**

| Estrategia | Llamadas | Costo llamadas | Readmisiones alcanzables | Efectividad de equilibrio | Neto con 10 % | Neto con 20 % |
|---|---|---|---|---|---|---|
| Modelo XGBoost (umbral 0,414) | 587 | $5,87 M | 86 | **5,2 %** | **+$5,43 M** | +$16,73 M |
| Llamar a todos (triaje universal) | 1.000 | $10,00 M | 111 | 6,9 % | +$4,58 M | **+$19,15 M** |
| No hacer nada | 0 | $0 | 0 | — | $0 | $0 |

**Lectura honesta, que conviene decir antes de que la pregunten:**

- Con estos supuestos, el modelo **se paga si el seguimiento evita al menos el 5,2 %** de las readmisiones que detecta.
- El modelo es **más eficiente**: 6,8 llamadas por readmisión detectada frente a 9,0 llamando a todos, y usa 41,3 % menos llamadas.
- Llamar a todos alcanza 25 readmisiones más por cada 1.000 altas. Si la intervención fuese muy efectiva (más de **12,6 %**) y la capacidad de llamadas ilimitada, llamar a todos daría más beneficio neto. El valor del modelo está en **priorizar cuando la capacidad es limitada**, que es la situación habitual.
- El desarrollo ($3,25 M) se recupera, en el escenario de 10 %, con las primeras ≈ 600 altas atendidas.

**Sensibilidad del beneficio neto del modelo (por cada 1.000 altas, llamada a $10.000):**

| Costo día-cama | Efectividad 5 % | Efectividad 10 % | Efectividad 20 % | Equilibrio |
|---|---|---|---|---|
| $150.000 | −$3,05 M | −$0,22 M | +$5,43 M | 10,4 % |
| $300.000 | −$0,22 M | +$5,43 M | +$16,73 M | 5,2 % |
| $500.000 | +$3,55 M | +$12,96 M | +$31,79 M | 3,1 % |

**Capacidad operativa:** con 1.000 altas al mes, el umbral oficial genera ≈ 587 llamadas al mes (≈ 29 por día hábil). Si el equipo de telemedicina no da abasto, se sube el umbral. Los umbrales de esta tabla se eligieron en validación y se midieron en test:

| Tasa de alerta objetivo | Recall en test | Precisión en test |
|---|---|---|
| 20 % | 38,9 % | 22,0 % |
| 30 % | 51,6 % | 19,6 % |
| 40 % | 61,6 % | 17,4 % |
| 50 % | 71,4 % | 16,0 % |
| **58,7 % (umbral oficial 0,414)** | **77,5 %** | **14,7 %** |

### 1.5 Conclusión financiera

El proyecto costó $3.250.000, $56.250 menos que el presupuesto con contingencia, y no tiene costos recurrentes de infraestructura ni licencias. El retorno depende de dos supuestos que no se pueden fijar desde los datos (costo día-cama y efectividad del seguimiento). Por eso la recomendación es un **piloto que mida la efectividad real**: con un día-cama de $300.000, basta con evitar ≈ 1 de cada 19 readmisiones detectadas (5,2 %) para cubrir el costo de las llamadas.

---

## 2. Matriz de riesgos en 4 dimensiones

**Escala:** Probabilidad (P) e Impacto (I) de 1 a 5. Nivel = P × I: **Alto ≥ 15**, Medio 8-12, Bajo ≤ 6.

### 2.1 Técnicos

| ID | Riesgo | P | I | Nivel | Mitigación concreta | Estado |
|---|---|---|---|---|---|---|
| T1 | **Desbalance de clases**: 11,4 % de positivos; un modelo que nunca alerta tiene 88,9 % de exactitud | 5 | 4 | **20 Alto** | `scale_pos_weight` = 7,73 calculado solo con train; umbral por F2 en validación; métricas PR-AUC, recall y F2 (no exactitud); comparación contra Dummy | Mitigado. Residual: precisión 14,7 % |
| T2 | **Nulos masivos**: `weight` 96,9 %, `medical_specialty` 49,1 %, `payer_code` 39,6 %, `race` 2,2 %; HbA1c no realizada 83,3 %, glucosa 94,8 % | 5 | 3 | **15 Alto** | Se descartan `weight`, `payer_code` y `medical_specialty`; `race` → "Desconocido"; exámenes → indicador binario; imputación por mediana dentro del `Pipeline`; `?` y vacíos se tratan como nulos también fuera del CSV (cubierto por pruebas) | Mitigado |
| T3 | **Caracteres especiales en XGBoost**: nombres como `age_[70-80)` (`[`, `]`, `<`) rompen el entrenamiento; 715 códigos ICD-9 con prefijos V/E | 4 | 3 | 12 Medio | El `ColumnTransformer` entrega una matriz numérica, así que XGBoost no recibe nombres de columnas; ICD-9 agrupado en 9 categorías + "Desconocido" | Eliminado |
| T4 | **Fuga de datos**: 29.353 encuentros son de pacientes repetidos; un split aleatorio pondría al mismo paciente en train y test | 4 | 5 | **20 Alto** | `StratifiedGroupKFold` por `patient_nbr`; `assert` en el código; prueba automática sobre datos sintéticos y reales; umbral elegido en validación | Mitigado (0 pacientes compartidos) |
| T5 | **Incompatibilidad de versiones** al cargar el modelo `.joblib` | 3 | 4 | 12 Medio | Versiones fijadas en `requirements.txt`; `3_reentrenar_modelo.bat` regenera los artefactos en ≈ 1 minuto; pruebas de humo de la app | Mitigado |
| T6 | **Deriva / transferencia**: datos de EE. UU. de 1999-2008 aplicados a un hospital chileno actual | 4 | 4 | **16 Alto** | Piloto con datos locales, recalibración del umbral y monitoreo mensual de recall | Abierto (requiere piloto) |

### 2.2 Legales

| ID | Riesgo | P | I | Nivel | Mitigación concreta | Estado |
|---|---|---|---|---|---|---|
| L1 | **Privacidad de datos sensibles de salud**: Ley 19.628 (los estados de salud son datos sensibles), Ley 20.584 (reserva de la ficha clínica), Ley 21.719 de protección de datos personales (vigencia desde el 1 de diciembre de 2026; confirmar en bcn.cl) y HIPAA en el origen | 3 | 5 | **15 Alto** | Dataset desidentificado de origen; `patient_nbr` se usa **solo** para agrupar la partición y no es variable del modelo; el modelo se ejecuta localmente; con Firebase conectado, los registros de seguimiento (incluidos nombre, RUT y teléfono) se guardan en Firestore, un tercero. **RNF-03:** la predicción por lotes excluye `patient_nbr` y `encounter_id` (sin importar mayúsculas o espacios) y los reemplaza por un índice anónimo (`Paciente_001`, …) en la tabla de la app y en el CSV descargable: 0 identificadores expuestos, verificado por 5 pruebas automáticas. El equipo clínico vuelve al paciente con su propio archivo (`Paciente_007` = fila 7) | **Mitigado / Implementado (RNF-03)** |
| L2 | **Responsabilidad clínica**: que la herramienta se use como diagnóstico | 2 | 5 | 10 Medio | La app declara "apoyo a la decisión, no reemplaza el juicio médico"; la decisión final es del clínico; validación institucional antes de cualquier uso real | Mitigado |
| L3 | **Licencia del dataset** | 1 | 2 | 2 Bajo | Dataset UCI bajo CC BY 4.0: citar a Strack et al. (2014) en informe y presentación | Mitigado |

### 2.3 Financieros

| ID | Riesgo | P | I | Nivel | Mitigación concreta | Estado |
|---|---|---|---|---|---|---|
| F1 | **Desviación de horas**: +15 HH en Limpieza (+37,5 % sobre lo planificado) | 5 (ocurrió) | 2 | 10 Medio | Contingencia de 15 % (17,25 HH, $431.250); se usaron 15 HH y quedó una holgura de $56.250 | Cerrado |
| F2 | **Saturación operativa por falsas alarmas**: 9.879 falsos positivos en test; 587 llamadas por cada 1.000 altas | 4 | 4 | **16 Alto** | Lista priorizada por probabilidad; niveles Alto/Medio/Bajo; umbral ajustable según capacidad (tabla 1.4); medir la carga en el piloto | Mitigado parcialmente |
| F3 | **Costo de escalar a la nube** ($180.000/mes) | 2 | 3 | 6 Bajo | MVP local; migrar solo si el volumen lo exige | Mitigado |
| F4 | **Supuestos de retorno no validados** (día-cama, efectividad) | 3 | 4 | 12 Medio | Análisis de equilibrio y sensibilidad (sección 1.4); piloto con medición | Abierto |

### 2.4 Éticos

| ID | Riesgo | P | I | Nivel | Mitigación concreta | Estado |
|---|---|---|---|---|---|---|
| E1 | **Sesgo etario**: recall de 63,1 % (30-39), 70,4 % (40-49) y 71,8 % (50-59) años, bajo la meta de 75 %, frente a 89,1 % en 20-29 años (brecha 26,0 pts) | 4 | 4 | **16 Alto** | Transparencia (auditoría en la app y en la presentación); monitoreo por grupo; evaluar recalibración o umbral diferenciado; revisión clínica adicional de pacientes de 30-59 años con riesgo Medio | Abierto |
| E2 | **Reemplazo del criterio médico** (sesgo de automatización) | 3 | 5 | **15 Alto** | La app explica cada predicción (valores de Shapley); el clínico decide; capacitación; registrar cuándo el clínico se aparta de la alerta | Mitigado parcialmente |
| E3 | **Falsos negativos**: 492 readmisiones (22,5 %) no generan alerta | 5 | 4 | **20 Alto** | La herramienta complementa el protocolo de alta, no lo reemplaza; si hay capacidad, contactar también el riesgo Medio | Aceptado y comunicado |
| E4 | **Uso de raza como variable** | 3 | 3 | 9 Medio | Brecha por raza de solo 2,0 pts; raza ocupa el puesto 17 de 19 en impacto (0,8 %); evaluar un modelo sin raza antes de un piloto | Abierto |

**Riesgos prioritarios para la defensa (nivel ≥ 16):** T1, T4 y E3 (20), T6, F2 y E1 (16).

---

## 3. Guion ejecutivo de 10 minutos

> **Versión vigente:** [guion_presentacion_eft.md](guion_presentacion_eft.md), alineado con la PPT de 13 diapositivas. Lo que sigue es la propuesta anterior de 12.

Distribución **propuesta** (≈ 2:30 por integrante): ajústenla a quién hizo qué en el proyecto. Ritmo de referencia: ≈ 130 palabras por minuto.

| # | Tiempo | Integrante | Diapositiva | Recurso |
|---|---|---|---|---|
| 1 | 0:00-0:40 | Leandro | El problema | — |
| 2 | 0:40-1:15 | Leandro | Objetivo y criterio de éxito | — |
| 3 | 1:15-2:05 | Miguel | Datos y desbalance | `01_embudo_y_desbalance.png` |
| 4 | 2:05-2:55 | Miguel | Calidad y prevención de fuga | Notebook, secciones 2 y 5 |
| 5 | 2:55-3:45 | Maicol | Comparación de modelos | `03_comparativa_modelos.png` |
| 6 | 3:45-4:40 | Maicol | Resultado en test | `04_matriz_confusion_test.png` |
| 7 | 4:40-5:25 | Maicol | Sobreajuste y variables clave | `05_control_overfitting.png`, `06_importancia_variables.png` |
| 8 | 5:25-6:25 | Francisco | Demostración de la app | App Streamlit en vivo |
| 9 | 6:25-7:10 | Francisco | Auditoría de equidad | `07_auditoria_equidad.png` |
| 10 | 7:10-8:25 | Leandro | Gestión y evaluación financiera | `02_control_horas_semana12.png` + tablas 1.1 y 1.4 |
| 11 | 8:25-9:15 | Miguel | Matriz de riesgos | Tabla resumida (6 riesgos prioritarios) |
| 12 | 9:15-10:00 | Francisco | Cierre y recomendación | — |

**1 · El problema (Leandro, 40 s)**
*Mensaje:* 1 de cada 9 pacientes diabéticos vuelve al hospital antes de 30 días.
*Guion:* "En nuestros datos, de 99.343 altas de pacientes diabéticos, 11,4 % terminó en una readmisión en menos de un mes. Cada una ocupa en promedio 4,4 días de cama y muchas se pueden evitar con un seguimiento a tiempo. El problema es que no se puede llamar a todos: hay que saber a quién llamar primero."

**2 · Objetivo y criterio de éxito (Leandro, 35 s)**
*Mensaje:* priorizar el telemonitoreo, con la meta de detectar al menos 75 % de las readmisiones.
*Guion:* "Construimos un modelo que estima el riesgo al momento del alta y una app para usarlo. Elegimos el recall como criterio de éxito, con meta ≥ 75 %, porque en este problema es peor no llamar a quien vuelve que llamar a quien no vuelve."

**3 · Datos y desbalance (Miguel, 50 s)** · gráfico 01
*Mensaje:* datos depurados y fuertemente desbalanceados.
*Guion:* "Partimos de 101.766 registros de 130 hospitales. Excluimos 2.423 altas por fallecimiento u hospicio, porque esos pacientes no pueden readmitirse. Quedaron 99.343 encuentros de 69.990 pacientes. Solo 11,4 % son readmisiones: un modelo que nunca alerta tendría 88,9 % de exactitud y no serviría para nada. Por eso no usamos la exactitud como métrica."

**4 · Calidad y prevención de fuga (Miguel, 50 s)**
*Mensaje:* el resultado es honesto porque ningún paciente está en dos conjuntos.
*Guion:* "El peso falta en 97 % de los registros y la especialidad en 49 %: las descartamos. Los 715 códigos de diagnóstico se agrupan en 9 categorías clínicas. Lo más importante: 29.353 encuentros son de pacientes repetidos, así que dividimos los datos por paciente. Ningún paciente aparece a la vez en entrenamiento y en prueba, y una prueba automática lo verifica."

**5 · Comparación de modelos (Maicol, 50 s)** · gráfico 03
*Mensaje:* XGBoost lidera las tres métricas, con ventaja estrecha.
*Guion:* "Comparamos tres modelos con el mismo preprocesamiento: una línea base, una regresión logística y XGBoost. XGBoost gana en ROC-AUC (0,676), PR-AUC (0,227) y F2 (0,417). La ventaja sobre la regresión logística es pequeña, de 0,01 puntos de AUC, y lo decimos tal cual. Elegimos XGBoost porque gana en todo y explica cada predicción de forma exacta."

**6 · Resultado en test (Maicol, 55 s)** · gráfico 04
*Mensaje:* detecta 1.696 de 2.188 readmisiones (77,5 %), sobre la meta.
*Guion:* "El umbral de 0,414 se eligió en validación, y el conjunto de test se usó una sola vez. En test el modelo detecta el 77,5 % de las readmisiones y supera la meta. El costo es que solo 1 de cada 7 alertas es una readmisión real: hay 9.879 falsas alarmas. Por eso es una herramienta para priorizar llamadas, no un diagnóstico."

**7 · Sobreajuste y variables clave (Maicol, 45 s)** · gráficos 05 y 06
*Mensaje:* el modelo generaliza y sus variables tienen sentido clínico.
*Guion:* "El ROC-AUC baja solo 3,3 puntos entre entrenamiento y test, medido sin fuga entre conjuntos. Las dos variables que más pesan son las hospitalizaciones previas y el destino al alta, que suman 47 % del impacto, algo coherente con la práctica clínica."

**8 · Demostración de la app (Francisco, 60 s)**
*Mensaje:* el modelo ya es una herramienta usable.
*Guion y demo:* abrir **Evaluación Individual** con los valores por defecto → "Calcular riesgo" → mostrar el nivel de riesgo y las variables que influyeron. Luego **Predicción por Lotes** → "Probar con 50 pacientes de ejemplo" → mostrar la lista priorizada y la descarga. *Plan B si falla la red o el equipo:* capturas de pantalla preparadas.

**9 · Auditoría de equidad (Francisco, 45 s)** · gráfico 07
*Mensaje:* parejo por raza, con una brecha por edad que reconocemos.
*Guion:* "Auditamos el recall por grupo. Por raza la diferencia es de solo 2 puntos. Por edad encontramos una brecha de 26 puntos: entre 30 y 59 años el modelo queda bajo la meta, entre 63 y 72 %. No lo escondemos: es un riesgo ético abierto y proponemos monitorearlo y recalibrar en el piloto."

**10 · Gestión y evaluación financiera (Leandro, 75 s)** · gráfico 02
*Mensaje:* dentro de presupuesto, y el retorno depende de un piloto.
*Guion:* "Planificamos 115 horas más 15 % de contingencia: $3.306.250. La limpieza se desvió 15 horas y la contingencia la cubrió; cerramos en 130 horas y $3.250.000, con $0 en infraestructura y licencias. Frente a una solución en la nube, que costaría al menos $2,16 millones más al año, el MVP local es suficiente para un piloto. Con un día-cama de $300.000 y llamadas de $10.000, el seguimiento se paga si evita al menos 5 % de las readmisiones detectadas. Ese es el número que el piloto debe medir."

**11 · Matriz de riesgos (Miguel, 50 s)**
*Mensaje:* los riesgos altos están identificados y casi todos mitigados.
*Guion:* mostrar los 6 riesgos con nivel ≥ 16. "El desbalance y la fuga de datos, los dos riesgos técnicos más altos, están mitigados y verificados con pruebas. Quedan abiertos la transferencia a datos chilenos, la carga de falsas alarmas y el sesgo etario: los tres son objetivos del piloto. En lo legal, los datos son desidentificados, el identificador de paciente no entra al modelo y la predicción por lotes no expone ningún identificador: cumple el requerimiento RNF-03."

**12 · Cierre (Francisco, 45 s)**
*Mensaje:* recomendamos un piloto controlado.
*Guion:* "Entregamos un modelo que detecta el 77,5 % de las readmisiones tempranas, una app probada con 109 pruebas automáticas y un análisis honesto de sus límites. Recomendamos un piloto de 3 meses con datos locales para medir la efectividad del seguimiento, ajustar el umbral a la capacidad real y corregir la brecha por edad. Gracias; quedamos atentos a sus preguntas."

---

## 4. Preguntas cruzadas: respuestas modelo

Cada integrante debe dominar su bloque y conocer las cifras de la sección 0. Si una pregunta cae fuera del propio bloque, se responde con la cifra oficial y se deriva: "Maicol puede detallar el umbral".

### 4.1 Leandro Ruiz: gestión y finanzas

**¿Por qué una contingencia de 15 % y qué pasó con ella?**
Es una reserva estándar para proyectos con alta incertidumbre en los datos: 17,25 HH ($431.250). Se consumieron 15 HH en Limpieza y quedó una holgura de 2,25 HH ($56.250). Terminamos dentro de presupuesto.

**¿De dónde sale la tarifa de $25.000 por hora?**
Es la tarifa de referencia definida en la planificación del proyecto. Si variara ±20 %, el costo de RRHH cambiaría en ±$575.000. *(Confirmen y citen el origen exacto de la tarifa).*

**¿Por qué no usar la nube?**
Para un piloto no se justifica: el entrenamiento tarda ≈ 1 minuto en un notebook personal. La nube agrega al menos $2.160.000 al año más licencias, y obliga a que datos clínicos salgan de la institución. Migraríamos si el volumen o la disponibilidad lo exigen.

**¿Cuál es el retorno de la inversión?**
No lo presentamos como un hecho, porque depende de dos datos que el proyecto no puede fijar: el costo del día-cama y cuánto reduce las readmisiones una llamada. Con $300.000 por día-cama y $10.000 por llamada, el punto de equilibrio es evitar el 5,2 % de las readmisiones detectadas. El piloto debe medir esa efectividad.

**¿No sería mejor llamar a todos?**
Llamar a todos alcanza 25 readmisiones más por cada 1.000 altas, pero exige 413 llamadas adicionales. Mientras la efectividad sea menor a 12,6 %, o la capacidad sea limitada, el modelo rinde más por cada llamada: 6,8 llamadas por readmisión detectada frente a 9,0.

**¿Qué cambiarían en la planificación?**
Asignar más horas a la limpieza desde el inicio y definir antes las pruebas y la partición por paciente: las correcciones tardías de la versión exploratoria costaron tiempo.

### 4.2 Miguel Tropa: datos y preparación

**¿Por qué no eliminaron los encuentros repetidos de un mismo paciente?**
Eliminarlos descartaría 29.353 encuentros con información útil. Controlamos el riesgo real, que es la fuga, con una partición agrupada por paciente: ningún paciente está en dos conjuntos, y una prueba automática lo verifica.

**¿Cómo trataron los datos faltantes?**
`?` se lee como nulo. `weight` (96,9 % faltante), `payer_code` (39,6 %) y `medical_specialty` (49,1 %) no entran al modelo. La raza faltante pasa a "Desconocido". HbA1c y glucosa se transforman en "examen realizado / no realizado", porque "None" significa que no se hizo el examen. Los numéricos se imputan con la mediana dentro del pipeline, ajustada solo con entrenamiento.

**¿Por qué excluyeron fallecidos y hospicio?**
Porque esos pacientes no pueden readmitirse. Dejarlos enseñaría al modelo a asociar "no readmisión" con causas que no son prevenibles, y sesgaría las métricas.

**¿Por qué agrupar los diagnósticos ICD-9?**
`diag_1` tiene 715 códigos distintos y muchos con muy pocos casos. Los agrupamos en 9 categorías clínicas más "Desconocido", siguiendo a Strack et al. (2014), el estudio que publicó el dataset.

**¿Datos de EE. UU. de 1999-2008 sirven para Chile hoy?**
No directamente; es una limitación que declaramos. El modelo demuestra el método completo. Antes de usarlo habría que recalibrarlo con datos locales: es el primer objetivo del piloto (riesgo T6).

**¿Cómo garantizan la reproducibilidad?**
Una sola semilla (`RANDOM_STATE = 42`), versiones fijadas y un pipeline que regenera todo con `python -m src.train`. El notebook y los gráficos verifican sus cifras contra `metrics_report.json` y se detienen si no coinciden.

### 4.3 Maicol Hernández: modelo y evaluación

**¿Por qué XGBoost si supera a la regresión logística por solo 0,01 de AUC?**
Gana en las tres métricas y calcula valores de Shapley exactos para explicar cada predicción. Reconocemos que la ventaja es pequeña; la regresión logística sería una alternativa válida si se prioriza la simplicidad.

**¿Por qué F2 y no exactitud o F1?**
Un modelo que nunca alerta tiene 88,9 % de exactitud. F2 da cuatro veces más peso al recall que a la precisión, porque no llamar a un paciente que vuelve es más grave que una llamada de más.

**¿Por qué no usaron SMOTE?**
La versión exploratoria lo usaba. Lo reemplazamos por `scale_pos_weight` (7,73, calculado solo con entrenamiento), que compensa el desbalance sin crear pacientes sintéticos ni deformar las probabilidades.

**¿Cómo eligieron el umbral?**
Con el máximo F2 en el conjunto de **validación**: 0,414. El conjunto de test se evaluó una sola vez, al final. La versión exploratoria elegía el umbral sobre test, lo que inflaba los resultados, y lo corregimos.

**¿Hay sobreajuste?**
Poco: el ROC-AUC baja de 0,709 en entrenamiento a 0,676 en test (3,3 pts) y el recall de 81,6 % a 77,5 %. Lo contiene la regularización (profundidad máxima 4, `min_child_weight` 5, `reg_lambda` 5, submuestreo 0,8). La partición por paciente asegura que esa brecha se mida sin fuga.

**Una precisión de 14,7 %, ¿no es muy baja?**
La base es 11,1 %: el modelo concentra los casos 1,32 veces mejor que el azar. Si la capacidad es limitada se sube el umbral: con 30 % de alertas la precisión sube a 19,6 % y el recall baja a 51,6 %.

**¿Por qué la app y la presentación muestran importancias distintas?**
La app usa la ganancia de XGBoost y la presentación la magnitud media de los valores SHAP en test. Ambas coinciden en las 10 variables principales y en las dos primeras; cambia el orden intermedio. SHAP es más fiable porque mide el efecto sobre cada predicción.

### 4.4 Francisco Moya: producto, ética y riesgos

**¿Qué hacen con el sesgo por edad?**
Lo reportamos abiertamente: entre 30 y 59 años el recall queda entre 63,1 % y 71,8 %, bajo la meta. Proponemos monitorear el recall por grupo en el piloto, evaluar una recalibración o un umbral diferenciado y revisar clínicamente a ese grupo cuando el riesgo sea Medio.

**¿Usar la raza como variable no es discriminatorio?**
Es una pregunta válida. Auditamos su efecto: la brecha de recall por raza es de 2 puntos y la variable ocupa el puesto 17 de 19 en impacto. Antes de un piloto evaluaríamos un modelo sin raza.

**¿Puede un médico confiar en esto?**
Como apoyo, sí; como reemplazo, no. La app explica qué variables pesaron en cada paciente y declara que no sustituye el juicio clínico. La decisión de llamar o no siempre es del equipo de salud.

**¿Qué pasa con la privacidad de los pacientes?**
Los datos vienen desidentificados de origen. El identificador de paciente solo se usa para separar los conjuntos y no es variable del modelo. El modelo se ejecuta localmente. Sin credenciales de Firebase, los registros de seguimiento quedan en un archivo local; con Firebase conectado, se guardan en Firestore, un servicio externo. Además, la predicción por lotes cumple el requerimiento RNF-03: si el archivo trae `patient_nbr` o `encounter_id`, esas columnas se excluyen de la tabla y de la descarga, y cada fila recibe un índice anónimo (`Paciente_001`, …). Para un piloto real aplican la Ley 19.628, la Ley 20.584 sobre la ficha clínica y la nueva Ley 21.719.

**Si se ocultan los identificadores, ¿cómo sabe el equipo a quién llamar?**
La tabla y la descarga de resultados del lote no muestran `patient_nbr`, `encounter_id`, nombre ni RUT: cada fila recibe un índice anónimo según el orden del archivo (`Paciente_007` es la fila 7). Al registrar las altas en seguimiento, la app sí guarda el nombre, el RUT y el teléfono que traiga el CSV, y los muestra a la jefatura y al trabajador asignado; también aparecen en el reporte de seguimiento y en el informe PDF. Los datos de demostración son ficticios. Antes de usar datos reales habría que cumplir la normativa de protección de datos.

**¿Cómo saben que la app funciona?**
Hay 109 pruebas automáticas (`python -m pytest`). Cubren la agrupación ICD-9, la partición sin pacientes compartidos, las predicciones con datos faltantes ("?" y "None"), la anonimización de lotes (RNF-03), la coherencia con el reporte oficial y la carga de cada vista de la app.

**¿Cómo se usaría en el hospital?**
Cada día el Jefe Clínico carga el CSV de altas en "Asignación de Pacientes", revisa los riesgos, registra las altas en seguimiento y las asigna al equipo, a mano o automáticamente (primero las de mayor riesgo, a quien tenga menos carga). Cada trabajador Post-Alta ve sus pacientes ordenados por urgencia, con un plazo de contacto de 2 días si el riesgo es Alto, 3 si es Medio y 7 si es Bajo. En la ficha registra la llamada y si hubo reingreso; en un piloto, esos datos permitirían medir la efectividad.

### 4.5 Evidencia experimental: techo predictivo del dataset y comparación de algoritmos

Experimento exploratorio de respaldo, **fuera del pipeline oficial**: no cambia el modelo entregado ni las cifras de §0. Usa la misma partición por paciente (test: 19.718 encuentros, prevalencia 11,1 %) y elige el umbral solo en validación (recall de validación ≥ 78 %). La última columna es la mejor precisión posible en test manteniendo recall ≥ 75 %.

| Variante | ROC-AUC | PR-AUC | Recall test | Precisión test | Precisión máx. con recall ≥ 75 % |
|---|---|---|---|---|---|
| XGBoost actual, reentrenado en el experimento (oficial: 0,676) | 0,675 | 0,229 | 77,3 % | 14,7 % | 15,2 % |
| XGBoost + comorbilidades y fármacos (`diag_2/3`, n.º de sistemas, ajustes de dosis) | 0,676 | 0,227 | 77,2 % | 14,8 % | 15,0 % |
| XGBoost + historial longitudinal por paciente | 0,683 | 0,238 | 78,4 % | 15,0 % | 15,7 % |
| XGBoost + todas (comorbilidades, fármacos, especialidad, origen de ingreso, longitudinal) | 0,686 | 0,237 | 78,5 % | 15,1 % | 15,8 % |
| LightGBM, todas las variables | 0,687 | 0,240 | 77,1 % | 15,2 % | 15,7 % |
| CatBoost, todas las variables | 0,682 | 0,234 | 77,7 % | 15,1 % | 15,6 % |
| XGBoost todas + calibración sigmoide (Platt) | 0,686 | 0,237 | 78,5 % | 15,1 % | 15,8 % |
| XGBoost todas + calibración isotónica | 0,684 | 0,223 | 79,1 % | 15,0 % | 15,0 % |

Probabilidad media predicha en test: 44,6 % sin calibrar; 11,4 % con cualquiera de las dos calibraciones; tasa real, 11,1 %.

**Cómo defenderlo ante el evaluador**

- **El algoritmo no mueve la aguja.** LightGBM (0,687) y XGBoost (0,686) empatan con las mismas variables, y CatBoost queda en 0,682. La señal depende de las variables clínicas, no del modelo.
- **El historial longitudinal es lo único que suma, y exige Fase 2.** Con historial por paciente y las variables adicionales, el ROC-AUC sube de 0,676 a 0,686; el historial solo llega a 0,683. Pero requiere guardar el historial clínico entre visitas, que es la propuesta de persistencia con Firebase de la Fase 2.
- **El dataset tiene un techo de ~0,68–0,69 de AUC.** Ninguna variante supera ~16 % de precisión con recall ≥ 75 %. Faltan variables ambulatorias posteriores al alta (adherencia a medicamentos, control glicémico en casa, red de apoyo), que este dataset no registra.
- **La calibración corrige las probabilidades, no las alertas.** `scale_pos_weight` infla la probabilidad media a 44,6 %, y la calibración la lleva a 11,4 %, en línea con la tasa real. La sigmoide mantiene idénticas la precisión y el recall porque no cambia el orden de los pacientes. La isotónica da un resultado casi igual (recall 79,1 %, precisión 15,0 %), pero agrupa probabilidades en escalones y baja el PR-AUC a 0,223. Para la Fase 2 conviene la sigmoide: da probabilidades interpretables para el médico sin cambiar las alertas.

---

## 5. Pendientes antes de la defensa

- [ ] Confirmar que T3-T5 no tuvieron desviación (real = plan) en el registro de horas.
- [ ] Validar o reemplazar los supuestos de costo (llamada y día-cama) con una fuente citable (arancel FONASA o costo GRD).
- [ ] Confirmar el origen de la tarifa de $25.000/HH.
- [ ] Ajustar el reparto del guion a quién hizo cada parte y ensayarlo con cronómetro.
- [ ] Preparar capturas de la app como plan B para la demostración.
- [x] El notebook didáctico `Proyecto_Readmision_Diabetes_Explicado_Linea_a_Linea.ipynb` abre con una nota de trazabilidad: sus métricas son de estudio y las oficiales están en `src/` y `Gestion_Proyecto_Datos.ipynb`.
- [x] Anonimización de la predicción por lotes (RNF-03) implementada y probada.
- [ ] Confirmar en bcn.cl la fecha de vigencia de la Ley 21.719.
- [x] Códigos oficiales de requerimientos (Semana 6) incorporados en la §6.

---

## 6. Requerimientos y su evidencia

Códigos oficiales del documento de requerimientos de la Semana 6. Las pruebas citadas están en `tests/` y se ejecutan con `python -m pytest`.

| Código | Prioridad | Requerimiento | Implementación | Evidencia verificable | Estado |
|---|---|---|---|---|---|
| **RF-01** | Must | Predicción individual de la probabilidad de readmisión < 30 días | `predecir_individual` y `explicar_prediccion` en `src/predict.py` · app → Evaluación Individual | `test_prediccion_individual_valida`, `test_explicacion_individual`, `test_evaluacion_individual_calcula_riesgo` | Cumplido |
| **RF-02** | Must | Pipeline de limpieza e imputación masiva de nulos | `preparar_dataset` y `construir_preprocesador` en `src/data_prep.py`: descarte de `weight`, `payer_code` y `medical_specialty`; "Desconocido" en raza y diagnóstico; imputación por mediana dentro del `Pipeline`; `?` y vacíos tratados como nulos | 2.254 nulos en las columnas de entrada → **0 nulos** en la matriz que recibe el modelo (99.343 × 70, verificado) · `test_prediccion_individual_tolera_none_e_interrogacion`, `test_prediccion_lote_csv_con_none_e_interrogacion` | Cumplido |
| **RF-03** | Should | Agrupación de códigos ICD-9 en 10 categorías clínicas y manejo del desbalance | `agrupar_icd9`: 715 códigos → 10 categorías (9 clínicas + "Desconocido") · `scale_pos_weight` = 7,73, calculado solo con train · umbral F2 = 0,414 elegido en validación | `test_agrupar_icd9_grupos_clinicos`, `test_agrupar_icd9_ausentes_son_desconocido`, `test_artefactos_coherentes_con_metrics_report` | Cumplido |
| **RNF-01** | Must | Sensibilidad mínima: recall ≥ 0,75 en test | Umbral F2 elegido en validación; test evaluado una sola vez | Recall **77,5 %** en `metrics_report.json` y en el gráfico 04 · `test_artefactos_coherentes_con_metrics_report` | Cumplido |
| **RNF-02** | Should | Ejecución completa del pipeline ETL en menos de 5 minutos | `src/data_prep.py` + `src/train.py` (`python -m src.train`) | Medido: **26 s** para limpieza, partición, entrenamiento de 3 modelos y guardado de artefactos, con el dataset ya descargado (la primera ejecución suma la descarga desde UCI); el `metrics_report.json` regenerado es idéntico al oficial | Cumplido |
| **RNF-03** | Must | Anonimización de identidad y auditoría de sesgos por raza y edad | `predecir_lote` excluye `patient_nbr` y `encounter_id` y asigna `id_anonimo` (`Paciente_001`, …) en la tabla y en la descarga · auditoría de recall por raza y edad | 0 identificadores expuestos: `test_prediccion_lote_no_expone_identificadores` (2 variantes de nombre), `test_csv_descargado_no_contiene_identificadores`, `test_formato_original_uci_no_expone_identificadores`, `test_prediccion_por_lotes_no_muestra_identificadores` · auditoría: gráfico 07 y `auditoria_equidad` en `metrics_report.json` | Cumplido (la brecha por edad sigue abierta como riesgo E1) |

**Capacidades adicionales sin código en el documento de Semana 6** (evidencia complementaria):

- Predicción por lotes desde CSV con lista priorizada y descarga: `test_prediccion_lote_ejemplo`, `test_prediccion_por_lotes_con_ejemplo`.
- Vista de desempeño y auditoría en la app: `test_vista_carga_sin_errores` (las 4 vistas).
- Partición sin fuga por paciente y reproducibilidad (`RANDOM_STATE = 42`): `test_particion_sintetica_sin_pacientes_compartidos`, `test_particion_dataset_real_sin_pacientes_compartidos`, `test_particion_es_determinista`.
- El estado nunca depende solo del color: color + símbolo + texto (▲ ● ✓) en la app y en los gráficos.

---

## Anexo: reproducibilidad

```bash
python -m src.train                  # entrena y regenera models/ (≈ 1 minuto)
python -m pytest                     # 109 pruebas automatizadas
python src/generar_graficos_ppt.py   # 7 gráficos PNG 300 DPI en evidencia/graficos_ppt/
streamlit run app/streamlit_app.py   # app web (http://localhost:8501)
```

**Referencia del dataset:** Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. BioMed Research International. Dataset: UCI Machine Learning Repository, *Diabetes 130-US Hospitals for Years 1999-2008* (CC BY 4.0).
