# Predicción de readmisión hospitalaria en pacientes diabéticos

Modelo de Machine Learning (XGBoost) que estima la probabilidad de que un paciente diabético sea
**readmitido en menos de 30 días** tras el alta, con una aplicación web en español (Streamlit).

- **Dataset:** [Diabetes 130-US Hospitals (UCI)](https://archive.ics.uci.edu/dataset/296) · 101.766 encuentros, 1999-2008.
- **Objetivo clínico:** minimizar falsos negativos → se prioriza el **Recall** y el umbral se optimiza con **F2**.
- **Reproducibilidad:** `RANDOM_STATE = 42` en toda la cadena.

## Resultados (conjunto de test, 19.718 encuentros)

| Modelo | ROC-AUC | PR-AUC | Recall | Precision | F2 |
|---|---|---|---|---|---|
| **XGBoost** (umbral 0,414) | **0,676** | **0,227** | 77,5 % | 14,7 % | **0,417** |
| Regresión logística balanceada | 0,665 | 0,214 | 77,5 % | 14,3 % | 0,411 |
| DummyClassifier (base) | 0,500 | 0,111 | 100 % (alerta a todos) | 11,1 % | 0,384 |

> El poder predictivo es **moderado**: la mayoría de las alertas son falsos positivos (precision ≈ 15 %).
> Es una ayuda para priorizar seguimiento, no un diagnóstico. Detalle completo en `models/metrics_report.json`.

## Estructura

```
.
├── app/
│   └── streamlit_app.py         # Interfaz web (4 vistas en panel lateral)
├── src/                         # Código del pipeline y de la Fase 2
│   ├── data_prep.py             # Descarga, limpieza, partición por paciente, características
│   ├── train.py                 # Entrenamiento, umbral F2 y guardado de artefactos
│   ├── predict.py               # Inferencia individual, por lotes (CSV) y explicabilidad
│   ├── clinica.py               # Vocabulario clínico (códigos UCI → texto en español)
│   ├── firebase_service.py      # Persistencia de pacientes (Firestore o copia local)
│   ├── pdf_report.py            # Informe clínico PDF por paciente
│   ├── generar_graficos_ppt.py  # 7 gráficos PNG (300 DPI) para la presentación
│   └── generar_ppt_eft.py       # Presentación EFT (.pptx) a partir de los gráficos
├── tests/                       # Pruebas automatizadas (pytest): pipeline y app
├── models/                      # Artefactos generados por src/train.py
├── data/
│   ├── raw/                     # Dataset original de UCI (se descarga; no versionado)
│   ├── ejemplos/                # CSV de ejemplo para la carga por lotes y la demo
│   └── control_horas_semana12.json
├── docs/                        # Guía de defensa y guion de la presentación
├── evidencia/                   # Entregables para la defensa
│   ├── graficos_ppt/            # 7 gráficos PNG generados por generar_graficos_ppt.py
│   ├── pruebas/                 # Salida de terminal: pruebas automatizadas y predicción por lotes
│   ├── capturas/                # Capturas de la app (ver nota en "Evidencias")
│   └── Presentacion_EFT_SCY1102.pptx
├── notebooks/                   # Gestion_Proyecto_Datos (alineado con src/) y notebook didáctico
├── trabajos_semestres/          # Copia entregable del trabajo del semestre (código, docs, evidencia y modelo)
├── .streamlit/config.toml       # Tema claro de la app
├── requirements.txt
├── firestore.rules              # Reglas de seguridad de Firestore (opcional)
├── 1_instalar_todo.bat          # Windows: instala venv + dependencias, entrena si falta y corre pytest
├── 2_abrir_app.bat              # Windows: abre la aplicación web
├── 3_reentrenar_modelo.bat      # Windows: reentrena el modelo y actualiza las métricas
└── run.sh                       # Equivalente para Linux / macOS
```

Archivos locales que no se versionan: `firebase_credentials.json` (credenciales de Firestore, opcional) y `data/fase2_pacientes.json` (copia local de pacientes).

## Evidencias

**Pruebas automatizadas** (`venv\Scripts\python.exe -m pytest -v`, salida completa en [`evidencia/pruebas/pytest_resultados.txt`](evidencia/pruebas/pytest_resultados.txt)):

```
======================= 109 passed in 78.40s (0:01:18) ========================
```

**Predicción por lotes** (`python -m src.predict data/ejemplos/ejemplo_lote.csv`, salida en [`evidencia/pruebas/prediccion_lote_salida.txt`](evidencia/pruebas/prediccion_lote_salida.txt)):

```
riesgo
Alto     26
Medio    22
Bajo      2
```

**Capturas de la app** (generadas con Playwright sobre `streamlit run`, en [`evidencia/capturas/`](evidencia/capturas/)):

- `01_pantalla_acceso.png`: selección de rol.
- `02_dashboard_jefe_clinico.png`: vista de Jefatura clínica (KPIs, asignación y auditoría).
- `03_vista_trabajador_postalta.png`: vista del Trabajador Post-Alta (pacientes asignados).

**Copia del trabajo:** `trabajos_semestres/` reúne el código, pruebas, notebooks, documentos, evidencia y modelo entrenado. Es una copia: si cambias algo en la raíz, hay que replicarlo ahí.

## Pruebas y gráficos

```bash
python -m pytest                     # pipeline (ICD-9, partición sin fuga, predicción) y app
python src/generar_graficos_ppt.py   # gráficos de la presentación en evidencia/graficos_ppt/
python src/generar_ppt_eft.py        # presentación EFT en evidencia/Presentacion_EFT_SCY1102.pptx
```

Ambos verifican sus cifras contra `models/metrics_report.json`.

## Instalación y ejecución paso a paso

Requisitos: **Python 3.11 o superior** (las versiones fijadas de numpy 2.4 no se instalan en 3.10) e internet
(solo la primera vez, para instalar dependencias y descargar el dataset).

### Opción A: doble clic en Windows (tres scripts en la raíz del proyecto)

| Archivo | Cuándo usarlo | Qué hace |
|---|---|---|
| **`1_instalar_todo.bat`** | Una vez, en un computador nuevo (o tras cambiar `requirements.txt`) | Verifica Python en el PATH, crea `venv` si no existe, actualiza `pip`, instala `requirements.txt`, entrena el modelo si falta `models/*.joblib` y ejecuta `python -m pytest` |
| **`2_abrir_app.bat`** | Cada vez que quiera usar el sistema | Activa `venv` y abre la app (`streamlit run app/streamlit_app.py`) en http://localhost:8501 |
| **`3_reentrenar_modelo.bat`** | Para regenerar el modelo y las métricas | Activa `venv`, ejecuta `python src/train.py` e indica si terminó sin errores |

Si Python no está instalado, `1_instalar_todo.bat` explica cómo instalarlo (marcando "Add Python to PATH").
Si se abre `2_abrir_app.bat` o `3_reentrenar_modelo.bat` sin haber instalado, avisan que primero se ejecute el 1.

**Linux / macOS:** `./run.sh`

### Opción B: manual

```bash
# 1. Entorno virtual
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 2. Dependencias
pip install -r requirements.txt

# 3. Entrenar (descarga el dataset a data/raw/ y guarda artefactos en models/)
python -m src.train

# 4. Abrir la aplicación (http://localhost:8501)
streamlit run app/streamlit_app.py
```

El entrenamiento tarda ~1 minuto y es determinista.

## La aplicación

Tema claro (`.streamlit/config.toml`) y navegación en el panel lateral con 4 vistas:

1. **Inicio:** propósito del sistema, 3 indicadores clave (Recall, umbral, cohorte) y guía rápida.
2. **Evaluación Individual:** las 6 variables de mayor impacto a la vista y el resto en un panel desplegable →
   probabilidad, nivel de riesgo con recomendación y las variables que más influyeron (valores de Shapley de XGBoost).
3. **Predicción por Lotes:** sube un CSV (`data/ejemplos/ejemplo_lote.csv` sirve de plantilla o el `diabetic_data.csv` original),
   resumen en 3 tarjetas, tabla priorizada y descarga de resultados.
4. **Métricas y Auditoría:** matriz de confusión y curva Precision-Recall según el umbral, comparación con el
   `DummyClassifier`, importancia global de variables y auditoría de equidad por raza y edad. Los títulos de los
   gráficos se calculan con los datos, así que siempre coinciden con lo que se ve.

**Ayudas:** cada campo del formulario y cada métrica clave traen una explicación breve (ícono «i» o ⓘ al pasar el mouse).

**Niveles de riesgo** (según el umbral optimizado *u*), siempre con color, símbolo y texto para que se distingan sin depender del color:
**▲ Alto** ≥ *u* · **● Medio** entre *u*/2 y *u* · **✓ Bajo** < *u*/2. El Recall se marca ✓ si cumple la meta (≥ 75 %) y ▲ si queda por debajo.

## Auditoría de equidad

`models/metrics_report.json` (clave `auditoria_equidad`) incluye, para el conjunto de test y el umbral óptimo,
Recall, tasa de falsos negativos (FNR) y tasa de alerta por `race` y `age`. Resultado: el Recall es muy parecido entre
razas (brecha ≈ 2 puntos entre grupos con muestra suficiente) y varía más por edad (≈ 26 puntos; el Recall más bajo está entre los 30 y los 60 años).
Los grupos con menos de 30 casos reales se marcan como `muestra_pequena`.
Para recalcularla sin reentrenar: `python -m src.train --solo-equidad`.

## Diagnóstico principal: cómo leer «410 · Enfermedades circulatorias»

En la app y en los informes PDF, el diagnóstico principal aparece como **código · grupo**, por ejemplo
`410 · Enfermedades circulatorias`:

- **410** es el **código ICD-9-CM** del diagnóstico principal de la hospitalización (columna `diag_1` del dataset).
  ICD-9-CM es la Clasificación Internacional de Enfermedades, 9.ª revisión, que usaban los hospitales de EE. UU.
  entre 1999 y 2008. Cada número identifica una enfermedad concreta: 410 = infarto agudo al miocardio,
  401 = hipertensión esencial, 428 = insuficiencia cardiaca, 250.xx = diabetes mellitus.
- **Enfermedades circulatorias** es el **grupo clínico** al que pertenece ese código. El modelo no usa los cientos de
  códigos sueltos (habría muy pocos casos por código), sino 9 grupos más «Desconocido» (`src/data_prep.py`,
  `GRUPOS_ICD9`). Ese grupo es la variable `diag_1_grupo` que entra al modelo.

| Grupo | Códigos ICD-9 | Ejemplos |
|---|---|---|
| Circulatorio | 390-459, 785 | 401 hipertensión, 410 infarto, 414 cardiopatía coronaria, 428 insuficiencia cardiaca |
| Respiratorio | 460-519, 786 | 486 neumonía, 491-496 EPOC, 493 asma |
| Digestivo | 520-579, 787 | 558 gastroenteritis, 574 colelitiasis, 578 hemorragia digestiva |
| Diabetes | 250.xx | 250.02 diabetes tipo 2 descompensada, 250.13 cetoacidosis |
| Lesiones | 800-999 | 820 fractura de cadera, 996 complicaciones de dispositivos |
| Musculoesquelético | 710-739 | 715 artrosis, 722 hernia discal |
| Genitourinario | 580-629, 788 | 584 insuficiencia renal aguda, 599 infección urinaria |
| Neoplasias | 140-239 | 162 cáncer de pulmón, 218 mioma uterino |
| Otro | resto (incluye códigos V y E) | 682 celulitis, 276 trastornos hidroelectrolíticos, V57 rehabilitación |
| Desconocido | sin dato (`?`) | — |

Así, `401 · Enfermedades circulatorias` significa: «el diagnóstico principal fue hipertensión esencial (código 401),
que el modelo trata dentro del grupo circulatorio». En el formulario de evaluación individual se ingresa el código
(por ejemplo `428` o `250.13`) y la app muestra a qué grupo corresponde; la tabla completa también está en la app,
en el panel desplegable «Guía de grupos ICD-9».

## Uso por línea de comandos

```bash
python -m src.predict data/ejemplos/ejemplo_lote.csv resultados.csv
```

```python
from src.predict import predecir_individual, predecir_lote, explicar_prediccion
```

## Decisiones de diseño (prevención de data leakage)

- Se **excluyen** altas por fallecimiento u hospicio (`discharge_disposition_id` 11, 13, 14, 19, 20, 21): no pueden ser readmitidas.
- Partición 60/20/20 con `StratifiedGroupKFold` agrupando por `patient_nbr`: ningún paciente aparece en dos particiones (verificado con `assert`).
- Todo el preprocesamiento (imputación, escalado, one-hot, características) está dentro de un `Pipeline` de scikit-learn y se ajusta solo con train.
- `weight` (97 % nulos) se descarta; `A1Cresult` y `max_glu_serum` pasan a indicadores "examen realizado / no realizado".
- `diag_1` (ICD-9) se agrupa en 9 categorías clínicas más «Desconocido» (sin diagnóstico).
- Desbalance (11 % de positivos): `scale_pos_weight` en XGBoost; umbral elegido por **F2 en validación**; test evaluado una sola vez.

## Limitaciones

- Datos de 130 hospitales de EE. UU. (1999-2008): validar y recalibrar antes de cualquier uso fuera de contexto académico.
- Precision baja con Recall alto: ajuste el umbral en la vista Métricas y Auditoría según el costo del seguimiento intensivo.
- Herramienta de apoyo a la decisión; no sustituye el criterio clínico.

## Solución de problemas

| Síntoma | Solución |
|---|---|
| "No se encontró el modelo entrenado" | Ejecuta `python -m src.train` |
| Error de descarga | Descarga el ZIP de UCI manualmente y deja `diabetic_data.csv` en `data/raw/` |
| `ModuleNotFoundError: src` | Ejecuta los comandos desde la raíz del proyecto |
| `AttributeError: Can't get attribute '_RemainderColsList'` al cargar el modelo | Versiones distintas de scikit-learn. Usa las de `requirements.txt` (fijadas: `scikit-learn==1.5.2`) o reentrena con `3_reentrenar_modelo.bat` |
