# Predicción de readmisión hospitalaria en pacientes diabéticos

Modelo de Machine Learning (XGBoost) que estima la probabilidad de que un paciente diabético sea
**readmitido en menos de 30 días** tras el alta, con una aplicación web en español (Streamlit).

- **Dataset:** [Diabetes 130-US Hospitals (UCI)](https://archive.ics.uci.edu/dataset/296) · 101.766 encuentros, 1999-2008.
- **Objetivo clínico:** minimizar falsos negativos → se prioriza el **Recall** y el umbral se optimiza con **F2**.
- **Reproducibilidad:** `RANDOM_STATE = 42` en toda la cadena.

## Resultados (conjunto de test, 19.718 encuentros)

| Modelo | ROC-AUC | PR-AUC | Recall | Precision | F2 |
|---|---|---|---|---|---|
| **XGBoost** (umbral 0,414) | **0,675** | **0,227** | 77,5 % | 14,6 % | **0,417** |
| Regresión logística balanceada | 0,665 | 0,214 | 77,5 % | 14,3 % | 0,411 |
| DummyClassifier (base) | 0,500 | 0,111 | 100 % (alerta a todos) | 11,1 % | 0,384 |

> El poder predictivo es **moderado**: la mayoría de las alertas son falsos positivos (precision ≈ 15 %).
> Es una ayuda para priorizar seguimiento, no un diagnóstico. Detalle completo en `models/metrics_report.json`.

## Estructura

```
.
├── app/streamlit_app.py     # Interfaz web (3 pestañas)
├── src/
│   ├── data_prep.py         # Descarga, limpieza, partición por paciente, características
│   ├── train.py             # Entrenamiento, umbral F2 y guardado de artefactos
│   └── predict.py           # Inferencia individual, por lotes (CSV) y explicabilidad
├── models/                  # Artefactos generados por train.py
├── data/                    # data/raw (dataset descargado) y ejemplo_lote.csv
├── requirements.txt
├── run.bat / run.sh         # Lanzadores de un clic
└── *.ipynb                  # Notebooks originales de estudio
```

## Instalación y ejecución paso a paso

Requisitos: **Python 3.10 o superior** e internet (solo la primera vez, para descargar el dataset).

### Opción A: un clic

- **Windows:** doble clic en `run.bat`.
- **Linux / macOS:** `./run.sh`

El lanzador crea el entorno virtual, instala dependencias, entrena el modelo si aún no existe y abre la app.

### Opción B: manual

```bash
# 1. Entorno virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 2. Dependencias
pip install -r requirements.txt

# 3. Entrenar (descarga el dataset a data/raw/ y guarda artefactos en models/)
python -m src.train

# 4. Abrir la aplicación (http://localhost:8501)
streamlit run app/streamlit_app.py
```

El entrenamiento tarda ~1 minuto y es determinista.

## La aplicación

1. **Evaluación Clínica Individual:** formulario con los datos al alta → probabilidad, nivel de riesgo y
   las variables que más influyeron (valores de Shapley de XGBoost).
2. **Predicción por Lotes:** sube un CSV (`data/ejemplo_lote.csv` sirve de plantilla o el `diabetic_data.csv` original),
   calcula el riesgo de todos y descarga los resultados.
3. **Métricas y Gestión del Proyecto:** matriz de confusión interactiva según el umbral, curva Precision-Recall,
   comparación contra el `DummyClassifier`, **importancia global de variables**, **auditoría de equidad** por raza y edad,
   y resumen de decisiones y limitaciones.

**Niveles de riesgo** (según el umbral optimizado *u*): **Alto** ≥ *u* · **Medio** entre *u*/2 y *u* · **Bajo** < *u*/2.

## Auditoría de equidad

`models/metrics_report.json` (clave `auditoria_equidad`) incluye, para el conjunto de test y el umbral óptimo,
Recall, tasa de falsos negativos (FNR) y tasa de alerta por `race` y `age`. Resultado: el Recall es muy parecido entre
razas (brecha ≈ 2 puntos entre grupos con muestra suficiente) y varía más por edad (≈ 26 puntos; menor en menores de 60 años).
Los grupos con menos de 30 casos reales se marcan como `muestra_pequena`.
Para recalcularla sin reentrenar: `python -m src.train --solo-equidad`.

## Uso por línea de comandos

```bash
python -m src.predict data/ejemplo_lote.csv resultados.csv
```

```python
from src.predict import predecir_individual, predecir_lote, explicar_prediccion
```

## Decisiones de diseño (prevención de data leakage)

- Se **excluyen** altas por fallecimiento u hospicio (`discharge_disposition_id` 11, 13, 14, 19, 20, 21): no pueden ser readmitidas.
- Partición 60/20/20 con `StratifiedGroupKFold` agrupando por `patient_nbr`: ningún paciente aparece en dos particiones (verificado con `assert`).
- Todo el preprocesamiento (imputación, escalado, one-hot, características) está dentro de un `Pipeline` de scikit-learn y se ajusta solo con train.
- `weight` (97 % nulos) se descarta; `A1Cresult` y `max_glu_serum` pasan a indicadores "examen realizado / no realizado".
- `diag_1` (ICD-9) se agrupa en 9 categorías clínicas.
- Desbalance (11 % de positivos): `scale_pos_weight` en XGBoost; umbral elegido por **F2 en validación**; test evaluado una sola vez.

## Limitaciones

- Datos de 130 hospitales de EE. UU. (1999-2008): validar y recalibrar antes de cualquier uso fuera de contexto académico.
- Precision baja con Recall alto: ajuste el umbral en la pestaña 3 según el costo del seguimiento intensivo.
- Herramienta de apoyo a la decisión; no sustituye el criterio clínico.

## Solución de problemas

| Síntoma | Solución |
|---|---|
| "No se encontró el modelo entrenado" | Ejecuta `python -m src.train` |
| Error de descarga | Descarga el ZIP de UCI manualmente y deja `diabetic_data.csv` en `data/raw/` |
| `ModuleNotFoundError: src` | Ejecuta los comandos desde la raíz del proyecto |
