"""
Entrenamiento del pipeline de readmisión <30 días.

- Modelo final: XGBoost (con scale_pos_weight) dentro de un Pipeline de scikit-learn.
- Referencias: DummyClassifier y LogisticRegression (class_weight='balanced').
- El umbral de decisión se optimiza con F2 (beta=2, prioriza Recall) SOLO en validación.
- El conjunto de test se evalúa una única vez.

Artefactos en models/:
  model_pipeline.joblib, optimal_threshold.json, metrics_report.json,
  eval_predictions.csv (probabilidades de val/test para la app)
Además guarda data/ejemplos/ejemplo_lote.csv (50 pacientes de test para probar la carga por lotes).

Uso:  python -m src.train                  (entrena todo)
      python -m src.train --solo-equidad   (solo actualiza la auditoría de equidad, sin reentrenar)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # permite `python src/train.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, fbeta_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data_prep import (
    COLUMNAS_ENTRADA, RAIZ, RANDOM_STATE, cargar_datos, construir_preprocesador,
    particionar_por_paciente, preparar_dataset,
)

DIR_MODELOS = RAIZ / "models"
DIR_DATOS = RAIZ / "data"


def construir_modelos(y_train: np.ndarray) -> dict:
    # scale_pos_weight = negativos / positivos (calculado SOLO con train)
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"scale_pos_weight (train) = {spw:.2f}")
    return {
        "dummy": DummyClassifier(strategy="prior"),
        "logreg": LogisticRegression(
            class_weight="balanced", max_iter=2000, C=0.1, random_state=RANDOM_STATE),
        "xgboost": XGBClassifier(
            n_estimators=400, learning_rate=0.03, max_depth=4, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
            scale_pos_weight=spw, eval_metric="aucpr", tree_method="hist",
            n_jobs=-1, random_state=RANDOM_STATE),
    }


def umbral_optimo_f2(y_val, proba_val) -> tuple[float, float]:
    """Umbral que maximiza F2 (beta=2: el recall pesa 4x más que la precision)."""
    prec, rec, umbrales = precision_recall_curve(y_val, proba_val)
    p, r = prec[:-1], rec[:-1]  # el último punto no tiene umbral asociado
    f2 = 5 * p * r / (4 * p + r + 1e-12)
    i = int(np.argmax(f2))
    return float(umbrales[i]), float(f2[i])


def calcular_metricas(y_true, proba, umbral) -> dict:
    pred = (proba >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "umbral": round(float(umbral), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, pred, beta=2, zero_division=0)), 4),
        "matriz_confusion": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }


def auditoria_equidad(df_test: pd.DataFrame, y_true, proba, umbral: float,
                      min_positivos: int = 30) -> dict:
    """
    Auditoría rápida de equidad en test: Recall y tasa de falsos negativos (FNR)
    por `race` y `age`, al umbral óptimo. Grupos con pocos positivos se marcan
    como `muestra_pequena` (sus tasas son poco fiables) y no entran en la brecha.
    """
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= umbral).astype(int)
    rec_global = recall_score(y_true, pred, zero_division=0)
    out = {
        "umbral": round(float(umbral), 4),
        "min_positivos_para_confiar": min_positivos,
        "global": {"recall": round(float(rec_global), 4),
                   "tasa_falsos_negativos": round(1 - float(rec_global), 4)},
    }
    for col in ["race", "age"]:
        serie = df_test[col].fillna("Desconocido").astype(str).to_numpy()
        filas = []
        for grupo in sorted(set(serie)):
            m = serie == grupo
            pos = int(y_true[m].sum())
            tp = int(((pred == 1) & (y_true == 1) & m).sum())
            filas.append({
                "grupo": grupo, "n": int(m.sum()), "positivos": pos,
                "recall": round(tp / pos, 4) if pos else None,
                "tasa_falsos_negativos": round((pos - tp) / pos, 4) if pos else None,
                "tasa_alerta": round(float(pred[m].mean()), 4),
                "muestra_pequena": pos < min_positivos,
            })
        fiables = [f["recall"] for f in filas if not f["muestra_pequena"]]
        out[col] = {
            "grupos": filas,
            "brecha_recall_max_min": round(max(fiables) - min(fiables), 4) if len(fiables) > 1 else None,
        }
    return out


def solo_equidad() -> None:
    """Recalcula SOLO la auditoría de equidad con los artefactos ya entrenados (sin reentrenar)."""
    df = preparar_dataset(cargar_datos(), verbose=False)
    _, _, idx_test = particionar_por_paciente(df, verbose=False)
    ev = pd.read_csv(DIR_MODELOS / "eval_predictions.csv")
    test = ev[ev["split"] == "test"]
    y = df["target_readmission"].values[idx_test]
    if len(test) != len(y) or not (test["y_true"].to_numpy() == y).all():
        raise SystemExit("Los artefactos no coinciden con la partición actual. Ejecuta: python -m src.train")
    with open(DIR_MODELOS / "optimal_threshold.json", encoding="utf-8") as f:
        umbral = json.load(f)["umbral_optimo"]
    with open(DIR_MODELOS / "metrics_report.json", encoding="utf-8") as f:
        reporte = json.load(f)
    reporte["auditoria_equidad"] = auditoria_equidad(
        df.iloc[idx_test], y, test["proba_xgboost"].to_numpy(), umbral)
    with open(DIR_MODELOS / "metrics_report.json", "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)
    print("Auditoría de equidad actualizada en models/metrics_report.json")


def main() -> None:
    np.random.seed(RANDOM_STATE)
    df_raw = cargar_datos()
    df = preparar_dataset(df_raw)
    idx_train, idx_val, idx_test = particionar_por_paciente(df)

    X, y = df[COLUMNAS_ENTRADA], df["target_readmission"].values
    X_train, y_train = X.iloc[idx_train], y[idx_train]
    X_val, y_val = X.iloc[idx_val], y[idx_val]
    X_test, y_test = X.iloc[idx_test], y[idx_test]

    pipelines, umbrales, resultados = {}, {}, {}
    proba_val, proba_test = {}, {}
    for nombre, clf in construir_modelos(y_train).items():
        pipe = Pipeline([("prep", construir_preprocesador()), ("modelo", clf)])
        pipe.fit(X_train, y_train)  # el preprocesador también se ajusta solo con train
        proba_val[nombre] = pipe.predict_proba(X_val)[:, 1]
        proba_test[nombre] = pipe.predict_proba(X_test)[:, 1]

        umbral, _ = umbral_optimo_f2(y_val, proba_val[nombre])  # umbral solo con validación
        pipelines[nombre], umbrales[nombre] = pipe, umbral
        resultados[nombre] = {
            "validacion_umbral_0.5": calcular_metricas(y_val, proba_val[nombre], 0.5),
            "validacion_umbral_optimo": calcular_metricas(y_val, proba_val[nombre], umbral),
            "test": calcular_metricas(y_test, proba_test[nombre], umbral),
        }
        m = resultados[nombre]["test"]
        print(f"[{nombre:8s}] umbral={umbral:.3f} | TEST Recall={m['recall']:.3f} "
              f"Prec={m['precision']:.3f} F2={m['f2']:.3f} "
              f"ROC-AUC={m['roc_auc']:.3f} PR-AUC={m['pr_auc']:.3f}")

    # --- Artefactos ---
    DIR_MODELOS.mkdir(exist_ok=True)
    joblib.dump(pipelines["xgboost"], DIR_MODELOS / "model_pipeline.joblib")

    umbral_final = umbrales["xgboost"]
    with open(DIR_MODELOS / "optimal_threshold.json", "w", encoding="utf-8") as f:
        json.dump({"modelo": "xgboost", "umbral_optimo": umbral_final,
                   "criterio": "maximo F2 (beta=2) en validacion"}, f, indent=2)

    reporte = {
        "random_state": RANDOM_STATE,
        "modelo_final": "xgboost",
        "umbral_optimo": round(umbral_final, 4),
        "umbrales_por_modelo": {k: round(v, 4) for k, v in umbrales.items()},
        "datos": {
            "filas_excluidas_fallecimiento_hospicio": len(df_raw) - len(df),
            "filas": {"train": len(idx_train), "val": len(idx_val), "test": len(idx_test)},
            "prevalencia_target": round(float(y.mean()), 4),
        },
        "metricas_modelo_final_test": resultados["xgboost"]["test"],
        "comparacion_modelos": resultados,
        "auditoria_equidad": auditoria_equidad(
            df.iloc[idx_test], y_test, proba_test["xgboost"], umbral_final),
    }
    with open(DIR_MODELOS / "metrics_report.json", "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)

    # Probabilidades de val/test: la app las usa para matriz de confusión y curva PR.
    filas = []
    for split, yy, pp in [("val", y_val, proba_val), ("test", y_test, proba_test)]:
        d = pd.DataFrame({"split": split, "y_true": yy})
        for nombre in pp:
            d[f"proba_{nombre}"] = pp[nombre]
        filas.append(d)
    pd.concat(filas, ignore_index=True).to_csv(DIR_MODELOS / "eval_predictions.csv", index=False)

    # CSV de ejemplo para la pestaña de lotes (solo columnas de entrada).
    (DIR_DATOS / "ejemplos").mkdir(parents=True, exist_ok=True)
    X_test.sample(50, random_state=RANDOM_STATE).to_csv(DIR_DATOS / "ejemplos" / "ejemplo_lote.csv", index=False)

    print(f"\nArtefactos guardados en {DIR_MODELOS}")


if __name__ == "__main__":
    if "--solo-equidad" in sys.argv:
        solo_equidad()
    else:
        main()
