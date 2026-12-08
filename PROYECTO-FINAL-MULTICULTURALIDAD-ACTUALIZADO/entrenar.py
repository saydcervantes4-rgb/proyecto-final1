"""Entrena y valida el modelo de vitalidad lingüística. Ejecuta: python entrenar.py"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from datos import BASE_PERFIL, CARPETA, VARIABLES, tabla_lenguas

warnings.filterwarnings("ignore")
SEMILLA = 42


def crear_rf():
    return RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=3,
                                  class_weight="balanced_subsample", random_state=SEMILLA, n_jobs=1)


def crear_logistica():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))


def validar(modelo_fn, x, y, repeticiones=20):
    """Validación cruzada estratificada de 5 pliegues repetida; promedia las métricas por pliegue."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeticiones, random_state=SEMILLA)
    acc, bal, f1, auc = [], [], [], []
    for entrena, prueba in cv.split(x, y):
        m = modelo_fn().fit(x.iloc[entrena], y.iloc[entrena])
        pred = m.predict(x.iloc[prueba])
        acc.append(accuracy_score(y.iloc[prueba], pred))
        bal.append(balanced_accuracy_score(y.iloc[prueba], pred))
        f1.append(f1_score(y.iloc[prueba], pred, average="macro"))
        auc.append(roc_auc_score(y.iloc[prueba], m.predict_proba(x.iloc[prueba])[:, 1]))
    return {"accuracy": float(np.mean(acc)), "accuracy_ds": float(np.std(acc)),
            "accuracy_balanceada": float(np.mean(bal)), "f1_macro": float(np.mean(f1)), "auc": float(np.mean(auc))}


def prob_fuera_de_muestra(modelo_fn, x, y, repeticiones=20):
    """Probabilidad de disminución de cada lengua cuando NO participa en el entrenamiento."""
    acumulada = np.zeros(len(x))
    for r in range(repeticiones):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA + r)
        acumulada += cross_val_predict(modelo_fn(), x, y, cv=cv, method="predict_proba")[:, 1]
    return acumulada / repeticiones


def main():
    datos = tabla_lenguas()
    x = datos[VARIABLES].copy()
    medianas = x.median()
    x = x.fillna(medianas)
    y = datos["disminuye"]

    rf = validar(crear_rf, x, y)
    logistica = validar(crear_logistica, x, y)
    mayoritaria = float(max(y.mean(), 1 - y.mean()))

    prob = prob_fuera_de_muestra(crear_rf, x, y)
    pred_oof = (prob >= 0.5).astype(int)
    matriz = confusion_matrix(y, pred_oof, labels=[0, 1])

    modelo = crear_rf().fit(x, y)
    importancias = dict(sorted(zip(VARIABLES, map(float, modelo.feature_importances_)), key=lambda p: -p[1]))

    # Perfiles de vitalidad (KMeans sobre la estructura demográfica)
    escala = StandardScaler().fit(datos[BASE_PERFIL].fillna(datos[BASE_PERFIL].median()))
    z = escala.transform(datos[BASE_PERFIL].fillna(datos[BASE_PERFIL].median()))
    km = KMeans(n_clusters=4, n_init=20, random_state=SEMILLA).fit(z)
    datos["cluster"] = km.labels_
    orden = (datos.groupby("cluster")["pct_ninos"].median() - datos.groupby("cluster")["pct_mayores"].median()).sort_values()
    nombres = ["Perfil 1 · Muy envejecida", "Perfil 2 · Envejecida", "Perfil 3 · Intermedia", "Perfil 4 · Joven y numerosa"]
    mapa = {int(c): nombres[i] for i, c in enumerate(orden.index)}
    datos["perfil"] = datos["cluster"].map(mapa)
    perfiles = (datos.groupby("perfil").agg(
        lenguas=("lengua", "size"), disminuyen=("disminuye", "sum"),
        pct_disminuyen=("disminuye", lambda s: float(s.mean() * 100)),
        mediana_hablantes_2020=("pob_2020", "median"), pct_ninos=("pct_ninos", "median"),
        pct_mayores=("pct_mayores", "median"), pct_sin_espanol=("pct_sin_espanol", "median"))
        .reset_index().round(1).to_dict("records"))

    datos["prob_disminuye"] = prob
    datos["pred_disminuye"] = pred_oof
    datos[["k", "lengua", "familia", "perfil", "prob_disminuye", "pred_disminuye"]].to_csv(
        CARPETA / "predicciones_lenguas.csv", index=False, encoding="utf-8")

    resumen = {
        "lenguas": int(len(datos)), "disminuyen": int(y.sum()), "no_disminuyen": int((1 - y).sum()),
        "validacion": "validación cruzada estratificada de 5 pliegues repetida 20 veces",
        "random_forest": rf, "regresion_logistica": logistica, "accuracy_mayoritaria": mayoritaria,
        "aciertos_oof": int((pred_oof == y).sum()), "matriz": matriz.tolist(),
        "importancias": importancias, "perfiles": perfiles, "medianas": {k: float(v) for k, v in medianas.items()},
    }
    (CARPETA / "metricas.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    joblib.dump({"modelo": modelo, "variables": VARIABLES, "medianas": medianas.to_dict()},
                CARPETA / "modelo_lenguas.pkl", compress=3)

    print(f"Lenguas analizadas: {len(datos)} ({resumen['disminuyen']} disminuyen entre 2015 y 2020)")
    print(f"Random Forest      -> accuracy {rf['accuracy']:.2%} ± {rf['accuracy_ds']:.2%} | balanceada {rf['accuracy_balanceada']:.2%} | F1 macro {rf['f1_macro']:.3f} | AUC {rf['auc']:.3f}")
    print(f"Regresión logística-> accuracy {logistica['accuracy']:.2%} | AUC {logistica['auc']:.3f}")
    print(f"Clase mayoritaria  -> accuracy {mayoritaria:.2%}")
    print("Matriz de confusión (fuera de muestra):", matriz.tolist())
    print("Variables más importantes:", list(importancias.items())[:4])
    for p in perfiles:
        print(p)
    print("Exportados: modelo_lenguas.pkl, metricas.json y predicciones_lenguas.csv")


if __name__ == "__main__":
    main()
