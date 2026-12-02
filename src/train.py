"""Entrena, compara, optimiza y guarda artefactos reproducibles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                    train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .genetic_selection import genetic_feature_selection

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"
SEED = 42


def _pipeline(estimator, scale=False):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", estimator))
    return Pipeline(steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/Crop_recommendation.csv")
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--generations", type=int, default=8)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_path = (root / args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"No se encontró {data_path}. Consulte el README.")
    df = pd.read_csv(data_path)
    missing_columns = set(FEATURES + [TARGET]) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Faltan columnas esperadas: {sorted(missing_columns)}")
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    y = df[TARGET].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    models = {
        "SVM": _pipeline(SVC(C=3, kernel="rbf", probability=True,
                              class_weight="balanced", random_state=SEED), scale=True),
        "RandomForest": _pipeline(RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
        )),
    }
    metrics = []
    for name, model in models.items():
        cv_f1 = cross_val_score(model, X_train, y_train, cv=cv,
                                scoring="f1_macro", n_jobs=-1)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics.append({"model": name, "cv_f1_macro_mean": float(cv_f1.mean()),
                        "cv_f1_macro_std": float(cv_f1.std()),
                        "test_accuracy": float(accuracy_score(y_test, pred)),
                        "test_f1_macro": float(f1_score(y_test, pred, average="macro")),
                        "test_precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
                        "test_recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0))})

    mask, ga_fitness = genetic_feature_selection(
        X_train, y_train, seed=SEED, population_size=args.population,
        generations=args.generations
    )
    selected = [col for col, keep in zip(FEATURES, mask) if keep]
    optimized = _pipeline(RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
    ))
    optimized.fit(X_train[selected], y_train)
    optimized_pred = optimized.predict(X_test[selected])
    metrics.append({"model": "GA_RandomForest", "cv_f1_macro_mean": ga_fitness,
                    "cv_f1_macro_std": None,
                    "test_accuracy": float(accuracy_score(y_test, optimized_pred)),
                    "test_f1_macro": float(f1_score(y_test, optimized_pred, average="macro")),
                    "test_precision_macro": float(precision_score(y_test, optimized_pred, average="macro", zero_division=0)),
                    "test_recall_macro": float(recall_score(y_test, optimized_pred, average="macro", zero_division=0))})

    output = root / "outputs"
    models_dir = root / "models"
    output.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(output / "metrics.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "selected_features.json").write_text(
        json.dumps({"features": selected, "ga_train_cv_f1_macro": ga_fitness}, indent=2), encoding="utf-8")
    (output / "classification_report.txt").write_text(
        classification_report(y_test, optimized_pred, zero_division=0), encoding="utf-8")
    joblib.dump({"model": optimized, "features": selected,
                 "all_features": FEATURES, "classes": sorted(y.unique())},
                models_dir / "crop_model.joblib")
    X_train.to_csv(models_dir / "train_reference.csv", index=False)
    ConfusionMatrixDisplay.from_predictions(y_test, optimized_pred, xticks_rotation="vertical",
                                           cmap="Blues", colorbar=False)
    plt.tight_layout()
    plt.savefig(output / "confusion_matrix.png", dpi=180)
    plt.close()
    print(metrics_df.to_string(index=False))
    print(f"\nVariables elegidas por GA: {selected}")
    print(f"Artefactos guardados en {output}")


if __name__ == "__main__":
    main()
