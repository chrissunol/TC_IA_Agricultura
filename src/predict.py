"""Predice un cultivo y modula la salida con el módulo difuso."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

from .fuzzy_decision import decide


def main():
    parser = argparse.ArgumentParser()
    for name in ["n", "p", "k", "temperature", "humidity", "ph", "rainfall"]:
        parser.add_argument(f"--{name}", type=float, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    bundle = joblib.load(root / "models" / "crop_model.joblib")
    data = pd.DataFrame([{
        "N": args.n, "P": args.p, "K": args.k, "temperature": args.temperature,
        "humidity": args.humidity, "ph": args.ph, "rainfall": args.rainfall,
    }])
    features = bundle["features"]
    model = bundle["model"]
    probabilities = model.predict_proba(data[features])[0]
    best = int(np.argmax(probabilities))
    confidence = float(probabilities[best])

    # Novedad basada en distancia a los puntos de entrenamiento guardados.
    train = pd.read_csv(root / "models" / "train_reference.csv")
    x_train = train[bundle["all_features"]].apply(pd.to_numeric, errors="coerce").fillna(
        train[bundle["all_features"]].median(numeric_only=True))
    scaler = MinMaxScaler().fit(x_train)
    scaled_train = scaler.transform(x_train)
    nn = NearestNeighbors(n_neighbors=2).fit(scaled_train)
    distance_train = nn.kneighbors(scaled_train)[0][:, 1]
    distance_case = nn.kneighbors(scaler.transform(data[bundle["all_features"]]))[0][0, 0]
    q95 = float(np.quantile(distance_train, 0.95))
    novelty = float(np.clip(distance_case / max(q95, 1e-9), 0, 1))
    fuzzy = decide(confidence, novelty)
    print({"crop": str(bundle["classes"][best]), "confidence": confidence,
           "novelty": novelty, **fuzzy})


if __name__ == "__main__":
    main()
