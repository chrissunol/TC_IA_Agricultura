"""Algoritmo genético sencillo para selección wrapper de características."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


def genetic_feature_selection(
    X, y, *, seed=42, population_size=12, generations=8, cv_splits=3
):
    """Maximiza F1 macro promedio; todo el fitness se calcula en el train split."""
    rng = np.random.default_rng(seed)
    n_features = X.shape[1]
    if n_features < 2:
        raise ValueError("Se requieren al menos dos características.")
    population = rng.integers(0, 2, size=(population_size, n_features))
    for chromosome in population:
        if not chromosome.any():
            chromosome[int(rng.integers(0, n_features))] = 1
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    cache = {}

    def fitness(chromosome):
        mask = chromosome.astype(bool)
        if not mask.any():
            return 0.0
        key = tuple(mask.tolist())
        if key not in cache:
            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("classifier", RandomForestClassifier(
                    n_estimators=120, min_samples_leaf=1,
                    class_weight="balanced", random_state=seed, n_jobs=-1
                )),
            ])
            cache[key] = float(cross_val_score(
                model, X.iloc[:, mask], y, cv=cv, scoring="f1_macro", n_jobs=-1
            ).mean())
        return cache[key]

    for _ in range(generations):
        scores = np.array([fitness(c) for c in population])
        order = np.argsort(scores)[::-1]
        elites = population[order[:2]].copy()
        next_population = [elites[0], elites[1]]
        while len(next_population) < population_size:
            parents = population[rng.choice(order[:max(2, population_size // 2)], 2, replace=False)]
            cut = int(rng.integers(1, n_features))
            child = np.concatenate([parents[0, :cut], parents[1, cut:]]).copy()
            for j in range(n_features):
                if rng.random() < 1.0 / n_features:
                    child[j] = 1 - child[j]
            if not child.any():
                child[int(rng.integers(0, n_features))] = 1
            next_population.append(child)
        population = np.asarray(next_population)

    scores = np.array([fitness(c) for c in population])
    best = population[int(np.argmax(scores))].astype(bool)
    return best, float(np.max(scores))
