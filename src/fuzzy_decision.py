"""Módulo difuso: confianza del clasificador + novedad del caso."""

from __future__ import annotations

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


def _build_system():
    confidence = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "confidence")
    novelty = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "novelty")
    action = ctrl.Consequent(np.arange(0, 101, 1), "action")

    confidence["low"] = fuzz.trapmf(confidence.universe, [0, 0, 0.35, 0.55])
    confidence["medium"] = fuzz.trimf(confidence.universe, [0.35, 0.62, 0.82])
    confidence["high"] = fuzz.trapmf(confidence.universe, [0.68, 0.86, 1, 1])
    novelty["low"] = fuzz.trapmf(novelty.universe, [0, 0, 0.20, 0.42])
    novelty["medium"] = fuzz.trimf(novelty.universe, [0.20, 0.50, 0.78])
    novelty["high"] = fuzz.trapmf(novelty.universe, [0.58, 0.82, 1, 1])
    action["abstain"] = fuzz.trapmf(action.universe, [0, 0, 25, 45])
    action["review"] = fuzz.trimf(action.universe, [30, 52, 72])
    action["recommend"] = fuzz.trapmf(action.universe, [60, 78, 100, 100])

    rules = [
        ctrl.Rule(confidence["high"] & novelty["low"], action["recommend"]),
        ctrl.Rule(confidence["high"] & novelty["medium"], action["review"]),
        ctrl.Rule(confidence["medium"] & novelty["low"], action["review"]),
        ctrl.Rule(confidence["medium"] & novelty["medium"], action["review"]),
        ctrl.Rule(confidence["low"], action["abstain"]),
        ctrl.Rule(novelty["high"], action["abstain"]),
    ]
    return ctrl.ControlSystem(rules)


def decide(confidence_value: float, novelty_value: float) -> dict:
    """Return a fuzzy action score and an interpretable decision category.

    `novelty_value` is scaled to [0, 1], where 1 is far from training cases.
    Thresholds are initial design assumptions and must be discussed/validated.
    """
    sim = ctrl.ControlSystemSimulation(_build_system())
    sim.input["confidence"] = float(np.clip(confidence_value, 0, 1))
    sim.input["novelty"] = float(np.clip(novelty_value, 0, 1))
    sim.compute()
    score = float(sim.output["action"])
    if score >= 68:
        category = "recommend"
        explanation = "La predicción tiene confianza alta y el caso se parece al dominio observado."
    elif score >= 43:
        category = "review"
        explanation = "La recomendación requiere verificación de una persona con conocimiento agronómico."
    else:
        category = "abstain"
        explanation = "El sistema se abstiene: la confianza es baja o el caso está fuera del dominio observado."
    return {"fuzzy_score": score, "decision": category, "explanation": explanation}
