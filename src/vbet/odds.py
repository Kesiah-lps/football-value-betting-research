"""Cotes ↔ probabilités.

Probabilité implicite brute : 1 / cote. La somme des trois issues dépasse 1 : l'excédent est la marge
(« overround ») du bookmaker. Pour obtenir la probabilité « juste » du marché, on retire la marge :
  - proportionnelle : p_i = (1/c_i) / Σ(1/c_j)
  - puissance       : p_i = (1/c_i)^k avec k tel que Σ p_i = 1 (corrige le biais favori/outsider)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def overround(odds) -> np.ndarray:
    o = np.asarray(odds, float)
    return (1 / o).sum(axis=-1) - 1


def fair_probs(odds, method: str = "power") -> np.ndarray:
    o = np.atleast_2d(np.asarray(odds, float))
    inv = 1 / o
    out = np.full_like(inv, np.nan)
    for i, row in enumerate(inv):
        if np.isnan(row).any():
            continue
        if method == "proportional" or row.sum() <= 1:
            out[i] = row / row.sum()
        elif method == "power":
            f = lambda k: (row ** k).sum() - 1
            if row.max() >= 1 or f(25.0) > 0:      # cas dégénéré : repli proportionnel
                out[i] = row / row.sum()
            else:
                out[i] = row ** brentq(f, 1.0, 25.0)
        else:
            raise ValueError(method)
    return out if np.asarray(odds).ndim > 1 else out[0]


def edge(p_model: np.ndarray, odds: np.ndarray) -> np.ndarray:
    """Espérance de gain par euro misé : p × cote − 1."""
    return np.asarray(p_model) * np.asarray(odds) - 1


def kelly_fraction(p: np.ndarray, odds: np.ndarray) -> np.ndarray:
    """Fraction de bankroll de Kelly : (p·c − 1) / (c − 1), tronquée à 0."""
    p, o = np.asarray(p, float), np.asarray(odds, float)
    return np.clip((p * o - 1) / (o - 1), 0, None)
