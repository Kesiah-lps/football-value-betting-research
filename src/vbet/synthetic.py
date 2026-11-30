"""Cotes SIMULÉES pour tester la mécanique quand les vraies cotes ne sont pas disponibles.

Deux marchés fictifs, construits sur de vrais résultats :
  - « informé » : le marché connaît la force des équipes mieux que notre modèle (ajustement qui inclut la
    saison entière, donc le futur). C'est le cas réaliste : le marché est plus fort que toi.
    Attendu : ROI ≈ −marge, CLV négatif.
  - « bruité » : le marché = notre modèle + erreurs aléatoires. Attendu : ROI et CLV positifs.
Ces cotes ne servent qu'à vérifier que le moteur mesure correctement ; elles ne prouvent rien sur la réalité.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vbet.model import DixonColes


def _to_odds(p: np.ndarray, margin: float) -> np.ndarray:
    return np.maximum(1 / (p * (1 + margin)), 1.01)


def add_synthetic_odds(pred: pd.DataFrame, kind: str = "informed", seed: int = 0,
                       noise: float = 0.25) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pred.copy()
    if kind == "informed":
        P = np.zeros((len(d), 3))
        for (lg, season), g in d.groupby(["league", "season"]):
            prev = pred[(pred["league"] == lg) & (pred["date"] < g["date"].min())].tail(380)
            mdl = DixonColes(xi=0.0, ridge=0.01).fit(pd.concat([prev, g]))  # voit la saison entière
            for j, r in zip(np.where(d.index.isin(g.index))[0], g.itertuples()):
                pr = mdl.predict(r.home, r.away)
                P[j] = [pr["p_h"], pr["p_d"], pr["p_a"]]
    elif kind == "noisy":
        base = d[["p_h", "p_d", "p_a"]].to_numpy(float)
        logit = np.log(base) + rng.normal(0, noise, base.shape)
        P = np.exp(logit) / np.exp(logit).sum(1, keepdims=True)
    else:
        raise ValueError(kind)
    # la clôture intègre de l'information : pour le marché bruité, elle se rapproche du modèle
    close = P if kind == "informed" else 0.5 * P + 0.5 * d[["p_h", "p_d", "p_a"]].to_numpy(float)
    logit = np.log(P) + rng.normal(0, 0.05, P.shape)  # la pré-clôture est un peu moins précise
    pre = np.exp(logit) / np.exp(logit).sum(1, keepdims=True)
    for src, probs, margin in [("ps", pre, 0.025), ("avg", pre, 0.05), ("max", pre, 0.01), ("b365", pre, 0.055),
                               ("psc", close, 0.025), ("avgc", close, 0.05)]:
        o = _to_odds(probs, margin)
        for i, k in enumerate("hda"):
            d[f"{src}_{k}"] = o[:, i]
    return d
