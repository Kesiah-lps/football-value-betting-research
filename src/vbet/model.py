"""Modèle de Dixon & Coles (1997) — probabilités 1X2 à partir de la force des équipes.

Buts domicile ~ Poisson(λ), buts extérieur ~ Poisson(μ) avec
  log λ = attaque_dom + défense_ext + avantage_domicile
  log μ = attaque_ext + défense_dom
+ correction ρ des petits scores (0-0, 1-0, 0-1, 1-1) et pondération temporelle w = exp(−ξ·jours)
(les matchs récents comptent plus). Une pénalité ridge stabilise les équipes avec peu de matchs.

Estimation en deux temps (rapide) : paramètres Poisson par L-BFGS avec gradient analytique, puis ρ.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

MAX_GOALS = 10


@dataclass
class DixonColes:
    xi: float = 0.0019          # décroissance temporelle par jour (demi-vie ≈ 1 an)
    ridge: float = 0.02         # pénalité L2 sur attaque/défense
    teams: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    n_matches: dict = field(default_factory=dict)

    def fit(self, matches: pd.DataFrame, ref_date: pd.Timestamp | None = None) -> "DixonColes":
        m = matches.dropna(subset=["hg", "ag"])
        ref_date = ref_date or m["date"].max()
        teams = sorted(set(m["home"]) | set(m["away"]))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        h = m["home"].map(idx).to_numpy()
        a = m["away"].map(idx).to_numpy()
        hg, ag = m["hg"].to_numpy(float), m["ag"].to_numpy(float)
        days = (ref_date - m["date"]).dt.days.to_numpy(float)
        w = np.exp(-self.xi * np.clip(days, 0, None))

        def nll(theta):
            att, dfn, home = theta[:n], theta[n:2 * n], theta[-1]
            ll_ = att[h] + dfn[a] + home
            lm_ = att[a] + dfn[h]
            lam, mu = np.exp(ll_), np.exp(lm_)
            val = -np.sum(w * (hg * ll_ - lam + ag * lm_ - mu)) + self.ridge * (att @ att + dfn @ dfn)
            gl, gm = -w * (hg - lam), -w * (ag - mu)
            g = np.zeros_like(theta)
            np.add.at(g, h, gl); np.add.at(g, a, gm)                  # attaque
            np.add.at(g, n + a, gl); np.add.at(g, n + h, gm)          # défense
            g[:n] += 2 * self.ridge * att
            g[n:2 * n] += 2 * self.ridge * dfn
            g[-1] = gl.sum()
            return val, g

        x0 = np.zeros(2 * n + 1); x0[-1] = 0.25
        res = minimize(nll, x0, jac=True, method="L-BFGS-B")
        th = res.x
        att, dfn, home = th[:n], th[n:2 * n], th[-1]
        lam = np.exp(att[h] + dfn[a] + home)
        mu = np.exp(att[a] + dfn[h])

        def nll_rho(rho):
            tau = _tau(hg, ag, lam, mu, rho)
            if np.any(tau <= 0):
                return 1e10
            return -np.sum(w * np.log(tau))

        rho = minimize_scalar(nll_rho, bounds=(-0.2, 0.2), method="bounded").x
        self.teams = teams
        self.params = {"attack": dict(zip(teams, att)), "defense": dict(zip(teams, dfn)), "home": float(home),
                       "rho": float(rho), "converged": bool(res.success)}
        self.n_matches = pd.concat([m["home"], m["away"]]).value_counts().to_dict()
        return self

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        A, D = self.params["attack"], self.params["defense"]
        lam = np.exp(A.get(home, 0) + D.get(away, 0) + self.params["home"])
        mu = np.exp(A.get(away, 0) + D.get(home, 0))
        return float(lam), float(mu)

    def score_matrix(self, home: str, away: str) -> np.ndarray:
        lam, mu = self.expected_goals(home, away)
        g = np.arange(MAX_GOALS + 1)
        M = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
        rho = self.params["rho"]
        M[0, 0] *= 1 - lam * mu * rho
        M[0, 1] *= 1 + lam * rho
        M[1, 0] *= 1 + mu * rho
        M[1, 1] *= 1 - rho
        return M / M.sum()

    def predict(self, home: str, away: str) -> dict:
        M = self.score_matrix(home, away)
        lam, mu = self.expected_goals(home, away)
        tot = np.add.outer(np.arange(MAX_GOALS + 1), np.arange(MAX_GOALS + 1))
        return {"p_h": float(np.tril(M, -1).sum()), "p_d": float(np.trace(M)), "p_a": float(np.triu(M, 1).sum()),
                "p_over25": float(M[tot > 2.5].sum()), "xg_h": lam, "xg_a": mu,
                "known_h": self.n_matches.get(home, 0), "known_a": self.n_matches.get(away, 0)}


def _tau(x, y, lam, mu, rho):
    t = np.ones_like(lam)
    t = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + mu * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


def walk_forward(matches: pd.DataFrame, window_days: int = 1100, refit_days: int = 7, xi: float = 0.0019,
                 ridge: float = 0.02, min_train: int = 300, progress=None) -> pd.DataFrame:
    """Prédictions hors échantillon : pour chaque bloc de `refit_days`, le modèle est ajusté UNIQUEMENT
    sur les matchs joués avant le début du bloc (fenêtre glissante), par championnat."""
    out = []
    for lg, g in matches.groupby("league", sort=False):
        g = g.sort_values("date", kind="stable")
        start = g["date"].min() + pd.Timedelta(days=200)
        blocks = pd.date_range(start.normalize(), g["date"].max() + pd.Timedelta(days=refit_days), freq=f"{refit_days}D")
        for i, b0 in enumerate(blocks[:-1]):
            b1 = blocks[i + 1]
            target = g[(g["date"] >= b0) & (g["date"] < b1)]
            if target.empty:
                continue
            train = g[(g["date"] < b0) & (g["date"] >= b0 - pd.Timedelta(days=window_days))].dropna(subset=["hg"])
            if len(train) < min_train:
                continue
            mdl = DixonColes(xi=xi, ridge=ridge).fit(train, ref_date=b0)
            for r in target.itertuples():
                p = mdl.predict(r.home, r.away)
                out.append({"idx": r.Index, **p, "fit_date": b0, "train_n": len(train)})
            if progress:
                progress(lg, b0)
    pred = pd.DataFrame(out).set_index("idx")
    return matches.join(pred, how="inner")


def naive_probs(matches: pd.DataFrame, window: int = 1000) -> pd.DataFrame:
    """Référence naïve : fréquences historiques H/D/A des `window` derniers matchs (sans regarder le futur)."""
    r = matches["result"]
    out = {}
    for k in "HDA":
        s = (r == k).astype(float).where(r.notna())
        out[f"n_{k.lower()}"] = s.shift(1).rolling(window, min_periods=50).mean()
    return pd.DataFrame(out, index=matches.index)
