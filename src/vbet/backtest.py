"""Sélection des paris « value » et simulation historique.

Pour chaque match et chaque issue k ∈ {H, D, A} :
  p_k        = w · p_modèle + (1 − w) · p_marché_juste   (mélange optionnel avec le marché)
  edge_k     = p_k × cote_k − 1                           (espérance de gain par euro)
On parie (au plus une issue par match) si edge ≥ seuil, cote dans [min, max], équipes connues du modèle.
Mise : fraction de Kelly (× kelly_mult, plafonnée) ou mise fixe.

Indicateur clé : le CLV (closing line value) = p_clôture_juste × cote_prise − 1.
Battre régulièrement la cote de clôture est le meilleur signe d'un vrai avantage ; le ROI sur quelques
centaines de paris est dominé par la chance.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

from vbet.odds import fair_probs, kelly_fraction, overround

OUT = ["h", "d", "a"]
RES = {"h": "H", "d": "D", "a": "A"}


@dataclass
class BetConfig:
    odds_source: str = "avg"          # avg (moyenne marché) | max (meilleure cote) | ps (Pinnacle) | b365
    fr_margin: float | None = 0.08    # simule des cotes de bookmaker français (marge cible) ; None = cotes brutes
    market_source: str = "ps"         # cotes servant de « prix du marché » pour le mélange (ps, sinon avg)
    model_weight: float = 0.5         # w : 1 = modèle seul, 0 = marché seul
    min_edge: float = 0.05
    min_odds: float = 1.5
    max_odds: float = 6.0
    min_known_matches: int = 10       # nb de matchs des deux équipes dans la fenêtre du modèle
    staking: str = "kelly"            # kelly | flat
    kelly_mult: float = 0.25          # quart de Kelly
    max_stake_pct: float = 0.02       # jamais plus de 2 % de la bankroll sur un pari
    flat_stake_pct: float = 0.01
    bankroll: float = 1000.0
    outcomes: tuple = ("h", "d", "a")


def degrade_to_margin(odds: np.ndarray, target: float) -> np.ndarray:
    """Transforme des cotes en cotes de même probabilité relative mais avec une marge `target`
    (approximation des bookmakers agréés en France, dont les marges sont plus élevées)."""
    o = np.asarray(odds, float)
    fair = fair_probs(o, "proportional")
    return 1 / (fair * (1 + target))


def _odds(df: pd.DataFrame, src: str) -> np.ndarray:
    return df[[f"{src}_{k}" for k in OUT]].to_numpy(float, copy=True)


def market_probs(df: pd.DataFrame, src: str = "ps") -> np.ndarray:
    o = _odds(df, src)
    if src != "avg":  # repli sur la moyenne quand la source manque
        miss = np.isnan(o).any(axis=1)
        o[miss] = _odds(df, "avg")[miss]
    return fair_probs(o, "power")


def closing_probs(df: pd.DataFrame) -> np.ndarray:
    o = _odds(df, "psc")
    for alt in ("avgc", "b365c"):
        miss = np.isnan(o).any(axis=1)
        if miss.any():
            o[miss] = _odds(df, alt)[miss]
    return fair_probs(o, "power")


def select_bets(df: pd.DataFrame, cfg: BetConfig) -> pd.DataFrame:
    """Candidats (une ligne par pari retenu), sans mise : la mise dépend de la bankroll courante."""
    d = df.copy()
    odds = _odds(d, cfg.odds_source)
    if cfg.fr_margin is not None:
        odds = degrade_to_margin(odds, cfg.fr_margin)
    pm = d[["p_h", "p_d", "p_a"]].to_numpy(float)
    pk = market_probs(d, cfg.market_source)
    pk = np.where(np.isnan(pk), pm, pk)  # sans cote de marché, modèle seul
    p = cfg.model_weight * pm + (1 - cfg.model_weight) * pk
    ev = p * odds - 1
    allowed = np.array([k in cfg.outcomes for k in OUT])
    ok = (~np.isnan(ev)) & (ev >= cfg.min_edge) & (odds >= cfg.min_odds) & (odds <= cfg.max_odds) & allowed
    known = (d["known_h"].to_numpy() >= cfg.min_known_matches) & (d["known_a"].to_numpy() >= cfg.min_known_matches)
    ok &= known[:, None]
    ev_masked = np.where(ok, ev, -np.inf)
    best = ev_masked.argmax(axis=1)
    has = np.isfinite(ev_masked.max(axis=1))
    pc = closing_probs(d)
    rows = []
    for i in np.where(has)[0]:
        k = best[i]
        r = d.iloc[i]
        rows.append({
            "date": r["date"], "league": r["league"], "season": r["season"], "home": r["home"], "away": r["away"],
            "pick": RES[OUT[k]], "odds": float(odds[i, k]), "p_model": float(pm[i, k]), "p_market": float(pk[i, k]),
            "p_used": float(p[i, k]), "edge": float(ev[i, k]), "kelly": float(kelly_fraction(p[i, k], odds[i, k])),
            "p_close": float(pc[i, k]) if not np.isnan(pc[i, k]) else np.nan,
            "result": r["result"], "match_idx": d.index[i],
        })
    bets = pd.DataFrame(rows)
    if not bets.empty:
        bets["clv"] = bets["p_close"] * bets["odds"] - 1
    return bets


def simulate(bets: pd.DataFrame, cfg: BetConfig) -> pd.DataFrame:
    """Applique les mises jour par jour (bankroll figée en début de journée) et règle les paris."""
    if bets.empty:
        return bets.assign(stake=[], pnl=[], bankroll_after=[])
    b = bets.sort_values("date", kind="stable").copy()
    bank = cfg.bankroll
    stakes, pnls, after = [], [], []
    for day, g in b.groupby("date", sort=True):
        day_bank = bank
        for r in g.itertuples():
            if cfg.staking == "flat":
                s = cfg.flat_stake_pct * cfg.bankroll
            else:
                s = min(cfg.kelly_mult * r.kelly, cfg.max_stake_pct) * day_bank
            s = max(0.0, min(s, bank))
            if r.result is None or (isinstance(r.result, float) and np.isnan(r.result)):
                pnl = 0.0  # non joué / annulé : mise rendue
            else:
                pnl = s * (r.odds - 1) if r.result == r.pick else -s
            bank += pnl
            stakes.append(s); pnls.append(pnl); after.append(bank)
    b["stake"], b["pnl"], b["bankroll_after"] = stakes, pnls, after
    b["won"] = b["result"] == b["pick"]
    return b


def bootstrap_roi(b: pd.DataFrame, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    st, pl = b["stake"].to_numpy(), b["pnl"].to_numpy()
    if len(b) < 2 or st.sum() == 0:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(b), (n, len(b)))
    rois = pl[idx].sum(1) / st[idx].sum(1)
    return float(np.quantile(rois, 0.025)), float(np.quantile(rois, 0.975))


def metrics(b: pd.DataFrame, cfg: BetConfig) -> dict:
    if b.empty:
        return {"n_bets": 0}
    staked, profit = float(b["stake"].sum()), float(b["pnl"].sum())
    eq = pd.concat([pd.Series([cfg.bankroll]), b["bankroll_after"]], ignore_index=True)
    dd = (eq / eq.cummax() - 1).min()
    flat_ret = np.where(b["won"], b["odds"] - 1, -1.0)   # rendement par pari à mise fixe 1
    t = stats.ttest_1samp(flat_ret, 0.0) if len(b) > 2 else None
    lo, hi = bootstrap_roi(b)
    clv = b["clv"].dropna()
    return {
        "n_bets": int(len(b)), "period": f"{b['date'].min().date()} → {b['date'].max().date()}",
        "staked": staked, "profit": profit, "roi": profit / staked if staked else np.nan,
        "roi_ci95": (lo, hi), "flat_roi": float(flat_ret.mean()),
        "flat_roi_pvalue": float(t.pvalue) if t is not None else np.nan,
        "hit_rate": float(b["won"].mean()), "avg_odds": float(b["odds"].mean()),
        "expected_hit_rate": float(b["p_used"].mean()), "avg_edge_claimed": float(b["edge"].mean()),
        "final_bankroll": float(eq.iloc[-1]), "bankroll_return": float(eq.iloc[-1] / cfg.bankroll - 1),
        "max_drawdown": float(dd), "longest_losing_streak": _streak(~b["won"].to_numpy()),
        "clv_mean": float(clv.mean()) if len(clv) else np.nan,
        "share_beating_close": float((clv > 0).mean()) if len(clv) else np.nan, "n_with_close": int(len(clv)),
    }


def _streak(x: np.ndarray) -> int:
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return int(best)


def breakdown(b: pd.DataFrame, by: str) -> pd.DataFrame:
    g = b.groupby(by)
    return pd.DataFrame({"paris": g.size(), "misé": g["stake"].sum(), "profit": g["pnl"].sum(),
                         "roi": g["pnl"].sum() / g["stake"].sum(), "cote_moy": g["odds"].mean(),
                         "réussite": g["won"].mean(), "clv_moy": g["clv"].mean()}).round(4)


def prob_quality(pred: pd.DataFrame) -> pd.DataFrame:
    """Log loss et Brier : modèle vs marché (pré-clôture, clôture) vs naïf — sur les mêmes matchs."""
    d = pred.dropna(subset=["result"])
    y = np.stack([(d["result"] == k).astype(float) for k in "HDA"], 1)
    cands = {"Modèle Dixon-Coles": d[["p_h", "p_d", "p_a"]].to_numpy(float)}
    if d["ps_h"].notna().any() or d["avg_h"].notna().any():
        cands["Marché (pré-clôture)"] = market_probs(d, "ps")
    if d["psc_h"].notna().any() or d["avgc_h"].notna().any():
        cands["Marché (clôture)"] = closing_probs(d)
    if {"n_h", "n_d", "n_a"} <= set(d.columns):
        cands["Naïf (fréquences)"] = d[["n_h", "n_d", "n_a"]].to_numpy(float)
    rows = []
    for name, P in cands.items():
        m = ~np.isnan(P).any(axis=1)
        if m.sum() == 0:
            continue
        pp = np.clip(P[m], 1e-9, 1)
        rows.append({"source": name, "matchs": int(m.sum()),
                     "log_loss": float(-np.mean(np.log((pp * y[m]).sum(1)))),
                     "brier": float(np.mean(((pp - y[m]) ** 2).sum(1)))})
    return pd.DataFrame(rows)


def calibration(pred: pd.DataFrame, bins=(0, .1, .2, .3, .4, .5, .6, .7, .8, 1)) -> pd.DataFrame:
    d = pred.dropna(subset=["result"])
    p = np.concatenate([d["p_h"], d["p_d"], d["p_a"]])
    y = np.concatenate([(d["result"] == k).astype(float) for k in "HDA"])
    c = pd.cut(p, bins, include_lowest=True)
    return pd.DataFrame({"p": p, "y": y}).groupby(c, observed=True).agg(prévu=("p", "mean"), observé=("y", "mean"),
                                                                     n=("y", "size")).round(3)


def run(pred: pd.DataFrame, cfg: BetConfig) -> tuple[pd.DataFrame, dict]:
    bets = simulate(select_bets(pred, cfg), cfg)
    return bets, metrics(bets, cfg)


def config_dict(cfg: BetConfig) -> dict:
    return asdict(cfg)
