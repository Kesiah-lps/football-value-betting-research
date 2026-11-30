"""Paper betting : le moteur propose des paris sur les matchs À VENIR, les enregistre (sans miser),
puis les règle quand les résultats tombent. Journal append-only : rien n'est modifié a posteriori,
sauf le règlement (résultat, gain fictif, cote de clôture, CLV).

Pour chaque pari, `cote_min` = cote minimale à trouver chez TON bookmaker pour que le pari garde
l'avantage visé. Si ton bookmaker propose moins, le pari n'a plus de valeur : on ne le prend pas.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from vbet.backtest import BetConfig, closing_probs, select_bets
from vbet.model import DixonColes

SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_bet (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  match_date TEXT NOT NULL, league TEXT NOT NULL, home TEXT NOT NULL, away TEXT NOT NULL,
  pick TEXT NOT NULL, odds REAL NOT NULL, odds_source TEXT NOT NULL, min_odds_needed REAL NOT NULL,
  p_model REAL, p_market REAL, p_used REAL, edge REAL, stake REAL NOT NULL, bankroll_before REAL NOT NULL,
  model_version TEXT, status TEXT NOT NULL DEFAULT 'en attente',
  result TEXT, pnl REAL, closing_odds REAL, p_close REAL, clv REAL, settled_at TEXT,
  UNIQUE (match_date, home, away, pick)
);
CREATE TABLE IF NOT EXISTS run_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, job TEXT NOT NULL, status TEXT NOT NULL, message TEXT
);
"""
PICK_COL = {"H": "h", "D": "d", "A": "a"}


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(path))
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    return c


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(c, job, status, message=""):
    c.execute("INSERT INTO run_log(ts,job,status,message) VALUES (?,?,?,?)", (now(), job, status, message[:1000]))
    c.commit()


def bankroll(c, initial: float) -> float:
    s = c.execute("SELECT COALESCE(SUM(pnl),0) s FROM paper_bet WHERE status IN ('gagné','perdu')").fetchone()["s"]
    return initial + float(s)


def predict_fixtures(history: pd.DataFrame, fixtures: pd.DataFrame, model_cfg: dict) -> pd.DataFrame:
    """Ajuste un modèle par championnat sur l'historique (fenêtre) et prédit les matchs à venir."""
    rows = []
    for lg, fx in fixtures.groupby("league"):
        h = history[(history["league"] == lg) & history["result"].notna()]
        ref = fx["date"].min()
        h = h[(h["date"] < ref) & (h["date"] >= ref - pd.Timedelta(days=model_cfg.get("window_days", 1100)))]
        if len(h) < 200:
            continue
        mdl = DixonColes(xi=model_cfg.get("xi", 0.0019), ridge=model_cfg.get("ridge", 0.02)).fit(h, ref_date=ref)
        for r in fx.itertuples():
            rows.append({"idx": r.Index, **mdl.predict(r.home, r.away)})
    if not rows:
        return fixtures.iloc[0:0]
    return fixtures.join(pd.DataFrame(rows).set_index("idx"), how="inner")


def propose(c, history: pd.DataFrame, fixtures: pd.DataFrame, cfg: BetConfig, model_cfg: dict,
            version: str = "dc-0.1") -> pd.DataFrame:
    today = pd.Timestamp.now().normalize()
    fx = fixtures[(fixtures["date"] >= today)].copy()
    fx["result"] = None
    pred = predict_fixtures(history, fx, model_cfg)
    if pred.empty:
        return pred
    bets = select_bets(pred, cfg)
    if bets.empty:
        return bets
    bank = bankroll(c, cfg.bankroll)
    out = []
    for r in bets.itertuples():
        stake = (cfg.flat_stake_pct * cfg.bankroll if cfg.staking == "flat"
                 else min(cfg.kelly_mult * r.kelly, cfg.max_stake_pct) * bank)
        min_odds = (1 + cfg.min_edge) / r.p_used
        cur = c.execute(
            """INSERT OR IGNORE INTO paper_bet(created_at,match_date,league,home,away,pick,odds,odds_source,
               min_odds_needed,p_model,p_market,p_used,edge,stake,bankroll_before,model_version)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (now(), r.date.strftime("%Y-%m-%d"), r.league, r.home, r.away, r.pick, r.odds,
             f"{cfg.odds_source}{'+fr' + str(cfg.fr_margin) if cfg.fr_margin is not None else ''}", min_odds,
             r.p_model, r.p_market, r.p_used, r.edge, round(stake, 2), bank, version))
        if cur.rowcount:
            out.append({**r._asdict(), "stake": round(stake, 2), "min_odds_needed": min_odds})
    c.commit()
    return pd.DataFrame(out)


def settle(c, history: pd.DataFrame) -> int:
    """Règle les paris dont le résultat est connu ; récupère la cote de clôture pour calculer le CLV."""
    pending = pd.read_sql_query("SELECT * FROM paper_bet WHERE status='en attente'", c)
    if pending.empty:
        return 0
    h = history.dropna(subset=["result"]).copy()
    h["key"] = h["date"].dt.strftime("%Y-%m-%d") + "|" + h["home"] + "|" + h["away"]
    h = h.drop_duplicates("key").set_index("key")
    n = 0
    for b in pending.itertuples():
        key = f"{b.match_date}|{b.home}|{b.away}"
        if key not in h.index:
            # match reporté/annulé : après 14 jours sans résultat, pari annulé (mise rendue)
            if pd.Timestamp(b.match_date) < pd.Timestamp.now() - pd.Timedelta(days=14):
                c.execute("UPDATE paper_bet SET status='annulé', pnl=0, settled_at=? WHERE id=?", (now(), b.id))
                n += 1
            continue
        m = h.loc[[key]]
        res = m["result"].iloc[0]
        won = res == b.pick
        pnl = b.stake * (b.odds - 1) if won else -b.stake
        pc = closing_probs(m)[0]
        k = "HDA".index(b.pick)
        p_close = float(pc[k]) if not np.isnan(pc[k]) else None
        col = f"psc_{PICK_COL[b.pick]}"
        close_odds = float(m[col].iloc[0]) if col in m and pd.notna(m[col].iloc[0]) else None
        clv = p_close * b.odds - 1 if p_close else None
        c.execute("UPDATE paper_bet SET status=?, result=?, pnl=?, closing_odds=?, p_close=?, clv=?, settled_at=? "
                  "WHERE id=?", ("gagné" if won else "perdu", res, pnl, close_odds, p_close, clv, now(), b.id))
        n += 1
    c.commit()
    return n


def summary(c, initial: float) -> dict:
    df = pd.read_sql_query("SELECT * FROM paper_bet", c)
    done = df[df["status"].isin(["gagné", "perdu"])]
    staked = float(done["stake"].sum()) if len(done) else 0.0
    profit = float(done["pnl"].sum()) if len(done) else 0.0
    return {"paris_total": int(len(df)), "en_attente": int((df["status"] == "en attente").sum()),
            "réglés": int(len(done)), "misé": staked, "profit": profit,
            "roi": profit / staked if staked else None, "bankroll": initial + profit,
            "clv_moyen": float(done["clv"].mean()) if done["clv"].notna().any() else None,
            "part_bat_cloture": float((done["clv"] > 0).mean()) if done["clv"].notna().any() else None}
