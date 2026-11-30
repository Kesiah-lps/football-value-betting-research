"""Ligne de commande.

  python -m vbet.cli download            # télécharge résultats + cotes (football-data.co.uk) et matchs à venir
  python -m vbet.cli backtest            # rejoue le passé avec les VRAIES cotes : le modèle bat-il le marché ?
  python -m vbet.cli update              # règle les paris fictifs passés et propose ceux de la semaine
  python -m vbet.cli status              # bilan du paper betting
  python -m vbet.cli demo                # démonstration hors ligne (vrais résultats, cotes SIMULÉES)
  python -m vbet.cli dashboard
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from vbet import backtest as bt
from vbet import data, paper
from vbet.config import bet_config, db_path, root, settings
from vbet.model import naive_probs, walk_forward

PROC = lambda: root() / "data" / "processed"
RAW = lambda: root() / "data" / "raw"


def current_season_start(today: date | None = None) -> int:
    t = today or date.today()
    return t.year if t.month >= 7 else t.year - 1


def history_path() -> Path:
    return PROC() / "history.csv"


def load_history_csv() -> pd.DataFrame:
    p = history_path()
    if not p.exists():
        sys.exit("Aucune donnée : lance d'abord `python -m vbet.cli download` (ou scripts\\telecharger.bat).")
    df = pd.read_csv(p, parse_dates=["date"], dtype={"season": str})
    df["result"] = df["result"].where(df["result"].notna(), None)
    return df


def predictions(hist: pd.DataFrame, model_cfg: dict, leagues: list[str] | None = None) -> pd.DataFrame:
    """Prédictions walk-forward, mises en cache (clé = données + paramètres du modèle)."""
    h = hist[hist["league"].isin(leagues)] if leagues else hist
    key = hashlib.sha1((json.dumps(model_cfg, sort_keys=True) + str(len(h)) + str(h["date"].max())
                        + ",".join(sorted(h["league"].unique()))).encode()).hexdigest()[:12]
    cache = PROC() / f"pred_{key}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    print(f"Calcul des prédictions hors échantillon ({len(h)} matchs, {h['league'].nunique()} championnats)… "
          "1 à 3 minutes, ne ferme pas la fenêtre.", flush=True)
    pred = walk_forward(h, window_days=model_cfg.get("window_days", 1100), refit_days=model_cfg.get("refit_days", 7),
                        xi=model_cfg.get("xi", 0.0019), ridge=model_cfg.get("ridge", 0.02))
    nv = pd.concat([naive_probs(g) for _, g in h.groupby("league")])
    pred = pred.join(nv)
    PROC().mkdir(parents=True, exist_ok=True)
    pred.to_pickle(cache)
    return pred


def cmd_download(a):
    s = settings()
    last = current_season_start()
    first = a.from_season or int(s.get("history_from", 2015))
    print("Téléchargement des résultats et des cotes (ne ferme pas cette fenêtre)…", flush=True)
    hist, errors = data.load_history(a.leagues or s["leagues"], first, last, RAW())
    PROC().mkdir(parents=True, exist_ok=True)
    hist.to_csv(history_path(), index=False)
    print(f"Historique : {data.quality_report(hist)}")
    for e in errors:
        print("  ⚠", e)
    try:
        fx = data.download_fixtures(RAW())
        fx = fx[fx["league"].isin(a.leagues or s["leagues"])]
        fx.to_csv(PROC() / "fixtures.csv", index=False)
        print(f"Matchs à venir avec cotes : {len(fx)}")
    except Exception as e:
        print(f"  ⚠ fixtures indisponibles : {e}")
    with paper.connect(db_path()) as c:
        paper.log(c, "download", "partial" if errors else "success", f"{len(hist)} matchs ; {len(errors)} erreurs")


def _fmt(d: dict) -> str:
    out = []
    for k, v in d.items():
        if isinstance(v, float):
            v = f"{v:.2%}" if k in {"roi", "flat_roi", "hit_rate", "expected_hit_rate", "avg_edge_claimed",
                                     "bankroll_return", "max_drawdown", "clv_mean", "share_beating_close"} else f"{v:.4g}"
        elif isinstance(v, tuple):
            v = f"[{v[0]:.1%} ; {v[1]:.1%}]"
        out.append(f"  {k:24} {v}")
    return "\n".join(out)


def cmd_backtest(a):
    s = settings()
    hist = load_history_csv()
    if a.from_season:
        hist = hist[hist["date"] >= pd.Timestamp(f"{a.from_season - 3}-07-01")]
    pred = predictions(hist, s.get("model", {}), a.leagues)
    if a.from_season:
        pred = pred[pred["date"] >= pd.Timestamp(f"{a.from_season}-07-01")]
    over = json.loads(a.set) if a.set else {}
    cfg = bet_config(over)
    bets, m = bt.run(pred, cfg)
    print("\n=== Qualité des probabilités (plus bas = mieux) ===")
    print(bt.prob_quality(pred).round(4).to_string(index=False))
    print(f"\n=== Backtest — {len(pred)} matchs, paramètres {over or 'settings.yaml'} ===")
    print(_fmt(m))
    if not bets.empty:
        print("\nPar championnat :\n" + bt.breakdown(bets, "league").to_string())
        print("\nPar saison :\n" + bt.breakdown(bets, "season").to_string())
        print("\nPar type de pari :\n" + bt.breakdown(bets, "pick").to_string())
        out = root() / "reports" / f"backtest_{pd.Timestamp.now():%Y%m%d_%H%M}.csv"
        out.parent.mkdir(exist_ok=True)
        bets.to_csv(out, index=False)
        print(f"\nDétail des paris : {out}")
    print("\nLecture : regarde d'abord le CLV et l'intervalle de confiance du ROI. Un ROI positif dont "
          "l'intervalle contient 0 peut être de la chance.")


def cmd_update(a):
    s = settings()
    last = current_season_start()
    leagues = s["leagues"]
    # rafraîchit la saison en cours (résultats + cotes de clôture) et les matchs à venir
    cur, errors = data.load_history(leagues, last, last, RAW(), refresh_current=True)
    hist = load_history_csv() if history_path().exists() else cur
    hist = pd.concat([hist[hist["season"] != data.season_code(last)], cur]).sort_values("date", kind="stable")
    hist.to_csv(history_path(), index=False)
    fx = data.download_fixtures(RAW())
    fx = fx[fx["league"].isin(leagues)]
    cfg = bet_config()
    with paper.connect(db_path()) as c:
        n = paper.settle(c, hist)
        new = paper.propose(c, hist, fx, cfg, s.get("model", {}))
        paper.log(c, "update", "success" if not errors else "partial", f"{n} réglés, {len(new)} nouveaux")
        summ = paper.summary(c, cfg.bankroll)
    print(f"{n} pari(s) fictif(s) réglé(s).")
    if new.empty:
        print("Aucun nouveau pari proposé cette fois (aucun écart suffisant).")
    else:
        print(f"\n{len(new)} nouveau(x) pari(s) FICTIF(S) :")
        for r in new.itertuples():
            lib = {"H": f"victoire {r.home}", "D": "match nul", "A": f"victoire {r.away}"}[r.pick]
            print(f"  {r.date:%d/%m} {r.league:4} {r.home} – {r.away} : {lib} | cote réf. {r.odds:.2f} | "
                  f"proba estimée {r.p_used:.1%} | avantage {r.edge:+.1%} | mise fictive {r.stake:.2f} € | "
                  f"ne vaut le coup qu'à une cote ≥ {r.min_odds_needed:.2f}")
    print(f"\nBilan paper : {summ}")


def cmd_status(a):
    cfg = bet_config()
    with paper.connect(db_path()) as c:
        print(paper.summary(c, cfg.bankroll))
        for r in c.execute("SELECT ts, job, status, message FROM run_log ORDER BY id DESC LIMIT 8"):
            print(" ", dict(r))


def cmd_demo(a):
    """Vrais résultats (miroir GitHub), cotes simulées : vérifie la mécanique sans connexion à football-data."""
    from vbet.synthetic import add_synthetic_odds
    frames = []
    for folder, code in [("ligue-1", "F1"), ("premier-league", "E0")]:
        p = root() / "data" / "dev" / folder
        if p.exists():
            frames.append(data.load_dev_mirror(p, code))
    hist = pd.concat(frames, ignore_index=True)
    pred = walk_forward(hist)
    pred = pred.join(pd.concat([naive_probs(g) for _, g in hist.groupby("league")]))
    for kind in ("informed", "noisy"):
        d = add_synthetic_odds(pred, kind)
        _, m = bt.run(d, bet_config())
        print(f"\n=== Marché SIMULÉ « {kind} » ===")
        print(bt.prob_quality(d).round(4).to_string(index=False))
        print(_fmt({k: m[k] for k in ["n_bets", "roi", "roi_ci95", "clv_mean", "max_drawdown"]}))
    PROC().mkdir(parents=True, exist_ok=True)
    add_synthetic_odds(pred, "informed").to_pickle(PROC() / "demo_predictions.pkl")
    print("\nDémo enregistrée pour le dashboard (onglet Backtest → source « démo »).")


def cmd_dashboard(a):
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(root() / "dashboard" / "app.py"),
                    "--server.address", "127.0.0.1", "--server.port", str(a.port)], check=False)


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(prog="vbet", description="Moteur de value betting football (paper)")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download"); d.add_argument("--leagues", nargs="*"); d.add_argument("--from-season", type=int)
    d.set_defaults(f=cmd_download)
    b = sub.add_parser("backtest"); b.add_argument("--leagues", nargs="*")
    b.add_argument("--from-season", type=int, help="ne compter que les paris à partir de cette saison")
    b.add_argument("--set", help='surcharge JSON, ex. \'{"min_edge": 0.08, "model_weight": 1}\'')
    b.set_defaults(f=cmd_backtest)
    sub.add_parser("update").set_defaults(f=cmd_update)
    sub.add_parser("status").set_defaults(f=cmd_status)
    sub.add_parser("demo").set_defaults(f=cmd_demo)
    da = sub.add_parser("dashboard"); da.add_argument("--port", type=int, default=8502); da.set_defaults(f=cmd_dashboard)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
