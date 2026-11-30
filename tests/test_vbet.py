import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIX = Path(__file__).parent / "fixtures"

from vbet import backtest as bt  # noqa: E402
from vbet import paper  # noqa: E402
from vbet.data import load_dev_mirror, normalize, season_code  # noqa: E402
from vbet.model import DixonColes, walk_forward  # noqa: E402
from vbet.odds import edge, fair_probs, kelly_fraction, overround  # noqa: E402
from vbet.synthetic import add_synthetic_odds  # noqa: E402


@pytest.fixture(scope="module")
def l1():
    return load_dev_mirror(ROOT / "data" / "dev" / "ligue-1", "F1")


@pytest.fixture(scope="module")
def l1_pred(l1):
    return walk_forward(l1[l1["season"] >= "1819"])


# ------------------------------------------------------------------ données
def test_normalize_football_data_format():
    df = normalize(pd.read_csv(FIX / "F1_2425_sample.csv"), season="2425")
    assert len(df) == 12 and df["league"].iloc[0] == "F1"
    assert df["date"].iloc[0] == pd.Timestamp("2024-08-16")
    assert df.loc[0, "result"] == "A" and df.loc[0, "avg_h"] == 2.19 and df.loc[0, "psc_a"] == 3.54


def test_normalize_old_aliases_and_invalid_odds():
    raw = pd.DataFrame({"Div": ["E0"], "Date": ["14/08/10"], "HomeTeam": ["A"], "AwayTeam": ["B"], "FTHG": [1],
                        "FTAG": [1], "BbAvH": [2.1], "BbAvD": [3.2], "BbAvA": [0.9]})
    df = normalize(raw)
    assert df["date"].iloc[0] == pd.Timestamp("2010-08-14") and df["result"].iloc[0] == "D"
    assert df["avg_h"].iloc[0] == 2.1 and np.isnan(df["avg_a"].iloc[0])  # cote ≤ 1 invalide


def test_season_code():
    assert season_code(2025) == "2526" and season_code(1999) == "9900"


# ------------------------------------------------------------------ cotes
def test_fair_probs_sum_to_one_and_margin():
    o = np.array([2.10, 3.40, 3.60])
    assert overround(o) == pytest.approx(1 / 2.1 + 1 / 3.4 + 1 / 3.6 - 1)
    for mth in ("proportional", "power"):
        assert fair_probs(o, mth).sum() == pytest.approx(1)
    # la méthode puissance retire plus de marge sur l'outsider que sur le favori
    pp, pw = fair_probs(np.array([1.3, 5.5, 11.0]), "proportional"), fair_probs(np.array([1.3, 5.5, 11.0]), "power")
    assert pw[0] > pp[0] and pw[2] < pp[2]


def test_edge_and_kelly():
    assert edge(0.5, 2.2) == pytest.approx(0.1)
    assert kelly_fraction(0.5, 2.2) == pytest.approx(0.1 / 1.2)
    assert kelly_fraction(0.4, 2.0) == 0


def test_degrade_to_margin():
    o = bt.degrade_to_margin(np.array([[2.0, 3.5, 4.0]]), 0.08)
    assert overround(o)[0] == pytest.approx(0.08)


# ------------------------------------------------------------------ modèle
def test_dixon_coles_recovers_simulated_strengths():
    rng = np.random.default_rng(0)
    teams = [f"T{i}" for i in range(10)]
    att = dict(zip(teams, np.linspace(-0.4, 0.4, 10)))
    rows, d0 = [], pd.Timestamp("2020-01-01")
    for k in range(6):
        for h in teams:
            for a in teams:
                if h != a:
                    lam, mu = np.exp(att[h] + 0.25), np.exp(att[a])
                    rows.append({"date": d0 + pd.Timedelta(days=k), "home": h, "away": a,
                                 "hg": rng.poisson(lam), "ag": rng.poisson(mu)})
    m = DixonColes(xi=0, ridge=0.001).fit(pd.DataFrame(rows))
    est = np.array([m.params["attack"][t] for t in teams])
    assert np.corrcoef(est, list(att.values()))[0, 1] > 0.95
    assert m.params["home"] == pytest.approx(0.25, abs=0.08)
    p = m.predict("T9", "T0")
    assert p["p_h"] + p["p_d"] + p["p_a"] == pytest.approx(1) and p["p_h"] > 0.6


def test_walk_forward_has_no_lookahead(l1):
    sub = l1[l1["season"].isin(["2223", "2324"])].copy()
    p1 = walk_forward(sub, min_train=100)
    assert (p1["fit_date"] <= p1["date"]).all()
    cut = pd.Timestamp("2024-02-01")
    sub2 = sub.copy()
    sub2.loc[sub2["date"] >= cut, ["hg", "ag"]] = sub2.loc[sub2["date"] >= cut, ["ag", "hg"]].values  # futur modifié
    p2 = walk_forward(sub2, min_train=100)
    before = p1.index[p1["date"] < cut]
    pd.testing.assert_frame_equal(p1.loc[before, ["p_h", "p_d", "p_a"]], p2.loc[before, ["p_h", "p_d", "p_a"]])


def test_model_beats_naive_on_real_results(l1_pred, l1):
    from vbet.model import naive_probs
    d = l1_pred.join(naive_probs(l1)).dropna(subset=["result", "n_h"])
    q = bt.prob_quality(d).set_index("source")
    assert q.loc["Modèle Dixon-Coles", "log_loss"] < q.loc["Naïf (fréquences)", "log_loss"]


# ------------------------------------------------------------------ backtest
def test_settlement_arithmetic():
    bets = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "pick": ["H", "A"],
                         "result": ["H", "D"], "odds": [2.5, 3.0], "kelly": [0.1, 0.1], "p_used": [.5, .4],
                         "edge": [.25, .2], "clv": [0.01, -0.01]})
    cfg = bt.BetConfig(staking="flat", flat_stake_pct=0.01, bankroll=1000)
    s = bt.simulate(bets, cfg)
    assert s["pnl"].tolist() == pytest.approx([15.0, -10.0])
    assert s["bankroll_after"].iloc[-1] == pytest.approx(1005.0)
    m = bt.metrics(s, cfg)
    assert m["roi"] == pytest.approx(5 / 20) and m["hit_rate"] == 0.5


def test_kelly_stake_is_capped():
    bets = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "pick": ["H"], "result": ["A"], "odds": [2.0],
                         "kelly": [0.9], "p_used": [.9], "edge": [.8], "clv": [0.0]})
    s = bt.simulate(bets, bt.BetConfig(kelly_mult=1.0, max_stake_pct=0.02, bankroll=1000))
    assert s["stake"].iloc[0] == pytest.approx(20)


def test_select_respects_filters(l1_pred):
    d = add_synthetic_odds(l1_pred.tail(400), "noisy", seed=3)
    cfg = bt.BetConfig(min_edge=0.05, min_odds=1.8, max_odds=4.0, fr_margin=None, model_weight=1.0)
    b = bt.select_bets(d, cfg)
    assert len(b) > 0
    assert (b["edge"] >= 0.05 - 1e-12).all() and b["odds"].between(1.8, 4.0).all()
    assert not b.duplicated(["date", "home", "away"]).any()  # une issue max par match


def test_engine_loses_against_informed_market_and_wins_against_noisy(l1_pred):
    cfg = bt.BetConfig(fr_margin=None, model_weight=1.0)
    _, inf = bt.run(add_synthetic_odds(l1_pred, "informed"), cfg)
    _, noi = bt.run(add_synthetic_odds(l1_pred, "noisy"), cfg)
    assert inf["roi"] < 0 and inf["clv_mean"] < 0
    assert noi["roi"] > 0 and noi["clv_mean"] > 0


# ------------------------------------------------------------------ paper
def test_paper_propose_settle_idempotent(tmp_path, l1):
    hist = l1.copy()
    fx = normalize(pd.read_csv(FIX / "fixtures_sample.csv"))
    fx["date"] = pd.Timestamp.now().normalize() + pd.Timedelta(days=2)
    cfg = bt.BetConfig(min_edge=-1.0, min_known_matches=0, fr_margin=None, min_odds=1.01, max_odds=100)  # force des paris
    with paper.connect(tmp_path / "p.db") as c:
        n1 = len(paper.propose(c, hist, fx, cfg, {}))
        n2 = len(paper.propose(c, hist, fx, cfg, {}))
        assert n1 >= 1 and n2 == 0
        # résultat connu → règlement
        res = fx.copy(); res["hg"], res["ag"], res["result"] = 2, 0, "H"
        for k in "hda":
            res[f"psc_{k}"] = res[f"ps_{k}"]
        assert paper.settle(c, pd.concat([hist, res])) == n1
        s = paper.summary(c, cfg.bankroll)
        assert s["réglés"] == n1 and s["en_attente"] == 0 and s["clv_moyen"] is not None
