"""Dashboard du moteur de value betting. Lancement : python -m vbet.cli dashboard (http://127.0.0.1:8502)"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vbet import backtest as bt  # noqa: E402
from vbet import paper  # noqa: E402
from vbet.config import bet_config, db_path, settings  # noqa: E402
from vbet.data import LEAGUES  # noqa: E402

st.set_page_config(page_title="Value betting — paper", page_icon="⚽", layout="wide")
S = settings()
PROC = ROOT / "data" / "processed"

st.sidebar.title("⚽ Value betting")
st.sidebar.caption("Recherche et paris FICTIFS. Aucune mise réelle n'est jamais passée par ce programme.")
page = st.sidebar.radio("Navigation", ["Paris de la semaine", "Suivi paper", "Backtest", "Qualité du modèle",
                                       "Garde-fous"])
st.sidebar.caption("Jeu responsable : Joueurs Info Service — 09 74 75 13 13 (appel non surtaxé)")


def pct(x, d=1):
    return "n/d" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}%}"


@st.cache_data(show_spinner=False)
def load_predictions(source: str):
    if source == "démo (cotes simulées)":
        f = PROC / "demo_predictions.pkl"
        return pd.read_pickle(f) if f.exists() else None
    files = sorted(PROC.glob("pred_*.pkl"), key=lambda p: p.stat().st_mtime)
    return pd.read_pickle(files[-1]) if files else None


def bets_table():
    with paper.connect(db_path()) as c:
        return pd.read_sql_query("SELECT * FROM paper_bet ORDER BY match_date DESC, id DESC", c)


LABEL = {"H": "Victoire domicile", "D": "Nul", "A": "Victoire extérieur"}

# ====================================================================== PARIS DE LA SEMAINE
if page == "Paris de la semaine":
    st.title("Paris proposés (fictifs)")
    df = bets_table()
    pend = df[df["status"] == "en attente"].copy()
    if pend.empty:
        st.info("Aucun pari en attente. Lance `scripts\\mise_a_jour.bat` (ou `python -m vbet.cli update`) : "
                "le moteur télécharge les matchs à venir et propose les paris où il voit un écart.")
    else:
        pend["Pari"] = [f"{LABEL[p]} ({h if p == 'H' else a if p == 'A' else 'nul'})"
                        for p, h, a in zip(pend["pick"], pend["home"], pend["away"])]
        view = pend[["match_date", "league", "home", "away", "Pari", "odds", "min_odds_needed", "p_used", "p_market",
                     "edge", "stake"]].rename(columns={
            "match_date": "Date", "league": "Champ.", "home": "Domicile", "away": "Extérieur",
            "odds": "Cote de réf.", "min_odds_needed": "Cote minimale à trouver", "p_used": "Proba estimée",
            "p_market": "Proba marché", "edge": "Avantage estimé", "stake": "Mise fictive (€)"})
        st.dataframe(view, hide_index=True, width="stretch",
                     column_config={"Proba estimée": st.column_config.NumberColumn(format="percent"),
                                    "Proba marché": st.column_config.NumberColumn(format="percent"),
                                    "Avantage estimé": st.column_config.NumberColumn(format="percent"),
                                    "Cote de réf.": st.column_config.NumberColumn(format="%.2f"),
                                    "Cote minimale à trouver": st.column_config.NumberColumn(format="%.2f")})
        st.markdown("**Comment lire :** compare la *cote minimale à trouver* avec la cote de ton bookmaker. "
                    "Si ton bookmaker propose moins, le pari n'a plus d'avantage : on le laisse. "
                    "Ces paris sont enregistrés comme **fictifs** pour mesurer le modèle en conditions réelles.")

# ====================================================================== SUIVI PAPER
elif page == "Suivi paper":
    st.title("Suivi du paper betting")
    cfg = bet_config()
    with paper.connect(db_path()) as c:
        s = paper.summary(c, cfg.bankroll)
        logs = pd.read_sql_query("SELECT * FROM run_log ORDER BY id DESC LIMIT 20", c)
    a, b, c_, d, e = st.columns(5)
    a.metric("Paris réglés", s["réglés"], f"{s['en_attente']} en attente", delta_color="off")
    b.metric("Bankroll fictive", f"{s['bankroll']:.2f} €", f"{s['profit']:+.2f} €")
    c_.metric("ROI", pct(s["roi"]))
    d.metric("CLV moyen", pct(s["clv_moyen"], 2), help="Avantage par rapport à la cote de clôture (Pinnacle). "
             "C'est l'indicateur le plus fiable à court terme.")
    e.metric("Part battant la clôture", pct(s["part_bat_cloture"]))
    df = bets_table()
    done = df[df["status"].isin(["gagné", "perdu"])].sort_values(["settled_at", "id"])
    if not done.empty:
        done["bankroll"] = cfg.bankroll + done["pnl"].cumsum()
        done["clv_cumulé"] = done["clv"].expanding().mean()
        fig = go.Figure()
        fig.add_scatter(x=list(range(1, len(done) + 1)), y=done["bankroll"], name="Bankroll fictive")
        fig.update_layout(height=320, xaxis_title="n° de pari", yaxis_title="€", title="Évolution de la bankroll fictive")
        st.plotly_chart(fig, width="stretch")
        st.plotly_chart(px.line(x=list(range(1, len(done) + 1)), y=done["clv_cumulé"],
                                title="CLV moyen cumulé (au-dessus de 0 = tu bats le marché)")
                        .update_layout(height=260, yaxis_tickformat=".1%", xaxis_title="n° de pari", yaxis_title="")
                        .add_hline(y=0, line_dash="dot"), width="stretch")
        if len(done) < 300:
            st.warning(f"Seulement {len(done)} paris réglés : trop peu pour conclure. Il en faut plusieurs centaines ; "
                       "d'ici là, fie-toi surtout au CLV.")
    st.subheader("Tous les paris fictifs")
    st.dataframe(df, hide_index=True, width="stretch", height=400)
    st.subheader("Journal")
    st.dataframe(logs, hide_index=True, width="stretch")

# ====================================================================== BACKTEST
elif page == "Backtest":
    st.title("Backtest — rejouer le passé")
    sources = ["vraies cotes (football-data)", "démo (cotes simulées)"]
    src = st.radio("Données", sources, horizontal=True)
    pred = load_predictions(src)
    if pred is None:
        st.info("Pas encore de prédictions. Vraies cotes : `scripts\\telecharger.bat` puis `scripts\\backtest.bat`. "
                "Démo : `python -m vbet.cli demo`.")
        st.stop()
    if src.startswith("démo"):
        st.warning("Cotes SIMULÉES (marché fictif plus informé que le modèle) : sert uniquement à voir la mécanique.")
    base = bet_config()
    c1, c2, c3, c4 = st.columns(4)
    w = c1.slider("Poids du modèle (vs marché)", 0.0, 1.0, float(base.model_weight), 0.1)
    edge = c2.slider("Avantage minimum", 0.0, 0.20, float(base.min_edge), 0.01)
    odds_src = c3.selectbox("Cotes prises", ["avg", "max", "ps", "b365"], index=["avg", "max", "ps", "b365"].index(base.odds_source))
    fr = c4.select_slider("Marge bookmaker FR simulée", [None, 0.04, 0.06, 0.08, 0.10, 0.12], value=base.fr_margin)
    c5, c6, c7, c8 = st.columns(4)
    mn, mx = c5.slider("Cotes entre", 1.1, 15.0, (float(base.min_odds), float(base.max_odds)))
    staking = c6.selectbox("Mise", ["kelly", "flat"], index=0 if base.staking == "kelly" else 1)
    kelly = c7.slider("Fraction de Kelly", 0.05, 1.0, float(base.kelly_mult), 0.05)
    leagues = c8.multiselect("Championnats", sorted(pred["league"].unique()), default=sorted(pred["league"].unique()))
    seasons = sorted(pred["season"].dropna().unique())
    s0, s1 = st.select_slider("Saisons", seasons, value=(seasons[0], seasons[-1]))
    d = pred[pred["league"].isin(leagues) & pred["season"].between(s0, s1)]
    cfg = bt.BetConfig(**{**bt.config_dict(base), "model_weight": w, "min_edge": edge, "odds_source": odds_src,
                          "fr_margin": fr, "min_odds": mn, "max_odds": mx, "staking": staking, "kelly_mult": kelly})
    bets, m = bt.run(d, cfg)
    if m["n_bets"] == 0:
        st.info("Aucun pari avec ces réglages.")
        st.stop()
    k = st.columns(6)
    k[0].metric("Paris", m["n_bets"])
    k[1].metric("ROI", pct(m["roi"]), help=f"IC 95 % : {pct(m['roi_ci95'][0])} à {pct(m['roi_ci95'][1])}")
    k[2].metric("Bankroll finale", f"{m['final_bankroll']:.0f} €", pct(m["bankroll_return"]))
    k[3].metric("Drawdown max", pct(m["max_drawdown"]))
    k[4].metric("CLV moyen", pct(m["clv_mean"], 2))
    k[5].metric("Pire série perdante", m["longest_losing_streak"])
    lo, hi = m["roi_ci95"]
    if lo > 0:
        st.success(f"L'intervalle de confiance du ROI ({pct(lo)} ; {pct(hi)}) est au-dessus de 0. Avant d'y croire : "
                   "vérifie le CLV, la stabilité par saison, et le nombre de réglages testés (multiple testing).")
    elif hi < 0:
        st.error(f"Perte significative : ROI entre {pct(lo)} et {pct(hi)} (IC 95 %). Le marché est plus fort que le modèle.")
    else:
        st.warning(f"Intervalle de confiance du ROI : {pct(lo)} à {pct(hi)} — il contient 0 : impossible de distinguer "
                   "un avantage de la chance.")
    fig = go.Figure()
    fig.add_scatter(x=bets["date"], y=bets["bankroll_after"], name="Bankroll")
    fig.update_layout(height=340, title=f"Bankroll simulée (départ {cfg.bankroll:.0f} €)", yaxis_type="log")
    st.plotly_chart(fig, width="stretch")
    a, b = st.columns(2)
    a.markdown("**Par saison**"); a.dataframe(bt.breakdown(bets, "season"), width="stretch")
    b.markdown("**Par championnat**"); b.dataframe(bt.breakdown(bets, "league").rename(index=LEAGUES), width="stretch")
    a.markdown("**Par type de pari**"); a.dataframe(bt.breakdown(bets, "pick").rename(index=LABEL), width="stretch")
    b.markdown("**ROI par tranche de cote**")
    bets["tranche"] = pd.cut(bets["odds"], [1, 2, 3, 4, 6, 15]).astype(str)
    b.dataframe(bt.breakdown(bets, "tranche"), width="stretch")
    st.caption("Chaque modification de réglage est un essai de plus : en essayant assez de combinaisons, on finit "
               "toujours par en trouver une qui « marchait » par hasard. Fixe tes réglages, puis valide-les en paper.")

# ====================================================================== QUALITÉ DU MODÈLE
elif page == "Qualité du modèle":
    st.title("Qualité des probabilités")
    src = st.radio("Données", ["vraies cotes (football-data)", "démo (cotes simulées)"], horizontal=True)
    pred = load_predictions(src)
    if pred is None:
        st.info("Pas encore de prédictions.")
        st.stop()
    st.dataframe(bt.prob_quality(pred).round(4), hide_index=True, width="stretch")
    st.caption("Log loss et Brier : plus c'est bas, meilleures sont les probabilités. Si le marché (surtout à la "
               "clôture) est plus bas que le modèle, le modèle seul ne battra pas les bookmakers : c'est pour cela "
               "que l'on mélange modèle et marché et que l'on ne parie que sur les gros écarts.")
    cal = bt.calibration(pred)
    fig = go.Figure()
    fig.add_scatter(x=cal["prévu"], y=cal["observé"], mode="markers+lines", name="Modèle")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot"), name="Parfait")
    fig.update_layout(height=380, xaxis_title="Probabilité prévue", yaxis_title="Fréquence observée",
                      title="Calibration : quand le modèle dit 40 %, ça arrive-t-il 40 % du temps ?")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(cal, width="stretch")

# ====================================================================== GARDE-FOUS
elif page == "Garde-fous":
    st.title("Garde-fous avant tout argent réel")
    lim = S.get("limits", {})
    df = bets_table()
    done = df[df["status"].isin(["gagné", "perdu"])]
    clv = done["clv"].dropna()
    checks = [
        (f"Au moins {lim.get('min_paper_bets_before_real', 300)} paris fictifs réglés",
         len(done) >= lim.get("min_paper_bets_before_real", 300), f"{len(done)} actuellement"),
        ("CLV moyen positif sur ces paris", len(clv) > 50 and clv.mean() > 0,
         f"{clv.mean():.2%}" if len(clv) else "pas de données"),
        ("Plus de 50 % des paris battent la cote de clôture", len(clv) > 50 and (clv > 0).mean() > 0.5,
         f"{(clv > 0).mean():.0%}" if len(clv) else "pas de données"),
        ("Backtest sur vraies cotes : ROI positif ET IC 95 % au-dessus de 0", None, "à vérifier page Backtest"),
    ]
    for label, ok, detail in checks:
        icon = "✅" if ok else ("⬜" if ok is None else "❌")
        st.markdown(f"{icon} **{label}** — {detail}")
    st.markdown(f"""
**Si tous les voyants sont verts et que tu décides de passer au réel :**
- uniquement sur un **bookmaker agréé par l'ANJ** (liste sur anj.fr) ;
- avec une somme maximum de **{lim.get('max_bankroll_eur', 200)} €** que tu acceptes de perdre entièrement ;
- arrêt immédiat si la bankroll baisse de **{lim.get('stop_loss_pct', 0.3):.0%}** ;
- ne jamais « se refaire » en augmentant les mises après une perte ;
- les bookmakers peuvent limiter les comptes gagnants : c'est un signe que tu as un avantage, pas une injustice à contourner.

Même avec un vrai avantage, des séries de 10 à 20 paris perdants d'affilée sont normales.
Les paris restent des jeux d'argent : *Joueurs Info Service, 09 74 75 13 13*.
""")
