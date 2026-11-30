# Can a statistical model beat football bookmakers?

A quantitative research project testing whether a classic sports-forecasting model can find an edge
against betting markets, using **real historical odds** and strict out-of-sample evaluation.
No real money is ever wagered by this code: it backtests, then tracks hypothetical (paper) bets.

**Short answer: no. The market beats the model in every league tested. But using the sharpest
bookmaker as the reference probability reveals a small, persistent edge on mispriced odds.**

## Data
- ~35,000 matches, 9 European leagues (Ligue 1 & 2, Premier League, Championship, Bundesliga, La Liga,
  Serie A, Eredivisie, Primeira Liga), seasons 2015/16 → 2026/27.
- Results and opening/closing odds (market average, best price, Pinnacle, Bet365) from
  [football-data.co.uk](https://www.football-data.co.uk/).

## Method
1. **Dixon–Coles model** (bivariate Poisson with low-score correction, exponential time decay, ridge
   penalty), fitted by maximum likelihood with an analytic gradient.
2. **Walk-forward evaluation**: the model is refitted every week using only matches already played
   (no look-ahead — enforced by unit tests that perturb future data).
3. **Market probabilities**: bookmaker margins removed with the power method.
4. **Bet selection**: expected value `p × odds − 1 ≥ threshold`, one outcome per match,
   fractional Kelly staking capped at 2 % of bankroll.
5. **Evaluation**: ROI with bootstrap 95 % confidence intervals, t-test on flat-stake returns, and
   **closing-line value (CLV)** — the most reliable short-run indicator of a genuine edge.

## Results

**Probability quality (log loss, lower is better)**

| Source | Log loss |
|---|---|
| Dixon–Coles model | 1.004 |
| Market, pre-closing | 0.978 |
| Market, closing | 0.975 |
| Naive frequencies | 1.073 |

The market is more accurate than the model **in all 9 leagues**, including lower divisions.

**Betting backtests**

| Strategy | Bets | ROI (flat) | CLV | Beats close |
|---|---|---|---|---|
| Model + market blend, simulated French bookmaker margin | 4,872 | −15.0 % (95 % CI −25 % ; −7 %) | −9.5 % | 13 % |
| Model only, best available odds | 23,729 | −5.2 % | −1.7 % | 42 % |
| **Pinnacle as reference vs best price, edge ≥ 2 %** | **7,599** | **+4.5 % (p = 0.007)** | **+3.1 %** | **69 %** |
| Pinnacle as reference vs best price, edge ≥ 4 % | 2,289 | +6.5 % | +5.2 % | 76 % |
| Pinnacle as reference vs Bet365 only, edge ≥ 2 % | 788 | −3.3 % (n.s.) | +1.2 % | 60 % |

CLV of the Pinnacle-referenced strategy is positive in **every season** (+2 % to +5 %).

**Caveats.** "Best price" aggregates dozens of bookmakers, most of them unavailable to a French bettor;
historical odds are snapshots that may not have been executable; ~10 variants were tested
(multiple-testing bias); bookmakers restrict winning accounts. With a single retail bookmaker the edge
largely disappears. Conclusion: forecasting outcomes is hard; *detecting stale prices* is where a
small edge remains.

Full output of the main backtest: [`results/backtest_dixon_coles_2015_2026.txt`](results/backtest_dixon_coles_2015_2026.txt).

## Validation of the engine itself
The test suite (`pytest`, 14 tests) checks no look-ahead, settlement arithmetic, stake caps, margin
removal, parameter recovery of the Dixon–Coles fit on simulated data, and that the engine **loses
against an informed synthetic market and wins against a noisy one** — i.e. it measures edges
correctly in both directions.

## Run it
```bash
pip install -r requirements.txt && pip install -e . --no-deps
python -m vbet.cli download      # results + odds from football-data.co.uk
python -m vbet.cli backtest      # walk-forward backtest with real odds
python -m vbet.cli backtest --set '{"model_weight": 0, "odds_source": "max", "fr_margin": null, "min_edge": 0.02, "min_known_matches": 0}'
python -m vbet.cli update        # paper bets on upcoming fixtures
python -m vbet.cli dashboard     # Streamlit dashboard (127.0.0.1:8502)
```
Windows one-click scripts are in `scripts/`. Offline demo (`python -m vbet.cli demo`) uses real results
bundled in `data/dev/` (from [datasets/football-datasets](https://github.com/datasets/football-datasets))
with simulated odds.

## Stack
Python · pandas · NumPy · SciPy (MLE, L-BFGS) · SQLite · Streamlit · Plotly · pytest

*Legal note: only ANJ-licensed bookmakers are legal in France. This is a research project, not betting advice.*
