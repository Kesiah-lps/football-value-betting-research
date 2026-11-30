"""Données : résultats + cotes de football-data.co.uk (gratuit), normalisés dans un schéma unique.

Fichiers source :
  historique : https://www.football-data.co.uk/mmz4281/<saison>/<code>.csv   (saison '2526' = 2025/26)
  à venir    : https://www.football-data.co.uk/fixtures.csv                   (matchs de la semaine + cotes)

Colonnes de cotes utilisées (selon disponibilité, les noms ont changé au fil des saisons) :
  pré-clôture  : AvgH/D/A (moyenne du marché), MaxH/D/A (meilleure cote), PSH/D/A (Pinnacle), B365H/D/A
  clôture      : AvgCH/CD/CA, MaxCH…, PSCH/CD/CA, B365CH…
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://www.football-data.co.uk"
LEAGUES = {
    "F1": "Ligue 1", "F2": "Ligue 2", "E0": "Premier League", "E1": "Championship", "D1": "Bundesliga",
    "D2": "2. Bundesliga", "SP1": "La Liga", "SP2": "La Liga 2", "I1": "Serie A", "I2": "Serie B",
    "N1": "Eredivisie", "B1": "Jupiler League", "P1": "Liga Portugal", "T1": "Süper Lig", "G1": "Super League Grèce",
    "SC0": "Scottish Premiership",
}

# nom normalisé → alias possibles (ordre de préférence)
ODDS_ALIASES = {
    "avg_h": ["AvgH", "BbAvH"], "avg_d": ["AvgD", "BbAvD"], "avg_a": ["AvgA", "BbAvA"],
    "max_h": ["MaxH", "BbMxH"], "max_d": ["MaxD", "BbMxD"], "max_a": ["MaxA", "BbMxA"],
    "ps_h": ["PSH", "PH"], "ps_d": ["PSD", "PD"], "ps_a": ["PSA", "PA"],
    "b365_h": ["B365H"], "b365_d": ["B365D"], "b365_a": ["B365A"],
    "avgc_h": ["AvgCH"], "avgc_d": ["AvgCD"], "avgc_a": ["AvgCA"],
    "maxc_h": ["MaxCH"], "maxc_d": ["MaxCD"], "maxc_a": ["MaxCA"],
    "psc_h": ["PSCH"], "psc_d": ["PSCD"], "psc_a": ["PSCA"],
    "b365c_h": ["B365CH"], "b365c_d": ["B365CD"], "b365c_a": ["B365CA"],
}
MATCH_COLS = ["date", "league", "season", "home", "away", "hg", "ag", "result"]
ALL_COLS = MATCH_COLS + list(ODDS_ALIASES)


def season_code(start_year: int) -> str:
    """2025 → '2526'."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def _parse_dates(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if iso.any():
        out[iso] = pd.to_datetime(s[iso], format="%Y-%m-%d", errors="coerce")
    rest = ~iso
    if rest.any():
        long_ = s[rest].str.match(r"^\d{2}/\d{2}/\d{4}$")
        idx_l, idx_s = s[rest][long_].index, s[rest][~long_].index
        out[idx_l] = pd.to_datetime(s[idx_l], format="%d/%m/%Y", errors="coerce")
        out[idx_s] = pd.to_datetime(s[idx_s], format="%d/%m/%y", errors="coerce")
    return out


def normalize(raw: pd.DataFrame, league: str | None = None, season: str | None = None) -> pd.DataFrame:
    """Convertit un CSV football-data (ou miroir datahub) vers le schéma interne."""
    df = raw.copy()
    df.columns = [str(c).strip().lstrip("﻿") for c in df.columns]
    df = df.dropna(subset=["HomeTeam", "AwayTeam"]) if "HomeTeam" in df else df.iloc[0:0]
    out = pd.DataFrame({
        "date": _parse_dates(df["Date"]),
        "league": df["Div"].astype(str) if "Div" in df and league is None else league,
        "season": season,
        "home": df["HomeTeam"].astype(str).str.strip(),
        "away": df["AwayTeam"].astype(str).str.strip(),
        "hg": pd.to_numeric(df.get("FTHG"), errors="coerce"),
        "ag": pd.to_numeric(df.get("FTAG"), errors="coerce"),
    })
    out["result"] = np.select([out["hg"] > out["ag"], out["hg"] == out["ag"], out["hg"] < out["ag"]],
                              ["H", "D", "A"], default=None)
    out.loc[out["hg"].isna(), "result"] = None
    for name, aliases in ODDS_ALIASES.items():
        col = next((a for a in aliases if a in df.columns), None)
        out[name] = pd.to_numeric(df[col], errors="coerce") if col else np.nan
        out.loc[out[name] <= 1.0, name] = np.nan  # une cote ≤ 1 est invalide
    out = out.dropna(subset=["date"]).sort_values("date", kind="stable").reset_index(drop=True)
    return out[ALL_COLS]


def download(league: str, start_year: int, cache_dir: Path, force: bool = False, timeout: int = 30) -> pd.DataFrame:
    code = season_code(start_year)
    cache = cache_dir / f"{league}_{code}.csv"
    if cache.exists() and not force:
        raw = cache.read_bytes()
    else:
        r = requests.get(f"{BASE}/mmz4281/{code}/{league}.csv", timeout=timeout,
                         headers={"User-Agent": "vbet/0.1 (personal research)"})
        r.raise_for_status()
        raw = r.content
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
        time.sleep(1.0)  # politesse envers le site
    df = pd.read_csv(io.BytesIO(raw), encoding="latin-1", on_bad_lines="skip")
    return normalize(df, league, code)


def download_fixtures(cache_dir: Path, timeout: int = 30) -> pd.DataFrame:
    r = requests.get(f"{BASE}/fixtures.csv", timeout=timeout, headers={"User-Agent": "vbet/0.1"})
    r.raise_for_status()
    cache_dir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M")
    (cache_dir / f"fixtures_{stamp}.csv").write_bytes(r.content)
    df = pd.read_csv(io.BytesIO(r.content), encoding="latin-1", on_bad_lines="skip")
    return normalize(df)


def load_history(leagues: list[str], first_year: int, last_year: int, cache_dir: Path,
                 refresh_current: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Télécharge (ou relit le cache) ; la saison en cours est re-téléchargée pour avoir les derniers résultats."""
    frames, errors = [], []
    total, k = len(leagues) * (last_year - first_year + 1), 0
    for lg in leagues:
        for y in range(first_year, last_year + 1):
            k += 1
            print(f"  [{k:>3}/{total}] {LEAGUES.get(lg, lg):22} saison {y}/{y + 1} … ", end="", flush=True)
            try:
                df = download(lg, y, cache_dir, force=(refresh_current and y == last_year))
                frames.append(df)
                print(f"{len(df)} matchs", flush=True)
            except Exception as e:  # saison absente, réseau…
                errors.append(f"{lg} {season_code(y)} : {e}")
                print("ERREUR", flush=True)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=ALL_COLS)
    return df.sort_values(["date", "league"], kind="stable").reset_index(drop=True), errors


def load_dev_mirror(folder: Path, league: str) -> pd.DataFrame:
    """Résultats réels (sans cotes) du miroir GitHub datasets/football-datasets — pour le développement."""
    frames = []
    for f in sorted(folder.glob("season-*.csv")):
        code = f.stem.split("-")[1]
        frames.append(normalize(pd.read_csv(f), league, code))
    return pd.concat(frames, ignore_index=True).sort_values("date", kind="stable").reset_index(drop=True)


def quality_report(df: pd.DataFrame) -> dict:
    played = df["result"].notna()
    return {
        "matches": int(len(df)), "played": int(played.sum()),
        "with_avg_odds": int(df["avg_h"].notna().sum()),
        "with_pinnacle_closing": int(df["psc_h"].notna().sum()),
        "duplicates": int(df.duplicated(["date", "home", "away"]).sum()),
        "first": str(df["date"].min().date()) if len(df) else None,
        "last": str(df["date"].max().date()) if len(df) else None,
    }
