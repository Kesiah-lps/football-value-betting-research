from __future__ import annotations

import os
from pathlib import Path

import yaml

from vbet.backtest import BetConfig


def root() -> Path:
    env = os.environ.get("VBET_HOME")
    if env:
        return Path(env)
    for p in Path(__file__).resolve().parents:
        if (p / "pyproject.toml").exists():
            return p
    return Path.cwd()


def settings() -> dict:
    f = root() / "config" / "settings.yaml"
    return yaml.safe_load(f.read_text(encoding="utf-8")) if f.exists() else {}


def bet_config(overrides: dict | None = None) -> BetConfig:
    s = settings()
    b = dict(s.get("betting", {}) or {})
    b["bankroll"] = float((s.get("paper", {}) or {}).get("bankroll", 1000))
    b.update(overrides or {})
    valid = BetConfig.__dataclass_fields__.keys()
    return BetConfig(**{k: v for k, v in b.items() if k in valid})


def db_path() -> Path:
    p = Path(os.environ.get("VBET_DB", "data/vbet.db"))
    return p if p.is_absolute() else root() / p
