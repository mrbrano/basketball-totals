"""
schema.py
=========

The single source of truth for what a "games" table looks like.

One row == one game. Quarter POINTS are required (they drive the segment
models). Full-game box stats are optional but unlock possession / efficiency
context. This mirrors what you actually get from free sources: Sofascore /
Flashscore give per-quarter points + final box stats; segment-level box
stats are rarely free, so the engine never assumes them.

To use real data: produce a pandas DataFrame with (at least) the REQUIRED
columns below. Column names are deliberately simple so a scraper can map
onto them directly.
"""

from __future__ import annotations

# --- identity / context ------------------------------------------------------
ID_COLS = ["game_id", "date", "league", "home_team", "away_team", "neutral"]
# neutral: 1 if neutral court (FIBA tournaments etc.), else 0

# --- quarter points (REQUIRED) ----------------------------------------------
QUARTER_COLS = [
    "home_q1", "home_q2", "home_q3", "home_q4",
    "away_q1", "away_q2", "away_q3", "away_q4",
]

# --- full-game box stats (OPTIONAL -> enables possessions/efficiency) --------
BOX_COLS = [
    "home_fga", "home_fta", "home_tov", "home_oreb",
    "away_fga", "away_fta", "away_tov", "away_oreb",
]

REQUIRED_COLS = ID_COLS + QUARTER_COLS
ALL_COLS = ID_COLS + QUARTER_COLS + BOX_COLS

# --- segment definitions -----------------------------------------------------
# Which quarter suffixes sum into each segment, per side.
SEGMENTS: dict[str, list[str]] = {
    "Q1": ["q1"],
    "H1": ["q1", "q2"],
    "FT": ["q1", "q2", "q3", "q4"],
}

# Human labels for the five target markets, mapped to (segment, side).
TARGET_MARKETS = {
    "Q1 over":        ("Q1", "over"),
    "Halftime over":  ("H1", "over"),
    "Halftime under": ("H1", "under"),
    "Full-time over": ("FT", "over"),
    "Full-time under":("FT", "under"),
}


def team_points(df, side: str, segment: str):
    """Sum a side's points for a segment, e.g. team_points(df, 'home', 'H1')."""
    cols = [f"{side}_{q}" for q in SEGMENTS[segment]]
    return df[cols].sum(axis=1)


def segment_total(df, segment: str):
    """Combined (home+away) total points for a segment."""
    return team_points(df, "home", segment) + team_points(df, "away", segment)


def validate(df) -> None:
    """Raise if required columns are missing."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"games frame is missing required columns: {missing}")
