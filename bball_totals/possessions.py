"""
possessions.py
==============

Pace / efficiency context from full-game box scores.

Possessions per team (standard estimator):
    POSS = FGA - OREB + TOV + 0.44 * FTA

Offensive rating:
    ORtg = 100 * points / possessions

Pace (FIBA / EuroLeague games are 40 minutes, so per-game possessions ARE
per-40 possessions -- no rescaling needed, unlike NBA's 48 minutes).

These are not required by the segment models (which work off points), but
they give you opponent-agnostic context and feed an optional possession-based
simulation mode later.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from . import schema


def estimate_possessions(fga, fta, tov, oreb):
    """Standard possession estimate. Accepts scalars or arrays."""
    return fga - oreb + tov + 0.44 * fta


def add_possession_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with possessions, ORtg and game pace added.

    Silently no-ops (returns df unchanged) if box-score columns are absent.
    """
    if not all(c in df.columns for c in schema.BOX_COLS):
        return df

    out = df.copy()
    for side in ("home", "away"):
        out[f"{side}_poss"] = estimate_possessions(
            out[f"{side}_fga"], out[f"{side}_fta"],
            out[f"{side}_tov"], out[f"{side}_oreb"],
        )
        pts = schema.team_points(out, side, "FT")
        out[f"{side}_ortg"] = 100.0 * pts / out[f"{side}_poss"].replace(0, np.nan)

    # Game pace: average of the two teams' possessions (already per-40 in FIBA).
    out["game_pace"] = (out["home_poss"] + out["away_poss"]) / 2.0
    return out


def team_pace_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-team average pace and offensive/defensive efficiency.

    Useful as a sanity check and for spotting fast/slow teams. Opponent
    adjustment for the actual projection happens in ratings.py.
    """
    df = add_possession_columns(df)
    if "game_pace" not in df.columns:
        raise ValueError("box-score columns required for the pace table")

    rows = []
    for _, g in df.iterrows():
        rows.append(dict(team=g.home_team, poss=g.home_poss,
                         pts_for=schema.team_points(df.loc[[g.name]], "home", "FT").iloc[0],
                         pts_against=schema.team_points(df.loc[[g.name]], "away", "FT").iloc[0]))
        rows.append(dict(team=g.away_team, poss=g.away_poss,
                         pts_for=schema.team_points(df.loc[[g.name]], "away", "FT").iloc[0],
                         pts_against=schema.team_points(df.loc[[g.name]], "home", "FT").iloc[0]))
    t = pd.DataFrame(rows)
    agg = t.groupby("team").agg(
        games=("poss", "size"),
        pace=("poss", "mean"),
        ortg=("pts_for", lambda s: 100 * s.sum() / t.loc[s.index, "poss"].sum()),
        drtg=("pts_against", lambda s: 100 * s.sum() / t.loc[s.index, "poss"].sum()),
    )
    agg["net"] = agg["ortg"] - agg["drtg"]
    return agg.sort_values("net", ascending=False)
