"""
loaders.py
==========

Read real game data into the bball_totals schema.

Quick start
-----------
    from bball_totals.loaders import from_csv

    games = from_csv("my_games.csv")          # auto-detects column names
    # or with an explicit column mapping:
    games = from_csv("sofascore_export.csv", column_map={
        "match_id":   "game_id",
        "match_date": "date",
        ...
    })

Column map
----------
The CSV only needs the REQUIRED columns (id, date, league, teams, neutral,
eight quarter-point columns).  The optional box-stat columns are loaded when
present and silently ignored when absent.

If your CSV uses different column names, pass a column_map dict:
    {  <your_csv_col>: <schema_col>, ... }

Source templates
----------------
See `COLUMN_TEMPLATES` at the bottom of this file for ready-made mappings
for common free data sources.

Validation
----------
from_csv calls schema.validate() before returning, so you get a clear error
message if required columns are missing rather than a confusing downstream
crash.
"""

from __future__ import annotations
import pandas as pd
from . import schema


def from_csv(path: str,
             column_map: dict[str, str] | None = None,
             date_format: str | None = None) -> pd.DataFrame:
    """
    Load a CSV file into a validated games DataFrame.

    Parameters
    ----------
    path         : path to the CSV file
    column_map   : optional {csv_col -> schema_col} rename dict
    date_format  : optional strftime format for parsing the date column
                   (e.g. "%d/%m/%Y").  pandas will auto-detect if None.

    Returns
    -------
    pd.DataFrame matching (at least) schema.REQUIRED_COLS, date parsed,
    neutral column coerced to int.
    """
    df = pd.read_csv(path)

    if column_map:
        df = df.rename(columns=column_map)

    # parse date
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], format=date_format,
                                    dayfirst=False, infer_datetime_format=True)

    # neutral is sometimes a bool string
    if "neutral" in df.columns:
        df["neutral"] = df["neutral"].map(
            lambda v: 1 if str(v).strip().lower() in ("1", "true", "yes") else 0
        ).fillna(0).astype(int)
    else:
        df["neutral"] = 0

    # keep only schema columns that are present (drop unknown extras)
    keep = [c for c in schema.ALL_COLS if c in df.columns]
    df = df[keep]

    # quarter-point columns must be integer (some sources give floats)
    for col in schema.QUARTER_COLS:
        if col in df.columns:
            df[col] = df[col].round().astype(int)

    schema.validate(df)
    return df.reset_index(drop=True)


def from_dataframe(df: pd.DataFrame,
                   column_map: dict[str, str] | None = None) -> pd.DataFrame:
    """
    Accept an already-loaded DataFrame (e.g. from a scraper) and normalise
    it into the bball_totals schema.  Same logic as from_csv minus the file
    read step.
    """
    df = df.copy()
    if column_map:
        df = df.rename(columns=column_map)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], infer_datetime_format=True)
    if "neutral" not in df.columns:
        df["neutral"] = 0
    df["neutral"] = df["neutral"].map(
        lambda v: 1 if str(v).strip().lower() in ("1", "true", "yes") else 0
    ).fillna(0).astype(int)
    keep = [c for c in schema.ALL_COLS if c in df.columns]
    df = df[keep]
    for col in schema.QUARTER_COLS:
        if col in df.columns:
            df[col] = df[col].round().astype(int)
    schema.validate(df)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Column templates for common free data sources
# ---------------------------------------------------------------------------

COLUMN_TEMPLATES: dict[str, dict[str, str]] = {
    # fetch_games.py output (the recommended pipeline for this project)
    # Produced by running:  python fetch_games.py --league euroleague --season 2025
    "fetch_games": {
        # identity cols are already correctly named — no rename needed
        # pass an empty dict or omit column_map entirely
    },

    # api-basketball.com (free tier: ~100 req/day)
    # GET /games?league=...&season=... returns JSON; flatten before passing.
    # This is what fetch_games.py uses internally for quarter scores.
    "api_basketball": {
        "id":                   "game_id",
        "date":                 "date",
        "league.name":          "league",
        "teams.home.name":      "home_team",
        "teams.away.name":      "away_team",
        "scores.home.quarter_1":"home_q1",
        "scores.home.quarter_2":"home_q2",
        "scores.home.quarter_3":"home_q3",
        "scores.home.quarter_4":"home_q4",
        "scores.away.quarter_1":"away_q1",
        "scores.away.quarter_2":"away_q2",
        "scores.away.quarter_3":"away_q3",
        "scores.away.quarter_4":"away_q4",
    },
}
