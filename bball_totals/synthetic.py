"""
synthetic.py
============

Generate realistic-but-fake FIBA-style games so you can run the whole engine
before wiring up a scraper. Replace this with real data by producing a frame
that matches schema.ALL_COLS.

FIBA / EuroLeague reality baked in:
  * 40-minute games (4 x 10), full-game totals ~150-160
  * each team has latent offensive & defensive strength + a pace tendency
  * home-court bump (~3 pts), neutral-court games for "tournament" rounds
  * Q1 a touch slower (teams feeling out), 2nd half slightly higher scoring
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from . import schema

_QUARTER_SHARE = np.array([0.235, 0.255, 0.250, 0.260])  # mean fraction per Q


def make_league(n_teams: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = [f"Team_{i:02d}" for i in range(n_teams)]
    return pd.DataFrame({
        "team": teams,
        "off": rng.normal(0, 6, n_teams),    # pts vs avg added on offense
        "def": rng.normal(0, 6, n_teams),    # pts vs avg conceded
        "pace": rng.normal(0, 4, n_teams),   # extra possessions tendency
    }).set_index("team")


def make_games(n_games: int = 400, n_teams: int = 12, seed: int = 0,
               start="2025-09-15") -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    league = make_league(n_teams, seed)
    teams = list(league.index)
    base_team_pts = 78.0          # league-avg points per team per game
    home_adv = 3.0

    dates = pd.to_datetime(start) + pd.to_timedelta(
        np.sort(rng.integers(0, 240, n_games)), unit="D")

    rows = []
    for gi in range(n_games):
        h, a = rng.choice(teams, size=2, replace=False)
        neutral = int(rng.random() < 0.12)

        # expected points for each side: own offense vs opp defense + home
        h_mu = base_team_pts + league.loc[h, "off"] + league.loc[a, "def"] \
            + (0 if neutral else home_adv) + 0.5 * (league.loc[h, "pace"] + league.loc[a, "pace"])
        a_mu = base_team_pts + league.loc[a, "off"] + league.loc[h, "def"] \
            + (0 if neutral else -home_adv) + 0.5 * (league.loc[h, "pace"] + league.loc[a, "pace"])

        h_total = max(40, rng.normal(h_mu, 8))
        a_total = max(40, rng.normal(a_mu, 8))

        h_q = _split_quarters(h_total, rng)
        a_q = _split_quarters(a_total, rng)

        # crude but consistent box stats (pace-linked)
        row = dict(game_id=f"G{gi:04d}", date=dates[gi], league="SYN",
                   home_team=h, away_team=a, neutral=neutral)
        for i in range(4):
            row[f"home_q{i+1}"] = h_q[i]
            row[f"away_q{i+1}"] = a_q[i]
        _add_box(row, "home", h_q.sum(), league.loc[h, "pace"], rng)
        _add_box(row, "away", a_q.sum(), league.loc[a, "pace"], rng)
        rows.append(row)

    return pd.DataFrame(rows)[schema.ALL_COLS]


def _split_quarters(total: float, rng) -> np.ndarray:
    shares = _QUARTER_SHARE + rng.normal(0, 0.03, 4)
    shares = np.clip(shares, 0.15, 0.35)
    shares /= shares.sum()
    q = np.rint(total * shares).astype(int)
    return np.clip(q, 5, None)


def _add_box(row: dict, side: str, pts: float, pace_tend: float, rng) -> None:
    poss = 72 + pace_tend + rng.normal(0, 3)
    fta = max(8, rng.normal(20, 4))
    tov = max(5, rng.normal(13, 3))
    oreb = max(3, rng.normal(9, 3))
    # invert POSS = FGA - OREB + TOV + 0.44*FTA  ->  FGA
    fga = poss + oreb - tov - 0.44 * fta
    row[f"{side}_fga"] = round(max(40, fga), 1)
    row[f"{side}_fta"] = round(fta, 1)
    row[f"{side}_tov"] = round(tov, 1)
    row[f"{side}_oreb"] = round(oreb, 1)
