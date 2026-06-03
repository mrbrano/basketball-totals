"""
ratings.py
==========

Opponent-adjusted scoring ratings for a single segment (Q1, H1 or FT).

Why a regression instead of raw averages?
-----------------------------------------
Raw team scoring averages confound a team's quality with the quality of the
schedule it faced -- fatal in international ball where league strength varies
wildly. We instead solve for every team's latent OFFENSIVE and DEFENSIVE
strength simultaneously.

Model (one row per team-as-offense, so each game contributes two rows):

    points_off = intercept
               + off[offense_team]          # how much this team scores
               + def[defense_team]          # how much this team concedes
               + home_coef * home_sign       # +1 home, -1 away, 0 neutral
               + rest_coef * rest_days       # fatigue (optional)
               + noise

Ridge regularisation does two jobs:
  * shrinks thin-sample teams toward the league mean (regression to the mean);
  * resolves the offense/defense collinearity (you could otherwise add a
    constant to all offenses and subtract it from all defenses) by selecting
    the minimum-norm solution -- so the fit is well-defined.

Recency: optional exponential time-decay via `half_life_days`, applied as
sklearn sample weights, so current form counts more than last season.

Rest days: when `use_rest=True` (default) and a `date` column is present,
the model adds a rest-days feature per team-as-offense (days since that
team's previous game, capped at `rest_cap`). This captures EuroLeague +
domestic double-schedule fatigue.

For an upcoming game the projected segment total is just:
    E[home_pts] + E[away_pts]
using the fitted coefficients. Unseen teams fall back to league average.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from . import schema


def _compute_rest_days(df: pd.DataFrame, cap: int = 14) -> pd.DataFrame:
    """
    Return a copy of df with two new columns:
        home_rest   days since the home team's previous game (capped at `cap`)
        away_rest   days since the away team's previous game (capped at `cap`)

    First appearance of a team gets the cap value (treated as fully rested).
    Requires a parsed `date` column.
    """
    df = df.copy()
    dates = pd.to_datetime(df["date"])
    last_game: dict[str, pd.Timestamp] = {}
    home_rest, away_rest = [], []

    for i, row in df.iterrows():
        d = dates[i]
        for side, col in [("home_team", home_rest), ("away_team", away_rest)]:
            team = row[side]
            if team in last_game:
                rest = (d - last_game[team]).days
                col.append(min(rest, cap))
            else:
                col.append(cap)
            last_game[team] = d

    df["home_rest"] = home_rest
    df["away_rest"] = away_rest
    return df


@dataclass
class SegmentRatings:
    segment: str
    alpha: float = 25.0           # ridge strength (more = more shrinkage to mean)
    half_life_days: float | None = 240.0  # None disables recency weighting
    use_rest: bool = True          # include rest-days feature when date is available
    rest_cap: int = 14             # days beyond this are treated as fully rested

    # learned parameters (filled by fit)
    intercept_: float = 0.0
    home_coef_: float = 0.0
    rest_coef_: float = 0.0        # points per rest day (for the offense team)
    off_: dict = field(default_factory=dict)
    def_: dict = field(default_factory=dict)
    residuals_: np.ndarray = field(default_factory=lambda: np.array([]))
    league_mean_total_: float = 0.0
    n_games_: int = 0
    _has_rest: bool = field(default=False, repr=False)

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame) -> "SegmentRatings":
        schema.validate(df)
        seg = self.segment

        has_rest = (self.use_rest and "date" in df.columns)
        self._has_rest = has_rest
        if has_rest:
            df = _compute_rest_days(df, cap=self.rest_cap)

        teams = sorted(set(df.home_team) | set(df.away_team))
        off_idx = {t: i for i, t in enumerate(teams)}
        def_idx = {t: i + len(teams) for i, t in enumerate(teams)}

        # feature layout: [off_0..off_n, def_0..def_n, home, rest?]
        n_base = 2 * len(teams) + 1
        home_col = n_base - 1
        rest_col = n_base if has_rest else None
        n_feat = n_base + (1 if has_rest else 0)

        rows, y, w = [], [], []
        weights = self._time_weights(df)

        for (_, g), gw in zip(df.iterrows(), weights):
            neutral = bool(g.get("neutral", 0))
            hp = schema.team_points(df.loc[[g.name]], "home", seg).iloc[0]
            ap = schema.team_points(df.loc[[g.name]], "away", seg).iloc[0]

            h_rest = float(g.get("home_rest", self.rest_cap)) if has_rest else 0.0
            a_rest = float(g.get("away_rest", self.rest_cap)) if has_rest else 0.0

            # home team as offense
            r = np.zeros(n_feat)
            r[off_idx[g.home_team]] = 1.0
            r[def_idx[g.away_team]] = 1.0
            r[home_col] = 0.0 if neutral else 1.0
            if has_rest:
                r[rest_col] = h_rest
            rows.append(r); y.append(hp); w.append(gw)

            # away team as offense
            r = np.zeros(n_feat)
            r[off_idx[g.away_team]] = 1.0
            r[def_idx[g.home_team]] = 1.0
            r[home_col] = 0.0 if neutral else -1.0
            if has_rest:
                r[rest_col] = a_rest
            rows.append(r); y.append(ap); w.append(gw)

        X = np.asarray(rows)
        y = np.asarray(y, dtype=float)
        w = np.asarray(w, dtype=float)

        model = Ridge(alpha=self.alpha, fit_intercept=True)
        model.fit(X, y, sample_weight=w)

        self.intercept_ = float(model.intercept_)
        self.home_coef_ = float(model.coef_[home_col])
        self.rest_coef_ = float(model.coef_[rest_col]) if has_rest else 0.0
        self.off_ = {t: float(model.coef_[off_idx[t]]) for t in teams}
        self.def_ = {t: float(model.coef_[def_idx[t]]) for t in teams}
        self.n_games_ = len(df)
        self.league_mean_total_ = float(schema.segment_total(df, seg).mean())

        # residuals of the TOTAL (what the simulator bootstraps from)
        pred_tot = np.array([
            self.predict_total(g.home_team, g.away_team,
                               bool(g.get("neutral", 0)),
                               home_rest=float(g.get("home_rest", self.rest_cap)),
                               away_rest=float(g.get("away_rest", self.rest_cap)))
            for _, g in df.iterrows()
        ])
        actual_tot = schema.segment_total(df, seg).to_numpy(dtype=float)
        self.residuals_ = actual_tot - pred_tot
        return self

    # ----------------------------------------------------------- prediction
    def predict_team_points(self, off_team, def_team, home_sign,
                            rest_days: float | None = None) -> float:
        o = self.off_.get(off_team, 0.0)
        d = self.def_.get(def_team, 0.0)
        r = self.rest_coef_ * (rest_days if rest_days is not None else self.rest_cap)
        return self.intercept_ + o + d + self.home_coef_ * home_sign + r

    def predict_total(self, home_team, away_team, neutral: bool = False,
                      home_rest: float | None = None,
                      away_rest: float | None = None) -> float:
        hs = 0.0 if neutral else 1.0
        as_ = 0.0 if neutral else -1.0
        hp = self.predict_team_points(home_team, away_team, hs,
                                      rest_days=home_rest)
        ap = self.predict_team_points(away_team, home_team, as_,
                                      rest_days=away_rest)
        return hp + ap

    # --------------------------------------------------------------- helpers
    def _time_weights(self, df: pd.DataFrame) -> np.ndarray:
        if self.half_life_days is None or "date" not in df.columns:
            return np.ones(len(df))
        dates = pd.to_datetime(df["date"])
        age_days = (dates.max() - dates).dt.days.to_numpy(dtype=float)
        decay = np.log(2) / float(self.half_life_days)
        return np.exp(-decay * age_days)

    def residual_std(self) -> float:
        return float(np.std(self.residuals_)) if len(self.residuals_) else float("nan")

    def team_strength_table(self) -> pd.DataFrame:
        """Per-team offensive / defensive deltas vs league average for this segment."""
        teams = sorted(self.off_)
        return pd.DataFrame({
            "off_delta": [self.off_[t] for t in teams],
            "def_delta": [self.def_[t] for t in teams],
        }, index=teams).sort_values("off_delta", ascending=False)
