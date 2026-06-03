"""
engine.py
=========

The public interface. Fit on a games frame, then project any matchup to get
P(over)/P(under) at any line for every segment, plus a one-call report for
the five target markets.

    engine = TotalsEngine().fit(games)
    proj = engine.project("Team_03", "Team_07", neutral=False)
    proj["FT"].over_under(154.5)          # -> OverUnder(p_over=..., ...)
    engine.market_report("Team_03", "Team_07",
                         lines={"Q1": 38.5, "H1": 76.5, "FT": 154.5})
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

from . import schema, simulate
from .ratings import SegmentRatings


@dataclass
class ProjectionResult:
    segment: str
    expected_total: float
    draws: np.ndarray
    residual_std: float

    def over_under(self, line: float) -> simulate.OverUnder:
        return simulate.over_under(self.draws, line)

    def fair_line(self) -> float:
        return simulate.fair_line(self.draws)

    def summary(self) -> dict:
        return {
            "segment": self.segment,
            "expected_total": round(self.expected_total, 1),
            "fair_line": self.fair_line(),
            "resid_std": round(self.residual_std, 1),
            "p10": float(np.percentile(self.draws, 10)),
            "p90": float(np.percentile(self.draws, 90)),
        }


class TotalsEngine:
    def __init__(self, segments=("Q1", "H1", "FT"),
                 alpha: float = 25.0, half_life_days: float | None = 240.0,
                 n_sims: int = 20000, method: str = "bootstrap", seed: int = 7):
        self.segment_names = list(segments)
        self.alpha = alpha
        self.half_life_days = half_life_days
        self.n_sims = n_sims
        self.method = method
        self.rng = np.random.default_rng(seed)
        self.models: dict[str, SegmentRatings] = {}

    # ---------------------------------------------------------------- fit
    def fit(self, df: pd.DataFrame) -> "TotalsEngine":
        schema.validate(df)
        for seg in self.segment_names:
            self.models[seg] = SegmentRatings(
                segment=seg, alpha=self.alpha,
                half_life_days=self.half_life_days).fit(df)
        return self

    # ------------------------------------------------------------ project
    def project(self, home_team, away_team, neutral: bool = False,
                home_rest: float | None = None,
                away_rest: float | None = None,
                home_3pr: float | None = None,
                away_3pr: float | None = None) -> dict[str, ProjectionResult]:
        """Project a matchup.

        Parameters
        ----------
        home_rest / away_rest : days since each team's last game.  Pass None
            to fall back to the model's rest_cap (treated as fully rested).
            Only used when the model was fitted with use_rest=True.
        home_3pr / away_3pr : three-point attempt rate (3PA/FGA) for each
            team.  When both are provided the distribution is scaled via
            simulate.three_pt_variance_multiplier to reflect the higher
            variance of high-3PT-rate matchups.  Omit (None) to skip.
        """
        var_mult = 1.0
        if home_3pr is not None and away_3pr is not None:
            var_mult = simulate.three_pt_variance_multiplier(home_3pr, away_3pr)

        out = {}
        for seg, model in self.models.items():
            mu = model.predict_total(home_team, away_team, neutral,
                                     home_rest=home_rest, away_rest=away_rest)
            draws = simulate.simulate_totals(
                mu, model.residuals_, n_sims=self.n_sims,
                method=self.method, rng=self.rng,
                variance_multiplier=var_mult)
            out[seg] = ProjectionResult(seg, mu, draws, model.residual_std())
        return out

    def market_report(self, home_team, away_team, lines: dict,
                       neutral: bool = False,
                       home_rest: float | None = None,
                       away_rest: float | None = None,
                       home_3pr: float | None = None,
                       away_3pr: float | None = None) -> pd.DataFrame:
        """lines maps segment -> line, e.g. {'Q1':38.5,'H1':76.5,'FT':154.5}.

        Returns the five target markets with model probabilities and the
        break-even decimal odds (1 / p) you'd need to be +EV.
        """
        proj = self.project(home_team, away_team, neutral,
                            home_rest=home_rest, away_rest=away_rest,
                            home_3pr=home_3pr, away_3pr=away_3pr)
        rows = []
        for label, (seg, side) in schema.TARGET_MARKETS.items():
            if seg not in lines:
                continue
            ou = proj[seg].over_under(lines[seg])
            p = ou.p_over if side == "over" else ou.p_under
            rows.append({
                "market": label, "segment": seg, "line": lines[seg],
                "model_prob": round(p, 4),
                "fair_line": proj[seg].fair_line(),
                "breakeven_odds": round(1 / p, 3) if p > 0 else float("inf"),
            })
        return pd.DataFrame(rows)


# ----------------------------------------------------------------- backtest
def walk_forward_eval(df: pd.DataFrame, segments=("Q1", "H1", "FT"),
                      min_train: int = 150, step: int = 25,
                      **engine_kwargs) -> pd.DataFrame:
    """Time-ordered out-of-sample check: train on the past, predict the next
    block, measure error of the expected total per segment.

    This validates the projection. To validate the *probabilities* you need
    real closing lines -- then track calibration and closing-line value (CLV),
    which is the only durable proof of edge. See README.
    """
    df = df.sort_values("date").reset_index(drop=True)
    recs = []
    i = min_train
    while i < len(df):
        train, test = df.iloc[:i], df.iloc[i:i + step]
        eng = TotalsEngine(segments=segments, **engine_kwargs).fit(train)
        for _, g in test.iterrows():
            proj = eng.project(g.home_team, g.away_team, bool(g.get("neutral", 0)))
            for seg in segments:
                actual = schema.segment_total(test.loc[[g.name]], seg).iloc[0]
                recs.append({"segment": seg,
                             "pred": proj[seg].expected_total,
                             "actual": actual})
        i += step

    r = pd.DataFrame(recs)
    return r.groupby("segment").apply(
        lambda x: pd.Series({
            "n": len(x),
            "MAE": (x.pred - x.actual).abs().mean(),
            "RMSE": np.sqrt(((x.pred - x.actual) ** 2).mean()),
            "bias": (x.pred - x.actual).mean(),
        }), include_groups=False).reindex(list(segments))
