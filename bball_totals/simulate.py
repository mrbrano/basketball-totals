"""
simulate.py
===========

Turn an expected segment total into a probability for any line.

Predicting only the MEAN total is the classic mistake: two games with the
same expected total can have very different P(over) if one is more variable
(e.g. a high three-point-rate team has fatter tails). Over/under lives in the
distribution, not the point estimate.

Default method: residual bootstrap. We draw the simulated total as

    total = expected_total + variance_multiplier * bootstrap_sample(residuals)

This is non-parametric: it inherits the real shape of the segment's
prediction errors -- including the heavier relative variance of Q1, where a
Gaussian assumption is shaky (a quarter is only ~18-20 possessions a side).

Optional method: 'normal' (fast parametric fallback) using the residual std.

Three-point-rate variance scaling
----------------------------------
A game between two high-3PT-rate teams has the same *expected* total as a
low-pace, low-3PT game but a fatter distribution -- threes are binary and
clustered, so the variance is higher. Pass `variance_multiplier > 1.0` to
stretch the residual draws around the expected total without moving the mean.

    multiplier = 1.0 + three_pt_factor * (home_3pr + away_3pr - baseline_3pr)

where `three_pt_factor` is a tunable sensitivity (default 1.5) and
`baseline_3pr` is the league-average three-point rate (~0.35 for FIBA).

Helper: `three_pt_variance_multiplier(home_3pr, away_3pr, ...)`.

Totals are integers, so we round each simulated total before comparing to the
line. With an integer line you therefore get a genuine push probability;
half-point lines never push.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class OverUnder:
    line: float
    p_over: float
    p_under: float
    p_push: float


def three_pt_variance_multiplier(home_3pr: float, away_3pr: float,
                                  baseline_3pr: float = 0.35,
                                  three_pt_factor: float = 1.5) -> float:
    """
    Return a variance multiplier > 1 when the matchup has above-average
    three-point rates, and < 1 when both teams shoot fewer threes than average.

    Parameters
    ----------
    home_3pr / away_3pr : three-point attempt rate for each team
        (3PA / FGA, typically 0.25–0.50 for FIBA).
    baseline_3pr        : league-average 3PA/FGA (~0.35 FIBA, ~0.40 NBA).
    three_pt_factor     : sensitivity; 1.5 means a team 10pp above average
                          widens the distribution by ~7.5%.

    The multiplier is clipped to [0.8, 1.5] so an extreme value can't blow
    up the distribution.
    """
    excess = (home_3pr + away_3pr) / 2.0 - baseline_3pr
    multiplier = 1.0 + three_pt_factor * excess
    return float(np.clip(multiplier, 0.8, 1.5))


def simulate_totals(expected_total: float,
                    residuals: np.ndarray,
                    n_sims: int = 20000,
                    method: str = "bootstrap",
                    rng: np.random.Generator | None = None,
                    variance_multiplier: float = 1.0) -> np.ndarray:
    """Return an array of simulated (rounded, non-negative) segment totals.

    Parameters
    ----------
    variance_multiplier : scale the spread of residuals around the expected
        total without shifting the mean.  Use `three_pt_variance_multiplier`
        to derive this from team 3PT rates.  Default 1.0 (no adjustment).
    """
    rng = rng or np.random.default_rng()
    if method == "bootstrap":
        if residuals is None or len(residuals) == 0:
            raise ValueError("bootstrap needs a non-empty residual array")
        raw = rng.choice(residuals, size=n_sims, replace=True)
        draws = expected_total + variance_multiplier * raw
    elif method == "normal":
        sigma = float(np.std(residuals)) if len(residuals) else 0.0
        draws = rng.normal(expected_total, variance_multiplier * sigma, size=n_sims)
    else:
        raise ValueError(f"unknown method: {method!r}")
    return np.clip(np.rint(draws), 0, None)


def over_under(draws: np.ndarray, line: float) -> OverUnder:
    """P(over), P(under), P(push) for a line, given simulated totals."""
    over = float(np.mean(draws > line))
    under = float(np.mean(draws < line))
    push = float(np.mean(draws == line))   # ~0 for half-point lines
    return OverUnder(line=line, p_over=over, p_under=under, p_push=push)


def fair_line(draws: np.ndarray) -> float:
    """The 50/50 line (median of the simulated distribution)."""
    return float(np.median(draws))
