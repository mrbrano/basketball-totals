"""
calibration.py
==============

Validate that the model's probabilities are honest, not just that its
expected totals are accurate.  walk_forward_eval tells you MAE/RMSE on the
point estimate; calibration tells you whether "55% confidence" actually hits
~55% of the time.

Usage
-----
    from bball_totals.calibration import calibration_report

    records = []   # collect from a backtest loop
    for game in test_games:
        proj = engine.project(game.home_team, game.away_team)
        ou = proj["FT"].over_under(closing_line)
        records.append({
            "model_prob": ou.p_over,
            "outcome":    1 if actual_total > closing_line else 0,
        })

    df = pd.DataFrame(records)
    report = calibration_report(df["model_prob"], df["outcome"])
    print(report["summary"])
    print(report["reliability_curve"])

Functions
---------
brier_score         Mean squared error between probabilities and outcomes.
log_loss            Mean negative log-likelihood.
reliability_curve   Bin probabilities and compare mean prob vs hit rate.
calibration_report  All three in one call, returns a dict.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Lower is better. Perfect = 0, uninformed = 0.25."""
    p = np.asarray(probs, dtype=float)
    o = np.asarray(outcomes, dtype=float)
    return float(np.mean((p - o) ** 2))


def log_loss(probs: np.ndarray, outcomes: np.ndarray,
             eps: float = 1e-7) -> float:
    """Mean negative log-likelihood. Lower is better."""
    p = np.clip(np.asarray(probs, dtype=float), eps, 1 - eps)
    o = np.asarray(outcomes, dtype=float)
    return float(-np.mean(o * np.log(p) + (1 - o) * np.log(1 - p)))


def reliability_curve(probs: np.ndarray, outcomes: np.ndarray,
                      n_bins: int = 10) -> pd.DataFrame:
    """
    Bucket predictions into n_bins equal-width probability bins.

    Returns a DataFrame with columns:
        bin_center   midpoint of the probability bucket
        mean_pred    average model probability in the bucket
        hit_rate     fraction of outcomes == 1
        n            number of observations
        gap          hit_rate - mean_pred  (positive = under-confident)
    """
    p = np.asarray(probs, dtype=float)
    o = np.asarray(outcomes, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi)
        if lo == edges[-2]:          # include right edge in last bin
            mask = (p >= lo) & (p <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        mean_pred = float(p[mask].mean())
        hit_rate = float(o[mask].mean())
        rows.append({
            "bin_center": round((lo + hi) / 2, 3),
            "mean_pred":  round(mean_pred, 4),
            "hit_rate":   round(hit_rate, 4),
            "n":          n,
            "gap":        round(hit_rate - mean_pred, 4),
        })
    return pd.DataFrame(rows)


def calibration_report(probs: np.ndarray, outcomes: np.ndarray,
                       n_bins: int = 10) -> dict:
    """
    Return a dict with:
        summary           pd.Series  — brier, log_loss, n, mean_prob, hit_rate
        reliability_curve pd.DataFrame — per-bin stats
    """
    p = np.asarray(probs, dtype=float)
    o = np.asarray(outcomes, dtype=float)
    summary = pd.Series({
        "n":          len(p),
        "mean_prob":  round(float(p.mean()), 4),
        "hit_rate":   round(float(o.mean()), 4),
        "brier":      round(brier_score(p, o), 5),
        "log_loss":   round(log_loss(p, o), 5),
    })
    return {
        "summary": summary,
        "reliability_curve": reliability_curve(p, o, n_bins=n_bins),
    }
