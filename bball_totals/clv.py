"""
clv.py
======

Closing-line value (CLV) tracking.

CLV is the only durable proof of edge: consistently beating the closing
number means you're better than the market at pricing the outcome.

Definitions
-----------
    model_prob      your model's probability for the bet side
    closing_prob    implied probability from the closing line (no-vig or raw)
    clv             model_prob - closing_prob  (positive = you were right
                    to back that side vs where the market settled)

    For raw (vigged) odds convert to implied prob then remove vig before
    passing here.  Helper: `implied_prob(decimal_odds)`.

Usage
-----
    from bball_totals.clv import implied_prob, clv_report

    records = []
    for bet in settled_bets:
        records.append({
            "market":       bet.label,
            "model_prob":   bet.model_prob,
            "closing_prob": implied_prob(bet.closing_decimal_odds),
            "bet_prob":     implied_prob(bet.bet_decimal_odds),
            "outcome":      bet.won,          # 1 / 0
            "stake":        bet.stake,
        })

    df = pd.DataFrame(records)
    report = clv_report(df)
    print(report["summary"])
    print(report["by_market"])
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def implied_prob(decimal_odds: float | np.ndarray) -> float | np.ndarray:
    """Raw implied probability from decimal odds (includes the vig)."""
    return 1.0 / np.asarray(decimal_odds, dtype=float)


def remove_vig(p_over: float, p_under: float) -> tuple[float, float]:
    """
    Strip the bookmaker margin from a two-way market, returning fair
    (no-vig) probabilities that sum to 1.0.
    """
    total = p_over + p_under
    return p_over / total, p_under / total


def clv_report(df: pd.DataFrame) -> dict:
    """
    Compute CLV statistics over a set of settled bets.

    Required columns
    ----------------
    model_prob      float   model probability for the backed side
    closing_prob    float   no-vig implied prob at closing
    outcome         int     1 = won, 0 = lost

    Optional columns
    ----------------
    market          str     market label (for per-market breakdown)
    bet_prob        float   no-vig implied prob at time of bet
                            (if present, also reports open-to-close CLV)
    stake           float   stake per bet (default 1.0 for all)

    Returns a dict with:
        summary     pd.Series   aggregate stats
        by_market   pd.DataFrame per-market breakdown (if 'market' in df)
        bets        pd.DataFrame input df augmented with per-row clv column
    """
    df = df.copy()
    if "stake" not in df.columns:
        df["stake"] = 1.0

    df["clv"] = df["model_prob"] - df["closing_prob"]

    if "bet_prob" in df.columns:
        df["otc_clv"] = df["bet_prob"] - df["closing_prob"]

    n = len(df)
    wins = df["outcome"].sum()
    total_stake = df["stake"].sum()
    pnl = ((df["outcome"] * (1 / df["closing_prob"] - 1)
            - (1 - df["outcome"])) * df["stake"]).sum()

    summary_data = {
        "n_bets":       n,
        "win_rate":     round(wins / n, 4) if n else float("nan"),
        "mean_clv":     round(df["clv"].mean(), 4),
        "clv_positive": int((df["clv"] > 0).sum()),
        "clv_pct_pos":  round((df["clv"] > 0).mean(), 4),
        "roi":          round(pnl / total_stake, 4) if total_stake else float("nan"),
        "total_stake":  round(total_stake, 2),
        "pnl":          round(pnl, 2),
    }
    if "otc_clv" in df.columns:
        summary_data["mean_otc_clv"] = round(df["otc_clv"].mean(), 4)

    summary = pd.Series(summary_data)

    by_market = pd.DataFrame()
    if "market" in df.columns:
        def _agg(g):
            n_g = len(g)
            gstake = g["stake"].sum()
            gpnl = ((g["outcome"] * (1 / g["closing_prob"] - 1)
                     - (1 - g["outcome"])) * g["stake"]).sum()
            row = {
                "n":           n_g,
                "win_rate":    round(g["outcome"].mean(), 4),
                "mean_clv":    round(g["clv"].mean(), 4),
                "clv_pct_pos": round((g["clv"] > 0).mean(), 4),
                "roi":         round(gpnl / gstake, 4) if gstake else float("nan"),
            }
            if "otc_clv" in g.columns:
                row["mean_otc_clv"] = round(g["otc_clv"].mean(), 4)
            return pd.Series(row)

        by_market = df.groupby("market").apply(_agg, include_groups=False)

    return {"summary": summary, "by_market": by_market, "bets": df}
