# bball_totals

A compact, fully-free engine for basketball **totals** markets across time
segments — built for international ball (FIBA / EuroLeague, 40-minute games).

It produces probabilities for your five target markets:

| Market          | Segment | Output            |
|-----------------|---------|-------------------|
| 1st Quarter over | `Q1`   | P(over)           |
| Halftime over    | `H1`   | P(over)           |
| Halftime under   | `H1`   | P(under)          |
| Full-time over   | `FT`   | P(over)           |
| Full-time under  | `FT`   | P(under)          |

## Install & run

```bash
pip install numpy pandas scikit-learn
python run_example.py
```

That runs the whole pipeline on synthetic data: it fits the ratings, projects
a matchup, prints the five markets, sweeps a line, and shows out-of-sample
accuracy.

## How it works (one engine, three segments)

Every market is the same problem — the distribution of points in a time window
vs a line — so there is a single engine, not five models.

1. **`possessions.py`** — pace & efficiency from box scores
   (`POSS = FGA − OREB + TOV + 0.44·FTA`; for 40-min games, per-game = per-40).
   Context only; the projection runs off points.
2. **`ratings.py`** — *opponent-adjusted* scoring ratings per segment. A ridge
   regression solves every team's offensive and defensive strength at once,
   shrinking thin-sample teams toward the league mean and resolving the
   offense/defense collinearity. Optional exponential recency weighting
   (`half_life_days`).
3. **`simulate.py`** — residual-bootstrap Monte Carlo. The expected total plus
   resampled real prediction errors → the full distribution → P(over)/P(under)
   for any line. Non-parametric, so it captures Q1's heavier relative variance.
4. **`engine.py`** — `TotalsEngine`: fit → project → `market_report`.

## Usage

```python
from bball_totals import TotalsEngine, synthetic

games  = synthetic.make_games(n_games=500)        # <-- swap for real data
engine = TotalsEngine(alpha=25, half_life_days=240).fit(games)

proj = engine.project("Team_03", "Team_07", neutral=False)
proj["FT"].over_under(154.5)        # OverUnder(p_over=…, p_under=…, p_push=…)
proj["Q1"].fair_line()              # the model's 50/50 line

engine.market_report("Team_03", "Team_07",
                     lines={"Q1": 38.5, "H1": 76.5, "FT": 154.5})
```

`breakeven_odds` in the report is `1 / model_prob` — the decimal price you'd
need to beat to be +EV at that probability.

> Integer lines: `p_over + p_under < 1` because the remainder is push
> probability. Use half-point lines (e.g. 154.5) to avoid pushes.

## Plugging in real data

Build a pandas DataFrame matching `schema.ALL_COLS`. **Required:** game id,
date, league, home/away team, `neutral` flag, and the eight quarter-point
columns. **Optional:** full-game box stats (`*_fga/_fta/_tov/_oreb`) — these
only power the pace/efficiency context, not the projection, so quarter points
alone are enough to get all five markets.

Free sources that fit this schema:
- **Sofascore / Flashscore** — per-quarter & halftime points across 70–500+
  leagues (scrape their internal JSON feeds; rate-limit and identify yourself).
- **`BRScraper`** (PyPI) — Basketball-Reference box scores incl. EuroLeague,
  EuroCup, Olympics, and many domestic leagues.
- **api-basketball.com** / **Highlightly** — free tiers (~100 req/day) for the
  daily slate and live quarter breakdowns.

## Validating edge (read this before trusting it)

`engine.walk_forward_eval(...)` does a time-ordered out-of-sample check of the
**expected total** (MAE/RMSE/bias per segment). That validates the projection.

It does **not** prove you can beat the market. For that you need real **closing
lines**, then:
- **Calibration** — when the model says 55%, does it hit ~55%? (reliability curve, Brier/log-loss)
- **Closing-line value (CLV)** — are you consistently on the right side of the closing number? CLV is the only durable signal of edge.

Realistic expectation: full-game totals on major comps are sharply priced. The
softer ground is lower-liquidity leagues and the **derivative markets here**
(Q1, 1H), which books often price as mechanical fractions of the full line.

## Tuning knobs

- `alpha` — ridge strength. Higher = more shrinkage toward league average
  (good with few games / volatile teams); lower = trusts team-specific signal.
- `half_life_days` — recency. Shorter weights current form harder.
- `method="normal"` — fast Gaussian fallback instead of bootstrap.
- `n_sims` — Monte Carlo resolution (20k–40k is plenty).

## Sensible next extensions

- Rest days / schedule density (EuroLeague + domestic = fatigue).
- Three-point-rate as a variance driver (same mean, fatter over/under tails).
- Possession-level simulation using the pace table for in-play / live totals.
