# bball_totals — Technical Progress Summary
**Last updated:** June 2026

---

## Project Goal

A basketball totals markets engine for FIBA-rules (40-minute) European leagues, targeting five markets per game:
1. Q1 over
2. Halftime over
3. Halftime under
4. Full-time over
5. Full-time under

---

## What Was Built

### Python Package: `bball_totals/`

| Module | Purpose |
|---|---|
| `schema.py` | Defines required/optional columns, segment definitions, `validate()` |
| `ratings.py` | Ridge regression for opponent-adjusted team ratings per segment (Q1/H1/FT). Supports rest-days feature and time-decay weighting. |
| `simulate.py` | Residual bootstrap Monte Carlo (10,000 draws). Includes `three_pt_variance_multiplier()` — scales distribution width for high-3PT-rate matchups (clipped to [0.8, 1.5]). |
| `engine.py` | `TotalsEngine` — fits models, exposes `project()` and `market_report()`. `walk_forward_eval()` for out-of-sample backtesting. |
| `calibration.py` | Brier score, log-loss, reliability curves for probability calibration. |
| `clv.py` | Closing-Line Value (CLV) tracking — the durable proof of edge. |
| `loaders.py` | `from_csv()` / `from_dataframe()` with column mapping templates. |
| `synthetic.py` | Synthetic data generation for testing. |

### Data Fetch Pipeline: `fetch_games.py`

Single script that pulls quarter scores for all active European leagues.

**Two-source architecture:**
- **Basketball-Reference** — schedule/team-name normalisation only. Only covers EuroLeague and EuroCup (`bbref_coverage=True`). National leagues skip this entirely.
- **Sofascore API4 (RapidAPI)** — primary data source for all quarter scores. Endpoints confirmed working on current plan:
  - `GET /search?q=...` — tournament search
  - `GET /tournaments/{id}/seasons` — season ID discovery
  - `GET /tournaments/{id}/seasons/{sid}/events/last/{page}` — paginated game events

**Key CLI flags:**
```bash
python fetch_games.py                        # fetch all active leagues
python fetch_games.py --discover-season      # find season IDs for active leagues
python fetch_games.py --search-league "NAME" # find correct sofa_id for any league
python fetch_games.py --league lnb --season 2026 --no-stats
python fetch_games.py --list-leagues         # show status of all 10 configured leagues
```

---

## League Configuration

### Active (June 2026 — currently in playoffs)

| Key | League | sofa_id | sofa_season_id (25/26) |
|---|---|---|---|
| lba | LBA (Italy) | 262 | 79529 |
| bsl | BSL (Turkey) | 519 | 81036 |
| lnb | LNB Pro A (France) | 156 | 79100 |
| greece | GBL (Greece) | 304 | 83421 |
| israel | Premier League (Israel) | 1197 | 81980 |
| aba | ABA League (Adriatic) | 235 | 80150 |

### Off-season (resume ≈ October 2026 — set `active=True` + re-run `--discover-season --season 2027`)

| Key | League | sofa_id | sofa_season_id (24/25) |
|---|---|---|---|
| euroleague | EuroLeague | 138 | 63971 |
| eurocup | EuroCup | 141 | 63672 |
| vtb | VTB United League | 1438 | 64482 |

### Blocked on current RapidAPI plan

| Key | League | sofa_id | Reason |
|---|---|---|---|
| acb | ACB (Spain) | 264 | 403 Forbidden on seasons endpoint |

---

## RapidAPI Plan (Sofascore API4 by elis-lab)

- **500 requests/month, 1000 requests/hour**
- Statistics endpoint (`GET /event/{id}/statistics`) returns **401 Unauthorized** — not included in current plan tier
- All IDs confirmed via `--search-league` discovery
- All 25/26 season IDs confirmed via `--discover-season --season 2026`

---

## Dataset

**File:** `data/combined_lba_bsl_lnb_greece_israel_aba_2026.csv`

| Stat | Value |
|---|---|
| Games | 732 |
| Leagues | 6 |
| Teams | 93 |
| Date range | 2025-09-26 → 2026-06-03 |
| Required cols (Q1/H1/FT quarters) | ✓ Complete, 0 nulls |
| Box stats (FGA, FTA, TOV, OREB) | ✗ Not available (plan tier) |
| 3PT rate (home_3pr, away_3pr) | ✗ Not available (plan tier) |

**Per-league averages:**

| League | Avg FT | Avg Q1 | Std FT |
|---|---|---|---|
| ABA (Adriatic) | 168.2 | 43.2 | 18.5 |
| BSL (Turkey) | 161.4 | 42.8 | 16.9 |
| GBL (Greece) | 166.8 | 42.0 | 17.1 |
| LBA (Italy) | 169.8 | 41.3 | 15.1 |
| LNB (France) | 171.0 | 43.1 | 16.0 |
| Israel | 174.6 | 44.0 | 19.6 |

---

## Engine Performance

### In-sample residuals (732 games)

| Segment | Residual σ | MAE |
|---|---|---|
| Q1 | ±7.2 pts | 5.8 pts |
| H1 | ±10.2 pts | 8.0 pts |
| FT | ±15.7 pts | 12.7 pts |

### Walk-forward backtest (out-of-sample, 582 predictions)

| Segment | MAE | RMSE | Bias |
|---|---|---|---|
| Q1 | 6.1 pts | 7.6 pts | ~0 ✓ |
| H1 | 8.9 pts | 11.2 pts | −1.3 ⚠ |
| FT | 13.9 pts | 17.2 pts | ~0 ✓ |

**Note:** H1 bias of −1.3 pts (model slightly under-projects first-half totals). Monitor as dataset grows.

FT MAE of 13.9 pts on a ~170-pt total = **8.2% error rate** — competitive for a first-season model.

### Key findings

- **Israel** is the most volatile league (σ=19.6 FT) — widest distributions, largest edges possible but also largest misses
- **LBA Italy** is most predictable (σ=15.1) — tightest distributions
- **Olympiacos BC** — highest-rated offence AND second-best defence in dataset
- **3PT variance multiplier** defaults to 1.0 (can be supplied manually at prediction time)

---

## How to Use the Engine

```python
import pandas as pd
from bball_totals import TotalsEngine

# Load and fit
df = pd.read_csv("data/combined_lba_bsl_lnb_greece_israel_aba_2026.csv", parse_dates=["date"])
engine = TotalsEngine()
engine.fit(df)

# Raw projection (no book lines needed)
proj = engine.project("Paris Basketball", "Le Mans")
for seg, r in proj.items():
    print(f"{seg}: expected={r.expected_total:.1f}  fair_line={r.fair_line():.1f}  σ={r.residual_std:.1f}")

# Market report (compare against specific book lines)
report = engine.market_report(
    "Paris Basketball", "Le Mans",
    lines={"Q1": 45.5, "H1": 91.0, "FT": 178.0}
)
print(report)
# model_prob > 0.52 AND book offers > breakeven_odds → edge

# With manual 3PT rate input (if known)
proj = engine.project("Paris Basketball", "Le Mans", home_3pr=0.40, away_3pr=0.33)
```

---

## Key Technical Decisions

1. **Sofascore over api-basketball.com** — Sofascore API4 on RapidAPI is the only affordable source with per-quarter scores for European leagues.

2. **`/tournaments/` not `/unique-tournament/`** — The RapidAPI wrapper uses plural paths. Discovery took several debugging cycles (404 → 401 → correct path confirmed).

3. **BBRef skipped for national leagues** — Basketball-Reference only covers EuroLeague and EuroCup internationally. National leagues set `bbref_coverage=False` to avoid 404 storms.

4. **Active/off-season flag in LEAGUE_CONFIG** — Prevents wasting API quota on finished seasons. Flip `active=True` + re-run `--discover-season` each October.

5. **Stats endpoint blocked** — `GET /event/{id}/statistics` returns 401 on current plan. Engine runs entirely on quarter scores; 3PT multiplier requires manual input at prediction time.

6. **Residual bootstrap vs parametric** — Monte Carlo resamples actual historical residuals rather than assuming normality. Captures fat tails naturally.

---

## Git History (main branch)

| Commit | Description |
|---|---|
| b0345fa | Initial commit: engine + fetch pipeline |
| 714b084 | Switch to Sofascore API4 |
| ab4e3c6 | Graceful 404 handling + `--search-league` |
| 46dcb7b | Fix API paths + confirm all 10 league IDs |
| da0182e | Hardcode 2024-25 season IDs + year-format fix |
| c872d48 | Restructure LEAGUE_CONFIG (active/off-season) |
| 9d6ab22 | Hardcode 25/26 season IDs for 6 active leagues |
| 9d1a09b | Skip BBRef for leagues without coverage |
| 5662319 | Make per-game stats 404s non-fatal |

---

## Next Steps

### Immediate
- [ ] **Daily fetch workflow** — script or cron to re-run `fetch_games.py` before each game day and append new results to the dataset
- [ ] **Simple prediction CLI** — `python predict.py --home "Paris Basketball" --away "Le Mans" --ft-line 176.5` for quick market queries

### Near-term
- [ ] **CLV tracking** (`bball_totals/clv.py` is implemented) — log model probabilities before games, record closing lines after, measure edge
- [ ] **H1 bias fix** — investigate the −1.3 pt systematic under-projection in first-half totals; may need H1-specific intercept adjustment
- [ ] **Upgrade RapidAPI plan** — unlock `GET /event/{id}/statistics` to get FGA and 3PT rate, enabling the variance multiplier

### October 2026 (new season)
- [ ] Set `active=True` for euroleague, eurocup, vtb
- [ ] Run `--discover-season --season 2027` for all leagues
- [ ] Update `sofa_season_id` values in LEAGUE_CONFIG
- [ ] Consider adding FIBA Champions League (search for ID via `--search-league`)
