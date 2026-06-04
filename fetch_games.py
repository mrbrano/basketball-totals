"""
fetch_games.py
==============

Fetch European basketball game data into the bball_totals schema.

Supported leagues (all 40-minute FIBA-rules games unless noted)
---------------------------------------------------------------
  euroleague      Turkish Airlines EuroLeague
  eurocup         Basketball EuroCup
  acb             Liga ACB (Spain)
  lba             Lega Basket Serie A (Italy)
  bsl             Super League (Turkey)
  lnb             Pro A (France)
  greece          Basket League (Greece)
  israel          Premier League (Israel)
  aba             ABA League (Adriatic)
  vtb             VTB United League

Two sources, each doing what it is good at:

  Basketball-Reference  (no key needed)
    Schedule: dates, team names — used for team-name normalisation only.

  Sofascore API  (RapidAPI: sofascore-api4 by elis-lab)
    Everything else: quarter scores, full box stats, 3PT attempts.
    https://rapidapi.com/elis-lab-elis-lab-default/api/sofascore-api4

    What it provides per game:
      homeScore.period1/2/3/4     →  home_q1–q4        (required)
      awayScore.period1/2/3/4     →  away_q1–q4        (required)
      statistics: Field goals attempted   →  home/away_fga  (optional)
      statistics: Free throws attempted   →  home/away_fta  (optional)
      statistics: Turnovers               →  home/away_tov  (optional)
      statistics: Offensive rebounds      →  home/away_oreb (optional)
      statistics: 3-pointers attempted    →  home/away_3pr  (variance driver)

  API cost:
    Step 1 — discover season ID:   1 call per league
    Step 2 — fetch all events:     1 call per page (~20 games/page)
    Step 3 — fetch game stats:     1 call per game
    EuroLeague full season:  ~1 + 14 + 270  =  ~285 calls
    --no-stats skips step 3:       ~15 calls per league

Usage
-----
  # List supported leagues + their Sofascore IDs
  python fetch_games.py --list-leagues

  # Discover the correct season ID for a league before fetching
  export RAPIDAPI_KEY=your_key_here
  python fetch_games.py --league euroleague --discover-season

  # Full fetch (quarter scores + box stats + 3PT rate)
  python fetch_games.py --league acb --season 2025

  # Multiple leagues combined into one training file
  python fetch_games.py --league acb lba bsl lnb greece --season 2025

  # Skip per-game stats calls (saves quota; quarters only)
  python fetch_games.py --league acb --season 2025 --no-stats

  # Parquet output
  python fetch_games.py --league euroleague --season 2025 --out-format parquet

Season convention
-----------------
  Sofascore uses internal season IDs.  Run --discover-season once per league
  to find the correct ID for the 2024-25 season, then pass it via
  --sofa-season-id (or hardcode it in LEAGUE_CONFIG after discovery).

Output
------
  data/{league}_{season}.csv         individual league file
  data/combined_*_{season}.csv       multi-league combined file

Caching
-------
  Every HTTP response is cached in --cache-dir (default: ./cache).
  Re-runs hit the network only for pages not yet cached.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# League config
# ---------------------------------------------------------------------------

LEAGUE_CONFIG = {
    # active         : True = currently in season (playoffs/finals, June 2026).
    #                  False = off-season; flip to True + update sofa_season_id
    #                  when the new season starts (≈ October 2026).
    # sofa_id        : Sofascore unique-tournament ID (confirmed via --search-league)
    # sofa_season_id : Sofascore internal season ID — update each season via
    #                  --discover-season.  None = blocked (403) on current API plan.
    # season_note    : which season the current sofa_season_id belongs to.
    # bbref_coverage : True = BBRef publishes boxscores for this league.
    #                  False = Sofascore-only; BBRef fetch is skipped.
    #
    # ---- Currently ACTIVE (June 2026 playoffs) ----
    "lba": {
        "bbref_slug":      "italy-basket-serie-a",
        "bbref_coverage":  False,
        "sofa_id":         262,
        "sofa_season_id":  79529,   # 25/26 confirmed via --discover-season
        "season_note":     "25/26",
        "label":           "LBA (Italy)",
        "season_end_month": 6,
        "active":          True,
    },
    "bsl": {
        "bbref_slug":      "turkey-super-league",
        "bbref_coverage":  False,
        "sofa_id":         519,
        "sofa_season_id":  81036,   # 25/26 confirmed via --discover-season
        "season_note":     "25/26",
        "label":           "BSL (Turkey)",
        "season_end_month": 6,
        "active":          True,
    },
    "lnb": {
        "bbref_slug":      "france-lnb-pro-a",
        "bbref_coverage":  False,
        "sofa_id":         156,
        "sofa_season_id":  79100,   # 25/26 confirmed via --discover-season
        "season_note":     "25/26",
        "label":           "LNB Pro A (France)",
        "season_end_month": 6,
        "active":          True,
    },
    "greece": {
        "bbref_slug":      "greek-basket-league",
        "bbref_coverage":  False,
        "sofa_id":         304,
        "sofa_season_id":  83421,   # 25/26 confirmed via --discover-season
        "season_note":     "25/26",
        "label":           "GBL (Greece)",
        "season_end_month": 6,
        "active":          True,
    },
    "israel": {
        "bbref_slug":      "israel-super-league",
        "bbref_coverage":  False,
        "sofa_id":         1197,
        "sofa_season_id":  81980,   # 25/26 confirmed via --discover-season
        "season_note":     "25/26",
        "label":           "Premier League (Israel)",
        "season_end_month": 6,
        "active":          True,
    },
    "aba": {
        "bbref_slug":      "aba-adriatic",
        "bbref_coverage":  False,
        "sofa_id":         235,
        "sofa_season_id":  80150,   # 25/26 confirmed via --discover-season
        "season_note":     "25/26",
        "label":           "ABA League (Adriatic)",
        "season_end_month": 6,
        "active":          True,
    },
    # ---- OFF-SEASON (resume ≈ October 2026 — set active=True + re-discover) ----
    "euroleague": {
        "bbref_slug":      "euroleague",
        "bbref_coverage":  True,
        "sofa_id":         138,
        "sofa_season_id":  63971,   # 24/25 — update to 25/26 in Oct 2026
        "season_note":     "24/25",
        "label":           "EuroLeague",
        "season_end_month": 5,
        "active":          False,
    },
    "eurocup": {
        "bbref_slug":      "eurocup",
        "bbref_coverage":  True,
        "sofa_id":         141,
        "sofa_season_id":  63672,   # 24/25 — update to 25/26 in Oct 2026
        "season_note":     "24/25",
        "label":           "EuroCup",
        "season_end_month": 4,
        "active":          False,
    },
    "vtb": {
        "bbref_slug":      "vtb-united",
        "bbref_coverage":  False,
        "sofa_id":         1438,
        "sofa_season_id":  64482,   # 24/25 — update to 25/26 in Oct 2026
        "season_note":     "24/25",
        "label":           "VTB United League",
        "season_end_month": 5,
        "active":          False,
    },
    # ---- BLOCKED on current RapidAPI plan (403) ----
    "acb": {
        "bbref_slug":      "spain-liga-acb",
        "bbref_coverage":  False,
        "sofa_id":         264,
        "sofa_season_id":  None,    # 403 Forbidden — RapidAPI plan upgrade required
        "season_note":     None,
        "label":           "ACB (Spain)",
        "season_end_month": 6,
        "active":          False,
    },
}

BASE_BBR  = "https://www.basketball-reference.com"
BASE_SOFA = "https://sofascore-api4.p.rapidapi.com"

# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": (
        "bball_totals-fetcher/1.0 "
        "(educational/personal use; contact: see project README)"
    )
})


def _get(url: str, cache_dir: Path, params: dict | None = None,
         extra_headers: dict | None = None, delay: float = 3.0,
         max_retries: int = 4) -> dict | str:
    """Cached GET with exponential backoff on 429. Returns JSON dict or HTML str."""
    safe = re.sub(r"[^a-z0-9_.-]", "_", url.lower())[-180:]
    if params:
        safe += "_" + re.sub(r"[^a-z0-9]", "_", str(sorted(params.items())))
    cache_file = cache_dir / (safe + ".json")

    if cache_file.exists():
        raw = cache_file.read_text(encoding="utf-8")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw

    headers = dict(SESSION.headers)
    if extra_headers:
        headers.update(extra_headers)

    wait = delay
    for attempt in range(max_retries):
        time.sleep(wait)
        resp = SESSION.get(url, params=params, headers=headers, timeout=20)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", wait * 2))
            print(f"\n  Rate-limited (429). Waiting {retry_after}s before retry {attempt+1}/{max_retries}...")
            time.sleep(retry_after)
            wait = min(wait * 2, 60)
            continue
        resp.raise_for_status()
        break
    else:
        resp.raise_for_status()

    try:
        data = resp.json()
        cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data
    except Exception:
        text = resp.content.decode("utf-8", errors="replace")
        cache_file.write_text(text, encoding="utf-8")
        return text


# ---------------------------------------------------------------------------
# Basketball-Reference scraper
# ---------------------------------------------------------------------------

def _uncomment_html(html: str) -> str:
    """BBRef hides tables in HTML comments. Strip them before parsing."""
    return re.sub(r"<!--(.*?)-->", r"\1", html, flags=re.DOTALL)


def bbref_schedule(league_slug: str, season: int, cache_dir: Path) -> pd.DataFrame:
    """
    Fetch the season schedule page and return a DataFrame with columns:
        date, away_team, home_team, boxscore_url
    """
    url = f"{BASE_BBR}/international/{league_slug}/{season}-schedule.html"
    html = _get(url, cache_dir)
    assert isinstance(html, str), f"Expected HTML, got {type(html)}"

    soup = BeautifulSoup(_uncomment_html(html), "lxml")

    # Collect boxscore links — one per game (visitor link in schedule)
    link_tags = soup.find_all("a", href=re.compile(r"/international/boxscores/"))
    boxscore_urls = [t["href"] for t in link_tags
                     if t["href"] != "/boxscores/"]

    # Parse schedule table(s) — visitor listed first, home second
    tables = pd.read_html(StringIO(str(soup)))
    sched = pd.concat(tables, ignore_index=True)
    sched = sched.dropna(subset=["Date"]).copy()
    sched = sched[sched["Date"].astype(str).str.match(r"\w+, \w+ \d+, \d{4}")]

    sched["date"] = pd.to_datetime(sched["Date"])
    # "Team" = away (visitor), "Opp" = home
    sched = sched.rename(columns={"Team": "away_team", "Opp": "home_team"}).copy()

    # Align boxscore URLs with schedule rows (same order, 1:1)
    if len(boxscore_urls) == len(sched):
        sched["boxscore_url"] = boxscore_urls
    else:
        # Fallback: attach URLs until we run out
        sched["boxscore_url"] = pd.Series(
            boxscore_urls + [None] * len(sched))[:len(sched)].values

    return sched[["date", "away_team", "home_team", "boxscore_url"]].reset_index(drop=True)


def bbref_boxscore(url: str, cache_dir: Path, delay: float = 3.5) -> dict:
    """
    Scrape one boxscore page.

    Returns a dict with:
        away_team, home_team,
        away_pts, home_pts,
        away_fga, away_fta, away_tov, away_oreb,
        home_fga, home_fta, home_tov, home_oreb,
    """
    full_url = BASE_BBR + url if url.startswith("/") else url
    html = _get(full_url, cache_dir, delay=delay)
    assert isinstance(html, str)

    soup = BeautifulSoup(_uncomment_html(html), "lxml")

    # Team names from box score captions (visitor first, home second)
    tables = soup.find_all("table", id=re.compile(r"^box-score-(visitor|home)$"))
    if len(tables) < 2:
        return {}

    team_names = [t.find("caption").text.replace(" Table", "").strip()
                  for t in tables]
    away_name, home_name = team_names[0], team_names[1]

    def _totals(table) -> dict:
        from io import StringIO
        df = pd.read_html(StringIO(str(table)))[0]
        row = df[df.iloc[:, 0].astype(str).str.lower() == "team totals"]
        if row.empty:
            return {}
        r = row.iloc[0]
        return {
            "fga":  int(r.get("FGA", 0) or 0),
            "fta":  int(r.get("FTA", 0) or 0),
            "tov":  int(r.get("TOV", 0) or 0),
            "oreb": int(r.get("ORB", 0) or 0),
            "pts":  int(r.get("PTS", 0) or 0),
        }

    away_box = _totals(tables[0])
    home_box = _totals(tables[1])

    return {
        "away_team": away_name,
        "home_team": home_name,
        "away_pts":  away_box.get("pts"),
        "home_pts":  home_box.get("pts"),
        "away_fga":  away_box.get("fga"),
        "away_fta":  away_box.get("fta"),
        "away_tov":  away_box.get("tov"),
        "away_oreb": away_box.get("oreb"),
        "home_fga":  home_box.get("fga"),
        "home_fta":  home_box.get("fta"),
        "home_tov":  home_box.get("tov"),
        "home_oreb": home_box.get("oreb"),
    }


def fetch_bbref_season(league_slug: str, season: int,
                       cache_dir: Path) -> pd.DataFrame:
    """
    Pull a full season from Basketball-Reference.

    Returns a DataFrame with: date, away_team, home_team, box stats.
    Quarter-score columns are NOT included — BBRef doesn't publish them
    for international games.
    """
    print(f"[BBRef] Fetching {league_slug} {season} schedule...")
    sched = bbref_schedule(league_slug, season, cache_dir)
    print(f"  {len(sched)} games found.")

    rows = []
    consecutive_404s = 0
    for i, row in sched.iterrows():
        if not row.get("boxscore_url"):
            continue
        print(f"  [{i+1}/{len(sched)}] {row.boxscore_url}", end="\r", flush=True)
        try:
            box = bbref_boxscore(row.boxscore_url, cache_dir, delay=3.5)
        except Exception as exc:
            if "404" in str(exc):
                consecutive_404s += 1
                if consecutive_404s >= 3:
                    print(f"\n  BBRef has no boxscores for this league — skipping BBRef.")
                    return pd.DataFrame()
                continue
            raise
        consecutive_404s = 0
        if not box:
            continue
        rows.append({
            "date":       row.date,
            "away_team":  box.get("away_team", row.away_team),
            "home_team":  box.get("home_team", row.home_team),
            "away_fga":   box.get("away_fga"),
            "away_fta":   box.get("away_fta"),
            "away_tov":   box.get("away_tov"),
            "away_oreb":  box.get("away_oreb"),
            "home_fga":   box.get("home_fga"),
            "home_fta":   box.get("home_fta"),
            "home_tov":   box.get("home_tov"),
            "home_oreb":  box.get("home_oreb"),
        })

    print()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# api-basketball.com quarter-score fetcher
# ---------------------------------------------------------------------------

def _sofa_headers(api_key: str) -> dict:
    return {
        "X-RapidAPI-Key":  api_key,
        "X-RapidAPI-Host": "sofascore-api4.p.rapidapi.com",
    }


def _require_key(api_key: str) -> None:
    if not api_key:
        raise ValueError(
            "Sofascore API key required.\n"
            "  Subscribe at: https://rapidapi.com/elis-lab-elis-lab-default/api/sofascore-api4\n"
            "  Then: export RAPIDAPI_KEY=<your_key>"
        )


# ---------------------------------------------------------------------------
# Sofascore — season discovery
# ---------------------------------------------------------------------------

def sofa_discover_season(sofa_id: int, target_year: int,
                          api_key: str, cache_dir: Path) -> int | None:
    """
    Find the Sofascore internal season_id for a given end-year.

    Endpoint: GET /unique-tournament/{id}/seasons
    Returns the season_id whose year label contains target_year, or None.
    Returns None (not raises) on 404 so the caller can report cleanly.
    """
    # Try several path variants — RapidAPI wrappers sometimes differ from the
    # canonical Sofascore path.
    candidate_urls = [
        f"{BASE_SOFA}/tournaments/{sofa_id}/seasons",
        f"{BASE_SOFA}/unique-tournament/{sofa_id}/seasons",
    ]

    data = None
    for url in candidate_urls:
        try:
            result = _get(url, cache_dir, extra_headers=_sofa_headers(api_key), delay=1.0)
            if not isinstance(result, str):
                data = result
                print(f"    [debug] working path: {url}")
                break
            print(f"    [debug] {url} → HTML/text (skip)")
        except Exception as exc:
            print(f"    [debug] {url} → {exc}")

    if data is None:
        return None

    seasons = data.get("seasons", [])
    if not seasons:
        print(f"    [debug] response keys: {list(data.keys())} | sample: {str(data)[:300]}")
        return None

    short_yy   = f"{str(target_year-1)[-2:]}/{str(target_year)[-2:]}"   # "24/25"
    long_yyyy  = f"{target_year-1}/{target_year}"                        # "2024/2025"
    for s in seasons:
        year_str = str(s.get("year", ""))
        if (year_str == short_yy or year_str == long_yyyy
                or str(target_year) == year_str):
            return int(s["id"])

    available = [(s.get("id"), s.get("year")) for s in seasons[:8]]
    print(f"    [debug] no match for year={target_year}. Available: {available}")
    return None


def sofa_search_tournament(query: str, api_key: str, cache_dir: Path) -> list[dict]:
    """
    Search Sofascore for a tournament by name.

    Tries both /search and /unique-tournament/search endpoints.
    Prints the raw top-level keys on failure to help diagnose structure.
    """
    # Delete any cached result for this query so we always get a fresh response
    safe = re.sub(r"[^a-z0-9_.-]", "_", f"{BASE_SOFA}/search".lower())[-180:]
    safe += "_" + re.sub(r"[^a-z0-9]", "_", str(sorted({"q": query}.items())))
    cached = cache_dir / (safe + ".json")
    if cached.exists():
        cached.unlink()

    data = None
    for endpoint in [f"{BASE_SOFA}/search", f"{BASE_SOFA}/tournaments/search"]:
        try:
            data = _get(endpoint, cache_dir,
                        params={"q": query},
                        extra_headers=_sofa_headers(api_key),
                        delay=1.5)
            if not isinstance(data, str) and data:
                break
        except Exception as e:
            print(f"  {endpoint}: {e}")
            continue

    if not data or isinstance(data, str):
        print(f"  Raw response: {str(data)[:300]}")
        return []

    # Sofascore search returns: {"results": [{"type": "uniqueTournament", "entity": {...}}, ...]}
    # Extract entity from each result; filter to basketball tournaments only.
    raw_results = data.get("results", [])
    entities: list[dict] = []
    for r in raw_results:
        if isinstance(r, dict):
            entity = r.get("entity") or r   # fallback: item IS the entity
            if entity.get("id") is not None:
                entities.append((r.get("type", ""), entity))

    results = []
    for rtype, entity in entities:
        cat = entity.get("category") or {}
        sport = (cat.get("sport") or {}).get("name", "")
        # Keep uniqueTournament entries; skip teams/players
        if rtype and rtype not in ("uniqueTournament", "tournament"):
            continue
        results.append({
            "id":       entity.get("id"),
            "name":     entity.get("name", ""),
            "category": cat.get("name", ""),
            "sport":    sport,
        })
    return results


# ---------------------------------------------------------------------------
# Sofascore — per-game statistics parsing
# ---------------------------------------------------------------------------

def _parse_sofa_stat(items: list[dict], name: str) -> int | None:
    """
    Find a stat by display name in a Sofascore statisticsItems list.
    Values come as "30/66" (made/attempted), plain "10", or None.
    Returns the attempted figure for shooting stats, raw int for counting stats.
    """
    for item in items:
        if name.lower() in item.get("name", "").lower():
            for side in ("home", "away"):
                pass   # handled by caller per side
            return item   # return full item; caller extracts home/away
    return None


def _sofa_stat_value(items: list[dict], name: str, side: str) -> int:
    """Extract home or away value for a named stat. Handles 'made/attempted' format."""
    for item in items:
        if name.lower() in item.get("name", "").lower():
            raw = str(item.get(side, "0") or "0")
            # "30/66" → take attempted (second number); plain "10" → 10
            parts = raw.split("/")
            try:
                return int(parts[-1])   # last part = attempted for shooting stats
            except ValueError:
                return 0
    return 0


def _sofa_stat_made(items: list[dict], name: str, side: str) -> int:
    """Extract the made figure from a 'made/attempted' stat."""
    for item in items:
        if name.lower() in item.get("name", "").lower():
            raw = str(item.get(side, "0") or "0")
            parts = raw.split("/")
            try:
                return int(parts[0])
            except ValueError:
                return 0
    return 0


def sofa_fetch_game_stats(event_id: int, api_key: str, cache_dir: Path) -> dict:
    """
    Fetch per-game team statistics from Sofascore.

    Endpoint: GET /api/v1/event/{id}/statistics

    Maps to bball_totals schema:
        FGA   ← "Field goals"         attempted figure (e.g. "30/66" → 66)
        FTA   ← "Free throws"         attempted figure
        TOV   ← "Turnovers"           raw count
        OREB  ← "Offensive rebounds"  raw count
        3PA   ← "3-pointers"          attempted figure → used for 3PT rate

    Returns dict with home_fga, home_fta, home_tov, home_oreb, home_3pr,
                         away_fga, away_fta, away_tov, away_oreb, away_3pr
    """
    try:
        data = _get(
            f"{BASE_SOFA}/event/{event_id}/statistics",
            cache_dir,
            extra_headers=_sofa_headers(api_key),
            delay=0.8,
        )
    except Exception:
        return {}
    if isinstance(data, str):
        return {}

    # Sofascore nests stats as: statistics[period].groups[].statisticsItems[]
    # We want period "ALL" (full game totals)
    all_items: list[dict] = []
    for period_block in data.get("statistics", []):
        if str(period_block.get("period", "")).upper() == "ALL":
            for group in period_block.get("groups", []):
                all_items.extend(group.get("statisticsItems", []))
            break

    if not all_items:
        return {}

    result = {}
    for side in ("home", "away"):
        fga = _sofa_stat_value(all_items, "Field goals",        side)
        fta = _sofa_stat_value(all_items, "Free throws",        side)
        tpa = _sofa_stat_value(all_items, "3-pointers",         side)
        tov = _sofa_stat_value(all_items, "Turnovers",          side)
        orb = _sofa_stat_value(all_items, "Offensive rebounds", side)

        result[f"{side}_fga"]  = fga
        result[f"{side}_fta"]  = fta
        result[f"{side}_tov"]  = tov
        result[f"{side}_oreb"] = orb
        # 3PT attempt rate → engine.project(home_3pr=..., away_3pr=...)
        result[f"{side}_3pr"]  = round(tpa / fga, 4) if fga > 0 else 0.35

    return result


# ---------------------------------------------------------------------------
# Sofascore — season event fetch
# ---------------------------------------------------------------------------

def sofa_fetch_season(sofa_id: int, season_id: int,
                       api_key: str, cache_dir: Path,
                       fetch_stats: bool = True) -> pd.DataFrame:
    """
    Fetch all finished games for one season from Sofascore.

    Endpoint 1: GET /api/v1/unique-tournament/{id}/season/{sid}/events/last/{page}
      Paginated — Sofascore returns ~20 events per page.
      Returns: quarter scores, team names, timestamps.

    Endpoint 2: GET /api/v1/event/{event_id}/statistics
      One call per game — returns FGA, FTA, TOV, OREB, 3PA per team.
      Skip with fetch_stats=False to conserve quota.

    Columns returned:
        sofa_event_id                        internal ID (dropped before saving)
        date, home_team, away_team, neutral
        home_q1..q4, away_q1..q4            required schema cols
        home/away_fga/fta/tov/oreb          optional schema cols
        home_3pr, away_3pr                  3PT rate for variance driver
    """
    _require_key(api_key)

    all_events: list[dict] = []
    page = 0
    while True:
        url = (f"{BASE_SOFA}/tournaments/{sofa_id}"
               f"/seasons/{season_id}/events/last/{page}")
        data = _get(url, cache_dir, extra_headers=_sofa_headers(api_key), delay=1.0)
        if isinstance(data, str):
            break
        events = data.get("events", [])
        all_events.extend(events)
        print(f"  Page {page}: {len(events)} events (total so far: {len(all_events)})")
        if not data.get("hasNextPage", False):
            break
        page += 1

    # Filter to finished games with all four quarter scores
    finished = [
        e for e in all_events
        if e.get("status", {}).get("type") == "finished"
        and e.get("homeScore", {}).get("period1") is not None
        and e.get("homeScore", {}).get("period4") is not None
    ]
    print(f"  {len(finished)} finished games with quarter data (of {len(all_events)} total).")

    rows = []
    for i, e in enumerate(finished):
        hs = e.get("homeScore", {})
        as_ = e.get("awayScore", {})
        event_id  = e.get("id")
        timestamp = e.get("startTimestamp", 0)

        row = {
            "sofa_event_id": event_id,
            "date":          pd.Timestamp(timestamp, unit="s"),
            "home_team":     e.get("homeTeam", {}).get("name", ""),
            "away_team":     e.get("awayTeam", {}).get("name", ""),
            "neutral":       0,
            "home_q1":       int(hs.get("period1") or 0),
            "home_q2":       int(hs.get("period2") or 0),
            "home_q3":       int(hs.get("period3") or 0),
            "home_q4":       int(hs.get("period4") or 0),
            "away_q1":       int(as_.get("period1") or 0),
            "away_q2":       int(as_.get("period2") or 0),
            "away_q3":       int(as_.get("period3") or 0),
            "away_q4":       int(as_.get("period4") or 0),
        }

        if fetch_stats and event_id:
            print(f"  [{i+1}/{len(finished)}] stats for event {event_id}",
                  end="\r", flush=True)
            stats = sofa_fetch_game_stats(event_id, api_key, cache_dir)
            row.update(stats)

        rows.append(row)

    if fetch_stats:
        print()  # newline after \r progress

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Name normalisation
# ---------------------------------------------------------------------------

# Partial name matches that map api-basketball.com names → BBRef names.
# Extend this dict as you encounter mismatches.
NAME_MAP: dict[str, str] = {
    # EuroLeague / EuroCup
    "Fenerbahce":               "Fenerbahçe Beko",
    "Zalgiris":                 "Žalgiris",
    "Maccabi Tel Aviv":         "Maccabi Playtika Tel Aviv",
    "Asvel":                    "LDLC ASVEL",
    "Bayern Munich":            "Bayern München",
    "Crvena Zvezda":            "Crvena zvezda Meridianbet",
    "Partizan":                 "Partizan Mozzart Bet",
    "Panathinaikos":            "Panathinaikos AKTOR",
    "Milano":                   "EA7 Emporio Armani Milano",
    "Armani Milano":            "EA7 Emporio Armani Milano",
    "Virtus Bologna":           "Virtus Segafredo Bologna",
    "Efes":                     "Anadolu Efes",
    "Monaco":                   "AS Monaco",
    "Baskonia":                 "Saski Baskonia",
    "Paris":                    "Paris Basketball",
    # ACB (Spain)
    "Real Madrid":              "Real Madrid",
    "FC Barcelona":             "Barcelona",
    "Barça":                    "Barcelona",
    "Valencia Basket":          "Valencia Basket",
    "Joventut":                 "Joventut Badalona",
    "Gran Canaria":             "Gran Canaria",
    "Unicaja":                  "Unicaja Málaga",
    "Tenerife":                 "Lenovo Tenerife",
    "UCAM Murcia":              "UCAM Murcia",
    "Obradoiro":                "Obradoiro CAB",
    "Bilbao":                   "Bilbao Basket",
    # LBA (Italy)
    "Olimpia Milano":           "EA7 Emporio Armani Milano",
    "Virtus":                   "Virtus Segafredo Bologna",
    "Brescia":                  "Pallacanestro Brescia",
    "Venezia":                  "Umana Reyer Venezia",
    "Trento":                   "Dolomiti Energia Trentino",
    "Tortona":                  "Bertram Derthona Tortona",
    "Sassari":                  "Banco di Sardegna Sassari",
    "Trieste":                  "Pallacanestro Trieste",
    # BSL (Turkey)
    "Galatasaray":              "Galatasaray",
    "Besiktas":                 "Beşiktaş",
    "Pinar Karsiyaka":          "Pınar Karşıyaka",
    "Turk Telekom":             "Türk Telekom",
    "Bahcesehir":               "Bahçeşehir Koleji",
    # LNB (France)
    "Le Mans":                  "Mans Sarthe Basket",
    "Boulogne-Levallois":       "Paris Basketball",
    "Nanterre":                 "Nanterre 92",
    "Limoges":                  "Limoges CSP",
    "Strasbourg":               "SIG Strasbourg",
    "Metropolitans":            "Metropolitans 92",
    # Greek Basket League
    "Olympiacos":               "Olympiacos",
    "Panathinaikos BC":         "Panathinaikos",
    "AEK":                      "AEK Athens",
    "Aris":                     "Aris Thessaloniki",
    "PAOK":                     "PAOK",
    # ABA League
    "Buducnost":                "Budućnost VOLI",
    "Cedevita Olimpija":        "Cedevita Olimpija",
    "Cibona":                   "KK Cibona",
    "Mega":                     "Mega Basket",
}


def _normalise(name: str) -> str:
    """Lower-case, strip accents loosely, remove punctuation for matching."""
    import unicodedata
    n = unicodedata.normalize("NFKD", name)
    n = "".join(c for c in n if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", n.lower())


def _build_name_index(names: list[str]) -> dict[str, str]:
    return {_normalise(n): n for n in names}


def _match_name(query: str, index: dict[str, str]) -> str | None:
    """Fuzzy name match: exact normalised → prefix → substring."""
    q = _normalise(query)
    # Check explicit map first
    for partial, canonical in NAME_MAP.items():
        if _normalise(partial) in q or q in _normalise(partial):
            return canonical
    if q in index:
        return index[q]
    for key, val in index.items():
        if key.startswith(q) or q.startswith(key):
            return val
    for key, val in index.items():
        if q in key or key in q:
            return val
    return None


# ---------------------------------------------------------------------------
# Finalise API DataFrame → schema-ready
# ---------------------------------------------------------------------------

def finalise_api_df(api: pd.DataFrame) -> pd.DataFrame:
    """
    The API now supplies everything: quarter scores, box stats, and 3PT rate.
    BBRef is still fetched for team-name cross-validation and as a fallback
    for box stats when the stats endpoint returns nothing, but this function
    assembles the schema-ready frame directly from the API data.

    Columns in → columns out
    -------------------------
    api_game_id                         dropped (internal join key)
    date, home_team, away_team          kept as-is
    neutral                             kept
    home_q1..q4, away_q1..q4           required schema cols
    home/away_fga/fta/tov/oreb         optional schema cols
    home_3pr, away_3pr                  stored in extra cols for engine.project()
                                        (NOT in schema but saved alongside)
    """
    df = api.copy()
    df = df.sort_values("date").reset_index(drop=True)
    df.insert(0, "game_id", [f"G{i:04d}" for i in range(len(df))])
    df.insert(2, "league", "")   # filled by caller
    # Drop internal API id — not part of bball_totals schema
    df = df.drop(columns=["api_game_id"], errors="ignore")
    return df


def merge_sources(bbref: pd.DataFrame, api: pd.DataFrame) -> pd.DataFrame:
    """
    Merge BBRef and API data.

    The API is now the primary source for everything (quarters, box stats,
    3PT rate).  BBRef is used only to:
      1. Fill box stats when the API statistics endpoint returned nothing.
      2. Cross-validate team names (BBRef has cleaner unicode for European names).

    If fetch_stats=True was used in fetch_api_basketball_season, most rows will
    already have box stats from the API and BBRef filling is skipped.
    """
    if bbref.empty:
        return finalise_api_df(api)

    all_names = list(set(bbref.home_team.tolist() + bbref.away_team.tolist()))
    name_idx = _build_name_index(all_names)

    rows = []
    unmatched = 0

    for _, ag in api.iterrows():
        # Canonical team names: prefer BBRef spelling for unicode correctness
        api_home = _match_name(ag.home_team, name_idx) or ag.home_team
        api_away = _match_name(ag.away_team, name_idx) or ag.away_team

        # BBRef fallback for box stats (only needed if API stats call failed)
        box = pd.Series(dtype=object)
        if bbref is not None and not bbref.empty:
            date_mask = bbref["date"].dt.date == ag["date"].date()
            candidates = bbref[date_mask]
            bbr_match = candidates[
                candidates.home_team.apply(_normalise) == _normalise(api_home)
            ]
            if not bbr_match.empty:
                box = bbr_match.iloc[0]

        def _api_or_bbref(api_col, bbr_col):
            v = ag.get(api_col)
            if v is not None and v != 0:
                return v
            return box.get(bbr_col) if not box.empty else None

        rows.append({
            "date":       ag.date,
            "home_team":  api_home,
            "away_team":  api_away,
            "neutral":    int(ag.get("neutral", 0)),
            "home_q1":    ag.home_q1,
            "home_q2":    ag.home_q2,
            "home_q3":    ag.home_q3,
            "home_q4":    ag.home_q4,
            "away_q1":    ag.away_q1,
            "away_q2":    ag.away_q2,
            "away_q3":    ag.away_q3,
            "away_q4":    ag.away_q4,
            # Box stats: API first, BBRef as fallback
            "home_fga":   _api_or_bbref("home_fga",  "home_fga"),
            "home_fta":   _api_or_bbref("home_fta",  "home_fta"),
            "home_tov":   _api_or_bbref("home_tov",  "home_tov"),
            "home_oreb":  _api_or_bbref("home_oreb", "home_oreb"),
            "away_fga":   _api_or_bbref("away_fga",  "away_fga"),
            "away_fta":   _api_or_bbref("away_fta",  "away_fta"),
            "away_tov":   _api_or_bbref("away_tov",  "away_tov"),
            "away_oreb":  _api_or_bbref("away_oreb", "away_oreb"),
            # 3PT rate — extra col, not in schema but used by engine.project()
            "home_3pr":   ag.get("home_3pr", 0.35),
            "away_3pr":   ag.get("away_3pr", 0.35),
        })

    if unmatched:
        print(f"  Warning: {unmatched} API games had no BBRef match for name correction.")

    df = pd.DataFrame(rows)
    df = df.sort_values("date").reset_index(drop=True)
    df.insert(0, "game_id", [f"G{i:04d}" for i in range(len(df))])
    df.insert(2, "league", "")
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Fetch European basketball game data into bball_totals schema.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--league", nargs="+", default=None,
                   metavar="LEAGUE",
                   help="League key(s) to fetch. Defaults to all active leagues. "
                        "Use --list-leagues to see options.")
    p.add_argument("--season", type=int, default=2026,
                   help="Season end-year (2025-26 → 2026). Default: 2026")
    p.add_argument("--active-only", action="store_true", default=True,
                   help="Only fetch leagues marked active=True in LEAGUE_CONFIG "
                        "(default: True). Pass --no-active-only to include all.")
    p.add_argument("--no-active-only", dest="active_only", action="store_false")
    p.add_argument("--list-leagues", action="store_true",
                   help="Print all supported leagues and exit.")
    p.add_argument("--bbref-only", action="store_true",
                   help="Fetch BBRef box stats only (no quarter scores).")
    p.add_argument("--out-format", default="csv", choices=["csv", "parquet"])
    p.add_argument("--no-stats", action="store_true",
                   help="Skip per-game statistics (saves ~N API calls). "
                        "Disables box stats and 3PT variance driver.")
    p.add_argument("--discover-season", action="store_true",
                   help="Print the Sofascore season ID for --league/--season and exit.")
    p.add_argument("--sofa-season-id", type=int, default=None,
                   help="Override the Sofascore season ID (use after --discover-season).")
    p.add_argument("--search-league", metavar="NAME",
                   help="Search Sofascore for a league by name and print matching IDs.")
    p.add_argument("--out-dir",    default="data")
    p.add_argument("--cache-dir",  default="cache")
    return p.parse_args()


def _fetch_one_league(league_key: str, season: int, api_key: str,
                      bbref_only: bool, fetch_stats: bool,
                      cache_dir: Path,
                      sofa_season_id_override: int | None = None) -> pd.DataFrame | None:
    """Fetch a single league and return a merged DataFrame (or None on error)."""
    cfg = LEAGUE_CONFIG[league_key]
    print(f"\n{'='*60}")
    print(f"League: {cfg['label']}  |  Season: {season}")
    print(f"{'='*60}")

    if cfg.get("bbref_coverage", False):
        bbref_df = fetch_bbref_season(cfg["bbref_slug"], season, cache_dir)
        print(f"BBRef: {len(bbref_df)} games (used for team-name normalisation).")
    else:
        bbref_df = pd.DataFrame()
        print(f"BBRef: skipped (no coverage for {cfg['label']}) — using Sofascore names.")

    if bbref_only:
        if bbref_df.empty:
            print(f"  --bbref-only requested but BBRef has no coverage for {cfg['label']}.")
            return None
        bbref_df["league"] = cfg["label"]
        return bbref_df

    # Resolve Sofascore season ID
    season_id = cfg.get("sofa_season_id") or sofa_season_id_override
    if not season_id:
        print(f"  Discovering Sofascore season ID for {cfg['label']} {season}...")
        season_id = sofa_discover_season(cfg["sofa_id"], season, api_key, cache_dir)
        if not season_id:
            raise ValueError(
                f"Could not find Sofascore season ID for {cfg['label']} {season}.\n"
                f"Run: python fetch_games.py --league {league_key} --discover-season"
            )
        print(f"  Found season_id={season_id}. Add to LEAGUE_CONFIG to skip this step.")

    print(f"[Sofascore] Fetching {cfg['label']} season_id={season_id}...")
    sofa_df = sofa_fetch_season(cfg["sofa_id"], season_id, api_key, cache_dir,
                                fetch_stats=fetch_stats)
    stats_note = "quarters + box stats + 3PT rate" if fetch_stats else "quarters only"
    print(f"Sofascore: {len(sofa_df)} games ({stats_note}).")

    print("Merging sources...")
    merged = merge_sources(bbref_df, sofa_df)
    merged["league"] = cfg["label"]
    print(f"Merged: {len(merged)} games.")
    return merged


def main():
    args = parse_args()

    if args.list_leagues:
        print(f"\n{'Key':<12} {'Label':<28} {'Status':<10} {'Sofa ID':<10} {'Season ID':<12} {'Season'}")
        print("-" * 88)
        for key, cfg in LEAGUE_CONFIG.items():
            sid  = cfg.get("sofa_season_id") or "—"
            note = cfg.get("season_note") or "—"
            if not cfg.get("active"):
                status = "403-blocked" if cfg.get("sofa_season_id") is None and not cfg.get("season_note") else "off-season"
            else:
                status = "ACTIVE"
            print(f"{key:<12} {cfg['label']:<28} {status:<10} {cfg['sofa_id']:<10} {str(sid):<12} {note}")
        print()
        active_keys = [k for k, c in LEAGUE_CONFIG.items() if c.get("active")]
        print(f"Active leagues: {active_keys}")
        print()
        return

    if args.search_league:
        api_key = os.environ.get("RAPIDAPI_KEY", "")
        _require_key(api_key)
        cache_dir = Path(args.cache_dir)
        cache_dir.mkdir(exist_ok=True)
        print(f"Searching Sofascore for: '{args.search_league}'...")
        matches = sofa_search_tournament(args.search_league, api_key, cache_dir)
        if matches:
            print(f"\n{'ID':<8} {'Name':<35} {'Category'}")
            print("-" * 65)
            for m in matches:
                print(f"{m['id']:<8} {m['name']:<35} {m['category']}")
            print(f"\nUse the ID in LEAGUE_CONFIG[...]['sofa_id'] then re-run --discover-season.")
        else:
            print("No basketball results found. Try a shorter search term.")
        return

    if args.discover_season:
        api_key = os.environ.get("RAPIDAPI_KEY", "")
        _require_key(api_key)
        cache_dir = Path(args.cache_dir)
        cache_dir.mkdir(exist_ok=True)
        discover_keys = args.league if args.league else [
            k for k, c in LEAGUE_CONFIG.items() if c.get("active")
        ]
        for league_key in discover_keys:
            cfg = LEAGUE_CONFIG[league_key]
            print(f"Discovering season ID for {cfg['label']} (sofa_id={cfg['sofa_id']})...")
            sid = sofa_discover_season(cfg["sofa_id"], args.season, api_key, cache_dir)
            if sid:
                print(f"  ✓ sofa_season_id = {sid}")
                print(f"    Add to LEAGUE_CONFIG[\"{league_key}\"][\"sofa_season_id\"] = {sid}")
            else:
                print(f"  ✗ Not found — sofa_id={cfg['sofa_id']} may be wrong for {cfg['label']}.")
                print(f"    Run: python fetch_games.py --search-league \"{cfg['label']}\"")
        return

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    # Resolve league list
    if args.league is None:
        # Default: all active leagues
        league_keys = [k for k, c in LEAGUE_CONFIG.items() if c.get("active")]
        print(f"No --league specified. Using active leagues: {league_keys}")
    else:
        league_keys = args.league

    if args.active_only and args.league is not None:
        skipped = [k for k in league_keys if not LEAGUE_CONFIG.get(k, {}).get("active")]
        if skipped:
            print(f"Skipping off-season/blocked leagues (--active-only): {skipped}")
            league_keys = [k for k in league_keys if LEAGUE_CONFIG.get(k, {}).get("active")]

    # Validate league keys
    unknown = [l for l in league_keys if l not in LEAGUE_CONFIG]
    if unknown:
        print(f"Unknown league(s): {unknown}")
        print(f"Valid options: {list(LEAGUE_CONFIG.keys())}")
        return

    # API key check
    api_key = os.environ.get("RAPIDAPI_KEY", "")
    if not args.bbref_only and not api_key:
        print("\nERROR: RAPIDAPI_KEY env var not set.")
        print("  1. Sign up free at https://rapidapi.com/api-basketball/api/api-basketball")
        print("  2. export RAPIDAPI_KEY=<your_key>")
        print("  3. Re-run this script.")
        print("\n(Run with --bbref-only to get box stats without a key.)")
        return

    fetch_stats = not args.no_stats

    all_frames = []
    for league_key in league_keys:
        try:
            df = _fetch_one_league(league_key, args.season, api_key,
                                   args.bbref_only, fetch_stats, cache_dir,
                                   sofa_season_id_override=args.sofa_season_id)
            if df is not None and not df.empty:
                all_frames.append(df)
                # Save individual league file
                stem = f"{league_key}_{args.season}"
                if args.bbref_only:
                    stem += "_bbref_only"
                _save(df, out_dir, stem, args.out_format)
                print(f"Saved: {out_dir}/{stem}.{args.out_format}")
        except Exception as exc:
            print(f"  ERROR fetching {league_key}: {exc}")

    # If multiple leagues, also save a combined file
    if len(all_frames) > 1:
        combined = pd.concat(all_frames, ignore_index=True)
        combined = combined.sort_values("date").reset_index(drop=True)
        combined["game_id"] = [f"G{i:05d}" for i in range(len(combined))]

        stem = "combined_" + "_".join(league_keys) + f"_{args.season}"
        if args.bbref_only:
            stem += "_bbref_only"
        _save(combined, out_dir, stem, args.out_format)
        print(f"\nCombined ({len(combined)} games): {out_dir}/{stem}.{args.out_format}")

        if not args.bbref_only:
            try:
                from bball_totals import schema
                schema.validate(combined)
                print("Schema validation: PASS — ready for TotalsEngine.fit()")
            except Exception as e:
                print(f"Schema validation warning: {e}")
    elif all_frames and not args.bbref_only:
        try:
            from bball_totals import schema
            schema.validate(all_frames[0])
            print("Schema validation: PASS — ready for TotalsEngine.fit()")
        except Exception as e:
            print(f"Schema validation warning: {e}")

    if args.bbref_only:
        print("\nNOTE: BBRef-only output has no quarter scores.")
        print("Re-run without --bbref-only once you have an api-basketball.com key.")


def _save(df: pd.DataFrame, out_dir: Path, stem: str, fmt: str):
    if fmt == "parquet":
        df.to_parquet(out_dir / f"{stem}.parquet", index=False)
    else:
        df.to_csv(out_dir / f"{stem}.csv", index=False)


if __name__ == "__main__":
    main()
