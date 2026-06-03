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
    Schedule: dates, team names, final scores, boxscore URLs
    Box stats per game: FGA, FTA, TOV, OREB  (optional schema cols)
    NOT available: per-quarter scores

  api-basketball.com  (free API key via rapidapi.com; ~100 req / day free)
    Quarter scores: Q1 / Q2 / Q3 / Q4 per team  (required schema cols)
    Sign up at https://rapidapi.com/api-basketball/api/api-basketball

This script fetches both, merges on date + team names, and writes a CSV /
parquet matching schema.ALL_COLS, ready to pass directly to TotalsEngine.

Usage
-----
  # List available leagues
  python fetch_games.py --list-leagues

  # BBRef only (box stats, no quarter scores — engine can't train on this)
  python fetch_games.py --league acb --season 2025 --bbref-only

  # Full fetch with quarter scores (needs API key)
  export RAPIDAPI_KEY=your_key_here
  python fetch_games.py --league acb --season 2025

  # Fetch multiple leagues and combine into one training file
  python fetch_games.py --league acb lba bsl --season 2025

  # Parquet output, custom cache dir
  python fetch_games.py --league euroleague --season 2025 --out-format parquet

Season convention
-----------------
  Use the *ending* year of the season: 2024-25 → --season 2025.
  This matches Basketball-Reference's convention for all international leagues.

Output
------
  data/{league}_{season}.csv   (or .parquet with --out-format parquet)
  data/combined_{season}.csv   (when fetching multiple leagues)

Caching
-------
  Every HTTP response is cached in --cache-dir (default: ./cache).
  Re-runs hit the network only for pages not yet cached.
  Delete the cache dir to force a full re-fetch.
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
    # ---- Pan-European club competitions ----
    "euroleague": {
        "bbref_slug":        "euroleague",
        "api_basketball_id": 120,
        "label":             "EuroLeague",
        "season_end_month":  5,   # finals in May
    },
    "eurocup": {
        "bbref_slug":        "eurocup",
        "api_basketball_id": 177,
        "label":             "EuroCup",
        "season_end_month":  4,
    },
    # ---- National leagues (all active in May-June playoffs) ----
    "acb": {
        "bbref_slug":        "spain-liga-acb",
        "api_basketball_id": 116,
        "label":             "ACB",
        "season_end_month":  6,   # Spanish finals in June
    },
    "lba": {
        "bbref_slug":        "italy-basket-serie-a",
        "api_basketball_id": 135,
        "label":             "LBA",
        "season_end_month":  6,   # Italian finals in June
    },
    "bsl": {
        "bbref_slug":        "turkey-super-league",
        "api_basketball_id": 123,
        "label":             "BSL",
        "season_end_month":  6,
    },
    "lnb": {
        "bbref_slug":        "france-lnb-pro-a",
        "api_basketball_id": 160,
        "label":             "LNB Pro A",
        "season_end_month":  6,
    },
    "greece": {
        "bbref_slug":        "greek-basket-league",
        "api_basketball_id": 117,
        "label":             "Greek Basket League",
        "season_end_month":  6,
    },
    "israel": {
        "bbref_slug":        "israel-super-league",
        "api_basketball_id": 157,
        "label":             "Israeli Premier League",
        "season_end_month":  5,
    },
    "aba": {
        "bbref_slug":        "aba-adriatic",
        "api_basketball_id": 161,
        "label":             "ABA League",
        "season_end_month":  5,
    },
    "vtb": {
        "bbref_slug":        "vtb-united",
        "api_basketball_id": 169,
        "label":             "VTB United League",
        "season_end_month":  5,
    },
}

BASE_BBR = "https://www.basketball-reference.com"
BASE_API = "https://api-basketball.p.rapidapi.com"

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
    for i, row in sched.iterrows():
        if not row.get("boxscore_url"):
            continue
        print(f"  [{i+1}/{len(sched)}] {row.boxscore_url}", end="\r", flush=True)
        box = bbref_boxscore(row.boxscore_url, cache_dir, delay=3.5)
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

def fetch_api_basketball_season(league_id: int, season: int,
                                 api_key: str, cache_dir: Path) -> pd.DataFrame:
    """
    Fetch all games for a season from api-basketball.com and return a
    DataFrame with per-quarter scores.

    Free tier: ~100 requests / day.  A full EuroLeague season (~270 games)
    fits in 3 days of free quota, or buy 1 month of the cheapest paid tier.

    Required columns returned:
        date, home_team, away_team, neutral,
        home_q1, home_q2, home_q3, home_q4,
        away_q1, away_q2, away_q3, away_q4
    """
    if not api_key:
        raise ValueError(
            "api-basketball.com API key required.\n"
            "  1. Sign up at https://rapidapi.com/api-basketball/api/api-basketball\n"
            "  2. Export RAPIDAPI_KEY=<your_key> before running this script."
        )

    headers = {
        "X-RapidAPI-Key":  api_key,
        "X-RapidAPI-Host": "api-basketball.p.rapidapi.com",
    }

    print(f"[api-basketball] Fetching league {league_id}, season {season}...")
    data = _get(
        f"{BASE_API}/games",
        cache_dir,
        params={"league": str(league_id), "season": str(season)},
        extra_headers=headers,
        delay=1.0,
    )

    if isinstance(data, str):
        raise ValueError(f"API returned non-JSON: {data[:200]}")

    games = data.get("response", [])
    print(f"  {len(games)} games in API response.")

    rows = []
    for g in games:
        scores = g.get("scores", {})
        h = scores.get("home", {})
        a = scores.get("away", {})

        # Skip games without quarter data
        if not h.get("quarter_1") and not h.get("quarter_1") == 0:
            continue

        date_str = g.get("date", "")[:10]   # "YYYY-MM-DD"
        home_name = g.get("teams", {}).get("home", {}).get("name", "")
        away_name = g.get("teams", {}).get("away", {}).get("name", "")

        rows.append({
            "date":      pd.Timestamp(date_str),
            "home_team": home_name,
            "away_team": away_name,
            "neutral":   0,
            "home_q1":   int(h.get("quarter_1") or 0),
            "home_q2":   int(h.get("quarter_2") or 0),
            "home_q3":   int(h.get("quarter_3") or 0),
            "home_q4":   int(h.get("quarter_4") or 0),
            "away_q1":   int(a.get("quarter_1") or 0),
            "away_q2":   int(a.get("quarter_2") or 0),
            "away_q3":   int(a.get("quarter_3") or 0),
            "away_q4":   int(a.get("quarter_4") or 0),
        })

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
# Merge BBRef + api-basketball
# ---------------------------------------------------------------------------

def merge_sources(bbref: pd.DataFrame, api: pd.DataFrame) -> pd.DataFrame:
    """
    Join on date + normalised team names.

    BBRef is the authority for box stats; api-basketball is the authority for
    quarter scores and team-name spelling (since it has fewer encoding issues).
    """
    # Build name index from BBRef
    all_names = list(set(bbref.home_team.tolist() + bbref.away_team.tolist()))
    name_idx = _build_name_index(all_names)

    merged_rows = []
    unmatched = 0

    for _, ag in api.iterrows():
        # Find BBRef rows for the same date
        date_mask = (bbref["date"].dt.date == ag["date"].date())
        candidates = bbref[date_mask]
        if candidates.empty:
            unmatched += 1
            continue

        # Match team names
        api_home = _match_name(ag.home_team, name_idx) or ag.home_team
        api_away = _match_name(ag.away_team, name_idx) or ag.away_team

        bbr_match = candidates[
            (candidates.home_team.apply(_normalise) == _normalise(api_home)) |
            (candidates.home_team.apply(_normalise) == _normalise(ag.home_team))
        ]

        box = bbr_match.iloc[0] if not bbr_match.empty else pd.Series(dtype=object)

        merged_rows.append({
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
            "home_fga":   box.get("home_fga") if not box.empty else None,
            "home_fta":   box.get("home_fta") if not box.empty else None,
            "home_tov":   box.get("home_tov") if not box.empty else None,
            "home_oreb":  box.get("home_oreb") if not box.empty else None,
            "away_fga":   box.get("away_fga") if not box.empty else None,
            "away_fta":   box.get("away_fta") if not box.empty else None,
            "away_tov":   box.get("away_tov") if not box.empty else None,
            "away_oreb":  box.get("away_oreb") if not box.empty else None,
        })

    if unmatched:
        print(f"  Warning: {unmatched} api-basketball games had no matching BBRef date.")

    df = pd.DataFrame(merged_rows)
    df = df.sort_values("date").reset_index(drop=True)
    df.insert(0, "game_id", [f"G{i:04d}" for i in range(len(df))])
    df.insert(2, "league", "")   # filled below by caller
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Fetch European basketball game data into bball_totals schema.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--league", nargs="+", default=["euroleague"],
                   metavar="LEAGUE",
                   help="League key(s) to fetch. Use --list-leagues to see options.")
    p.add_argument("--season", type=int, default=2025,
                   help="Season end-year (2024-25 → 2025). Default: 2025")
    p.add_argument("--list-leagues", action="store_true",
                   help="Print all supported leagues and exit.")
    p.add_argument("--bbref-only", action="store_true",
                   help="Fetch BBRef box stats only (no quarter scores).")
    p.add_argument("--out-format", default="csv", choices=["csv", "parquet"])
    p.add_argument("--out-dir",    default="data")
    p.add_argument("--cache-dir",  default="cache")
    return p.parse_args()


def _fetch_one_league(league_key: str, season: int, api_key: str,
                      bbref_only: bool, cache_dir: Path) -> pd.DataFrame | None:
    """Fetch a single league and return a merged DataFrame (or None on error)."""
    cfg = LEAGUE_CONFIG[league_key]
    print(f"\n{'='*60}")
    print(f"League: {cfg['label']}  |  Season: {season}")
    print(f"{'='*60}")

    bbref_df = fetch_bbref_season(cfg["bbref_slug"], season, cache_dir)
    print(f"BBRef: {len(bbref_df)} games with box stats.")

    if bbref_only:
        bbref_df["league"] = cfg["label"]
        return bbref_df

    api_df = fetch_api_basketball_season(
        cfg["api_basketball_id"], season, api_key, cache_dir)
    print(f"api-basketball: {len(api_df)} games with quarter scores.")

    print("Merging sources...")
    merged = merge_sources(bbref_df, api_df)
    merged["league"] = cfg["label"]
    print(f"Merged: {len(merged)} games.")
    return merged


def main():
    args = parse_args()

    if args.list_leagues:
        print(f"\n{'Key':<12} {'Label':<28} {'api-basketball ID':<20} {'Playoffs end'}")
        print("-" * 72)
        for key, cfg in LEAGUE_CONFIG.items():
            month = cfg.get("season_end_month", "?")
            month_name = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",
                          6:"Jun",7:"Jul",8:"Aug"}.get(month, str(month))
            print(f"{key:<12} {cfg['label']:<28} {cfg['api_basketball_id']:<20} {month_name}")
        print()
        return

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    # Validate league keys
    unknown = [l for l in args.league if l not in LEAGUE_CONFIG]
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

    all_frames = []
    for league_key in args.league:
        try:
            df = _fetch_one_league(league_key, args.season, api_key,
                                   args.bbref_only, cache_dir)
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

        stem = "combined_" + "_".join(args.league) + f"_{args.season}"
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
