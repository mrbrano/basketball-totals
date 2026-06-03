"""
run_example.py
==============

End-to-end demo on synthetic data. Run:  python run_example.py

Swap `synthetic.make_games(...)` for your scraped frame (matching schema)
and everything downstream is unchanged.
"""
import pandas as pd
from bball_totals import TotalsEngine, synthetic, possessions
from bball_totals.engine import walk_forward_eval

pd.set_option("display.width", 120, "display.max_columns", 20)


def main():
    # 1) data ---------------------------------------------------------------
    games = synthetic.make_games(n_games=500, n_teams=12, seed=42)
    print(f"Loaded {len(games)} games, {games.home_team.nunique()} teams.\n")

    # 2) context: who plays fast, who is efficient --------------------------
    pace = possessions.team_pace_table(games)
    print("=== Pace / efficiency (opponent-UNadjusted context) ===")
    print(pace.round(1).head(6), "\n")

    # 3) fit the engine -----------------------------------------------------
    engine = TotalsEngine(alpha=25.0, half_life_days=240, n_sims=40000).fit(games)

    # 4) project one matchup ------------------------------------------------
    home, away = "Team_03", "Team_07"
    proj = engine.project(home, away, neutral=False)
    print(f"=== Projection: {home} (home) vs {away} ===")
    print(pd.DataFrame([proj[s].summary() for s in ("Q1", "H1", "FT")]).to_string(index=False), "\n")

    # 5) the five target markets at example lines ---------------------------
    lines = {"Q1": proj["Q1"].fair_line() - 1,    # demo lines near fair value
             "H1": proj["H1"].fair_line() + 1,
             "FT": proj["FT"].fair_line() + 1}
    print("=== Five target markets ===")
    print(engine.market_report(home, away, lines).to_string(index=False), "\n")

    # 6) sweep a line to see how P(over) moves ------------------------------
    print("=== FT over-probability across lines ===")
    ft = proj["FT"]
    for line in range(int(ft.fair_line()) - 8, int(ft.fair_line()) + 9, 4):
        print(f"  line {line:>3}.5 -> P(over) = {ft.over_under(line + 0.5).p_over:.3f}")
    print()

    # 7) out-of-sample projection accuracy ----------------------------------
    print("=== Walk-forward accuracy (expected total vs actual) ===")
    print(walk_forward_eval(games, min_train=200, step=50,
                            alpha=25.0, half_life_days=240, n_sims=4000).round(2))


if __name__ == "__main__":
    main()
