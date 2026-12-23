"""
Step 5 - A team's whole tournament: results, lineups and player stats.

Run:  python 05_team_tournament.py

By default this is France at the 2018 World Cup (they won it). StatsBomb's free
data has every one of their 7 matches. The script downloads them all and builds:

  1. A results table   - opponent, score, formation, shots, xG for each match
  2. Starting XIs      - who started each game, in which position
  3. Player totals     - minutes, goals, assists, shots, xG, cards per player
  4. A chart           - France's xG vs their opponents' xG, match by match

Everything is saved as CSV files, which open in Excel or SPSS.

xG ("expected goals") = how likely a shot was to go in, from 0 to 1, based on
thousands of similar shots. Adding up a team's xG says how many goals their
chances were "worth", whatever actually happened.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import COMPETITION_ID, SEASON_ID, TEAM
from sb_data import load_events, load_lineups, load_matches

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
slug = TEAM.lower().replace(" ", "_")


def clock_to_minutes(clock):
    """Turn a match clock like '54:07' into minutes as a number (54.12)."""
    mins, secs = clock.split(":")
    return int(mins) + int(secs) / 60


# ---- Which matches did the team play? ----
matches = load_matches(COMPETITION_ID, SEASON_ID)
team_matches = matches[(matches["home_team"] == TEAM) | (matches["away_team"] == TEAM)]
print(f"{TEAM} played {len(team_matches)} matches. Downloading events and lineups...")

results, starting_xis, player_rows = [], [], []

for _, m in team_matches.iterrows():
    events = load_events(m["match_id"])
    lineups = load_lineups(m["match_id"])
    opponent = m["away_team"] if m["home_team"] == TEAM else m["home_team"]
    home_goals, away_goals = map(int, m["score"].split("-"))
    team_goals, opp_goals = (home_goals, away_goals) if m["home_team"] == TEAM else (away_goals, home_goals)

    shots = events[events["type.name"] == "Shot"]
    team_shots = shots[shots["team.name"] == TEAM]
    opp_shots = shots[shots["team.name"] == opponent]
    starting = events[(events["type.name"] == "Starting XI") & (events["team.name"] == TEAM)].iloc[0]
    formation = "-".join(str(int(starting["tactics.formation"])))

    results.append({
        "date": m["date"], "stage": m["stage"], "opponent": opponent,
        "score": f"{team_goals}-{opp_goals}",
        "result": "W" if team_goals > opp_goals else "D" if team_goals == opp_goals else "L",
        "formation": formation,
        "shots": len(team_shots), "opp_shots": len(opp_shots),
        "xG": round(team_shots["shot.statsbomb_xg"].sum(), 2),
        "opp_xG": round(opp_shots["shot.statsbomb_xg"].sum(), 2),
        "passes": int(((events["type.name"] == "Pass") & (events["team.name"] == TEAM)).sum()),
    })

    # When did the match end? (the latest clock time of any event)
    match_end = (events["minute"] + events["second"] / 60).max()

    squad = lineups[lineups["team"] == TEAM]
    for _, p in squad.iterrows():
        # Minutes played = add up every spell on the pitch (some players have several).
        minutes = sum(
            (clock_to_minutes(pos["to"]) if pos["to"] else match_end) - clock_to_minutes(pos["from"])
            for pos in p["positions"]
        )
        my_shots = team_shots[team_shots["player.id"] == p["player_id"]]
        assists = events[(events["player.id"] == p["player_id"])
                         & (events.get("pass.goal_assist", pd.Series(False, index=events.index)) == True)]
        player_rows.append({
            "player": p["player"], "jersey_number": p["jersey_number"], "opponent": opponent,
            "started": p["started"], "minutes": round(minutes),
            "goals": int((my_shots["shot.outcome.name"] == "Goal").sum()),
            "assists": len(assists),
            "shots": len(my_shots), "xG": my_shots["shot.statsbomb_xg"].sum(),
            "cards": p["cards"],
        })
        if p["started"]:
            starting_xis.append({"opponent": opponent, "player": p["player"],
                                 "position": p["positions"][0]["position"]})

# ---- 1. Results ----
results = pd.DataFrame(results)
print(f"\n=== {TEAM} results ===")
print(results.to_string(index=False))

# ---- 2. Starting XIs: one row per player, one column per opponent ----
xi = pd.DataFrame(starting_xis).pivot(index="player", columns="opponent", values="position")
xi = xi[results["opponent"]]                       # columns in match order
xi["starts"] = xi.notna().sum(axis=1)
xi = xi.sort_values("starts", ascending=False).fillna("-")
print(f"\n=== Starting XIs (position played; '-' = didn't start) ===")
print(xi.to_string())

# ---- 3. Player totals across the tournament ----
players = pd.DataFrame(player_rows)
totals = players.groupby(["player", "jersey_number"]).agg(
    apps=("minutes", lambda s: (s > 0).sum()), starts=("started", "sum"),
    minutes=("minutes", "sum"), goals=("goals", "sum"), assists=("assists", "sum"),
    shots=("shots", "sum"), xG=("xG", "sum"),
    cards=("cards", lambda s: ", ".join(c for c in s if c)),
).reset_index()
totals["xG"] = totals["xG"].round(2)
totals = totals.sort_values(["minutes"], ascending=False)
print(f"\n=== Player totals (goals exclude own goals and penalty shoot-outs) ===")
print(totals.to_string(index=False))

# ---- Save tables ----
results.to_csv(OUTPUT_DIR / f"{slug}_results.csv", index=False)
xi.to_csv(OUTPUT_DIR / f"{slug}_starting_xis.csv")
totals.to_csv(OUTPUT_DIR / f"{slug}_player_totals.csv", index=False)

# ---- 4. Chart: xG for vs against, match by match ----
fig, ax = plt.subplots(figsize=(10, 5))
x = range(len(results))
ax.bar([i - 0.2 for i in x], results["xG"], width=0.4, label=f"{TEAM} xG", color="#2f6fd0")
ax.bar([i + 0.2 for i in x], results["opp_xG"], width=0.4, label="Opponent xG", color="#c9c9c9")
for i, r in results.iterrows():
    ax.text(i, max(r["xG"], r["opp_xG"]) + 0.08, r["score"], ha="center", fontweight="bold")
ax.set_xticks(list(x))
ax.set_xticklabels([f"{o}\n{s}" for o, s in zip(results["opponent"], results["stage"])], fontsize=9)
ax.set_ylim(0, max(results["xG"].max(), results["opp_xG"].max()) * 1.2)  # room for the scores
ax.set_ylabel("Expected goals (xG)")
ax.set_title(f"{TEAM}: chances created vs conceded, match by match (actual score on top)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
out_file = OUTPUT_DIR / f"{slug}_xg_by_match.png"
fig.savefig(out_file, dpi=150, bbox_inches="tight")

print(f"\nSaved 3 CSV tables and a chart to {OUTPUT_DIR}")
plt.show()
