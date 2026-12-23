"""
Step 2 - Plot a team's average formation.

Run:  python 02_average_formation.py

Idea: for each player in the starting XI, take the average (mean) x and y
position of everything they did on the ball. Plot those dots on a pitch and
you get a picture of the team's shape.

We only use events before the team's first substitution, so the shape
shows the starting eleven playing together.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from mplsoccer import Pitch

from config import MATCH_ID, TEAM
from sb_data import load_events

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

events = load_events(MATCH_ID)
team_events = events[events["team.name"] == TEAM]

# 1. Who started, and in what formation? (The "Starting XI" event lists them.)
starting = team_events[team_events["type.name"] == "Starting XI"].iloc[0]
formation = str(int(starting["tactics.formation"]))  # e.g. 4231 -> "4231"
lineup = starting["tactics.lineup"]
starters = {p["player"]["name"]: p["jersey_number"] for p in lineup}
print(f"{TEAM} started in a {'-'.join(formation)}")

# 2. Find when the team made its first substitution.
subs = team_events[team_events["type.name"] == "Substitution"]
first_sub_minute = subs["minute"].min() if len(subs) else 999
print(f"Using events up to minute {first_sub_minute} (first substitution)")

# 3. Average position of each starter (only events that have a location).
before_sub = team_events[(team_events["minute"] < first_sub_minute) & team_events["x"].notna()]
before_sub = before_sub[before_sub["player.name"].isin(starters)]
avg = before_sub.groupby("player.name").agg(x=("x", "mean"), y=("y", "mean"), touches=("x", "size"))
avg["number"] = avg.index.map(starters)
print("\nAverage positions (StatsBomb pitch is 120 x 80, attacking left to right):")
print(avg.round(1).sort_values("x").to_string())

# 4. Draw the pitch. Bigger dot = more touches of the ball.
pitch = Pitch(pitch_type="statsbomb", pitch_color="#22312b", line_color="#c7d5cc")
fig, ax = pitch.draw(figsize=(10, 7))
pitch.scatter(avg["x"], avg["y"], s=avg["touches"] * 8, color="#4c9be8",
              edgecolors="white", linewidth=1.5, zorder=2, ax=ax)
for name, row in avg.iterrows():
    pitch.annotate(str(row["number"]), (row["x"], row["y"]), ax=ax, color="white",
                   ha="center", va="center", fontsize=11, fontweight="bold", zorder=3)
    pitch.annotate(name.split()[-1], (row["x"], row["y"] - 4.5), ax=ax, color="white",
                   ha="center", va="center", fontsize=8, zorder=3)
ax.set_title(f"{TEAM} average positions (formation {'-'.join(formation)}), "
             f"match {MATCH_ID}, to {first_sub_minute}'", fontsize=13)

out_file = OUTPUT_DIR / f"formation_{TEAM.lower().replace(' ', '_')}_{MATCH_ID}.png"
fig.savefig(out_file, dpi=150, bbox_inches="tight")
print(f"\nSaved chart to {out_file}")
plt.show()
