"""
Step 1 - Load a match and have a look at it.

Run:  python 01_explore_match.py

Think of this like opening a new dataset in SPSS and checking the
variable view and frequencies before doing any analysis.
"""

from config import COMPETITION_ID, MATCH_ID, SEASON_ID
from sb_data import load_events, load_matches

# 1. Which matches are available in this competition?
matches = load_matches(COMPETITION_ID, SEASON_ID)
print(f"{len(matches)} matches in this competition. Last five:")
print(matches.tail(5).to_string(index=False))

# 2. Load every event from our chosen match.
events = load_events(MATCH_ID)
print(f"\nMatch {MATCH_ID}: {len(events)} events, {events.shape[1]} columns")

# 3. A frequency table of event types (like SPSS Analyze > Frequencies).
print("\nMost common event types:")
print(events["type.name"].value_counts().head(10).to_string())

# 4. Simple team comparison: passes, shots and goals.
passes = events[events["type.name"] == "Pass"]
shots = events[events["type.name"] == "Shot"]
summary = (
    passes.groupby("team.name").size().to_frame("passes")
    .join(shots.groupby("team.name").size().to_frame("shots"))
    .join(shots[shots["shot.outcome.name"] == "Goal"].groupby("team.name").size().to_frame("goals"))
    .fillna(0).astype(int)
)
print("\nTeam summary (goals exclude own goals):")
print(summary.to_string())
