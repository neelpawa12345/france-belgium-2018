"""
config.py - the settings you are most likely to change.

Every script imports these values, so you only edit them in one place.
"""

# Which match to analyse. 8658 = 2018 FIFA World Cup Final, France 4-2 Croatia.
# Run 01_explore_match.py to see other match IDs you can use.
MATCH_ID = 8658

# Which team to study. Must match the team name exactly as StatsBomb spells it.
TEAM = "France"

# Competition/season used when listing other matches (43 / 3 = World Cup 2018).
COMPETITION_ID = 43
SEASON_ID = 3

# How many groups ("clusters") to split the attacking moves into.
N_CLUSTERS = 4
