"""
sb_data.py - helper functions for getting StatsBomb open data.

StatsBomb publish free match data as JSON files on GitHub:
https://github.com/statsbomb/open-data

These functions download a file once, save a copy in the data/ folder,
and turn it into a pandas DataFrame (a table, like an Excel sheet).
"""

import json
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
DATA_DIR = Path(__file__).parent / "data"


def _get_json(relative_path):
    """Download a JSON file from StatsBomb, or read our saved copy if we have one."""
    local_file = DATA_DIR / relative_path
    if local_file.exists():
        return json.loads(local_file.read_text(encoding="utf-8"))

    response = requests.get(f"{BASE_URL}/{relative_path}", timeout=60)
    response.raise_for_status()  # stop with a clear error if the download failed
    local_file.parent.mkdir(parents=True, exist_ok=True)
    local_file.write_text(response.text, encoding="utf-8")
    return response.json()


def load_matches(competition_id, season_id):
    """Return a table of all matches in one competition season."""
    matches = _get_json(f"matches/{competition_id}/{season_id}.json")
    rows = []
    for m in matches:
        rows.append({
            "match_id": m["match_id"],
            "date": m["match_date"],
            "home_team": m["home_team"]["home_team_name"],
            "away_team": m["away_team"]["away_team_name"],
            "score": f'{m["home_score"]}-{m["away_score"]}',
            "stage": m["competition_stage"]["name"],
        })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def load_events(match_id):
    """
    Return every event in a match (passes, shots, tackles...) as one table.

    pd.json_normalize flattens the nested JSON, so e.g. {"type": {"name": "Pass"}}
    becomes a column called "type.name". We also split the [x, y] locations into
    separate x / y columns, which are easier to work with.
    """
    events = _get_json(f"events/{match_id}.json")
    df = pd.json_normalize(events)

    for col, prefix in [("location", ""), ("pass.end_location", "pass_end_"),
                        ("carry.end_location", "carry_end_"), ("shot.end_location", "shot_end_")]:
        if col in df.columns:
            df[prefix + "x"] = df[col].apply(lambda v: v[0] if isinstance(v, list) else None)
            df[prefix + "y"] = df[col].apply(lambda v: v[1] if isinstance(v, list) else None)

    return df


def load_lineups(match_id):
    """
    Return the squad list for both teams in a match, one row per player.

    Includes everyone named in the squad. Players who never came on have an
    empty "positions" list. Each position entry says when the player started
    and stopped playing there (match clock "MM:SS"; to=None means the final whistle).
    """
    teams = _get_json(f"lineups/{match_id}.json")
    rows = []
    for team in teams:
        for p in team["lineup"]:
            name = (p["player_nickname"] or p["player_name"]).replace("''", "'")
            rows.append({
                "team": team["team_name"],
                "player_id": p["player_id"],
                "player": name,
                "jersey_number": p["jersey_number"],
                "positions": p["positions"],
                "started": any(pos["start_reason"] == "Starting XI" for pos in p["positions"]),
                "cards": ", ".join(c["card_type"] for c in p["cards"]),
            })
    return pd.DataFrame(rows)
