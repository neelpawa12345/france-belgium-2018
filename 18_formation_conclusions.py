"""
Step 18 - What formation did each team really play, and did it change?

Run:  python 18_formation_conclusions.py --match-id 8655

Script 11 showed that the TV camera is too zoomed in to read whole formations. So this
one uses StatsBomb's events, which cover every player for the whole match: a player's
spot is the average position of everything he did with the ball. Two spells are
compared, with (nearly) the same players on the pitch:

  up to the first goal   v   from the first change after it to the next team's change

Small samples can mislead, so each move forward or back gets a 95% range (bootstrap:
re-drawing the player's own actions 2,000 times). Only moves whose whole range is on
one side of zero are called real. Positions are where players TOUCHED the ball, not
where they stood when the other team had it.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch

from config import TEAM
from sb_data import load_events, load_lineups

OUT_DIR = Path(__file__).resolve().parent / "outputs"
L, W = 105.0, 68.0
BG, LINE_C, TEAM_COLOUR, OPP_COLOUR = "#22312b", "#c7d5cc", "#3D7BFF", "#FF3B4E"
ON_BALL = ["Pass", "Ball Receipt*", "Carry", "Shot", "Dribble"]
MIN_ACTIONS = 9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match-id", type=int, default=8655)
    args = ap.parse_args()
    e = load_events(args.match_id)
    listed = {r["team.name"]: "-".join(str(int(r["tactics.formation"])))
              for _, r in e[e["type.name"] == "Starting XI"].iterrows()}
    e = e[e["period"] <= 2].copy()
    e["t"] = e["minute"] + e["second"] / 60
    goal = float(e[(e["type.name"] == "Shot") & (e["shot.outcome.name"] == "Goal")]["t"].min())
    subs = e[(e["type.name"] == "Substitution") & (e["t"] > goal)].sort_values("t")
    first = subs.iloc[0]
    later = subs[subs["team.name"] != first["team.name"]]
    spells = {"before": (0.0, goal), "after": (float(first["t"]), float(later["t"].min()) if len(later) else 90.0)}
    names, keepers = {}, set()
    for r in load_lineups(args.match_id).itertuples():
        nm = str(r.player)
        names[r.player_id] = " ".join(nm.split()[-2:]) if " De " in nm else nm.split()[-1]
        if any(p["position"] == "Goalkeeper" for p in r.positions):
            keepers.add(r.player_id)
    on = e[e["type.name"].isin(ON_BALL) & e["location"].notna() & e["player.id"].notna()]
    on = on[~on["player.id"].isin(keepers)].copy()
    on["x"] = [l[0] * L / 120 for l in on["location"]]
    on["y"] = [l[1] * W / 80 for l in on["location"]]
    teams = sorted(listed, key=lambda t: t != TEAM)
    rng = np.random.default_rng(0)
    pos, moves = {}, []
    for tm in teams:
        g = {k: on[(on["team.name"] == tm) & (on["t"] >= a) & (on["t"] < b)] for k, (a, b) in spells.items()}
        for k, d in g.items():
            pos[(tm, k)] = [dict(name=names[i], x=round(float(p["x"].mean()), 1), y=round(float(p["y"].mean()), 1), n=len(p))
                            for i, p in d.groupby("player.id") if len(p) >= MIN_ACTIONS]
        for i in set(g["before"]["player.id"]) & set(g["after"]["player.id"]):
            a, b = (g[k][g[k]["player.id"] == i]["x"].to_numpy() for k in ("before", "after"))
            if min(len(a), len(b)) < MIN_ACTIONS:
                continue
            boot = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(2000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            moves.append(dict(team=tm, player=names[i], move_m=round(float(b.mean() - a.mean()), 1), low=round(float(lo), 1),
                              high=round(float(hi), 1), n_before=len(a), n_after=len(b), real=bool(lo > 0 or hi < 0)))
    mv = pd.DataFrame(moves).sort_values(["team", "move_m"])
    print(mv.to_string(index=False))
    mv.to_csv(OUT_DIR / f"formation_moves_{args.match_id}.csv", index=False)
    (OUT_DIR / f"formations_{args.match_id}.json").write_text(json.dumps(dict(
        listed=listed, spells={k: [round(v) for v in s] for k, s in spells.items()},
        positions=[dict(team=t, spell=k, players=p) for (t, k), p in pos.items()], moves=moves), ensure_ascii=False))

    pitch = Pitch(pitch_type="custom", pitch_length=L, pitch_width=W, pitch_color=BG, line_color=LINE_C)
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG)
    for i, tm in enumerate(teams):
        for j, k in enumerate(("before", "after")):
            ax = axs[i, j]
            pitch.draw(ax=ax)
            for p in pos[(tm, k)]:
                ax.scatter(p["x"], W - p["y"], s=150 + 2.2 * p["n"], color=TEAM_COLOUR if tm == TEAM else OPP_COLOUR,
                           edgecolors="white", linewidths=1.4, zorder=3)
                ax.text(p["x"], W - p["y"] - 4.6, p["name"], color="white", fontsize=9, ha="center", zorder=4)
            a, b = spells[k]
            ax.set_title(f"{tm}, {a:.0f}'-{b:.0f}' ({'before the goal' if k == 'before' else 'after ' + first['team.name'] + chr(39) + 's first change'})  ·  on paper {listed[tm]}", color="white", fontsize=12)
    fig.suptitle("Average position on the ball (StatsBomb)  ·  attacking left to right  ·  bigger dot = more actions",
                 color="white", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_DIR / f"formation_conclusions_{args.match_id}.png", dpi=120, facecolor=BG)


if __name__ == "__main__":
    main()
