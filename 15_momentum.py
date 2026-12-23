"""
Step 15 - Match momentum, minute by minute (like the FotMob momentum chart).

Run:  python 15_momentum.py --match-id 8655

FotMob's chart uses its own "expected threat" model. This one follows the same
idea with numbers you can check in the event data:

  threat in a minute = 10 x xG
                     + 1    for every completed pass or carry into the box
                     + 0.25 for every completed pass or carry into the final third

The bar for each minute is the home team's threat minus the away team's,
smoothed over the last few minutes (an exponential average) so one action doesn't
spike it. Bars above the line = home team on top, below = away team on top.
Goals and substitutions are marked.

Saves outputs/momentum_<match>.png and outputs/momentum_<match>.json (the numbers,
for the web page).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sb_data import load_events, load_lineups, load_matches
from config import COMPETITION_ID, SEASON_ID

OUTPUT_DIR = Path(__file__).parent / "outputs"
HOME_COLOUR, AWAY_COLOUR = "#3D7BFF", "#FF3B4E"
BG = "#1d1f24"


def into(loc, end):
    """Did an action that ended at `end` move the ball into the box / final third?"""
    if not isinstance(end, list) or not isinstance(loc, list):
        return 0, 0
    box = end[0] >= 102 and 18 <= end[1] <= 62
    was_box = loc[0] >= 102 and 18 <= loc[1] <= 62
    third = end[0] >= 80 and loc[0] < 80
    return int(box and not was_box), int(third and not box)


def minute_threat(e, team):
    d = e[e["team.name"] == team]
    rows = []
    for _, r in d.iterrows():
        typ = r["type.name"]
        if typ == "Shot":
            rows.append((r["x_min"], 10 * float(r["shot.statsbomb_xg"])))
        elif typ == "Pass" and pd.isna(r["pass.outcome.name"]):
            b, t = into(r["location"], r["pass.end_location"])
            rows.append((r["x_min"], b + 0.25 * t))
        elif typ == "Carry":
            b, t = into(r["location"], r["carry.end_location"])
            rows.append((r["x_min"], b + 0.25 * t))
    if not rows:
        return pd.Series(dtype=float)
    return pd.DataFrame(rows, columns=["m", "v"]).groupby("m")["v"].sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match-id", type=int, default=8655)
    args = ap.parse_args()

    matches = load_matches(COMPETITION_ID, SEASON_ID)
    m = matches[matches["match_id"] == args.match_id].iloc[0]
    home, away = m.home_team, m.away_team
    e = load_events(args.match_id)
    e = e[e["period"] <= 2].copy()
    # one x position per minute: the second half starts after the first half's added time
    end1 = int(e[e["period"] == 1]["minute"].max()) + 1
    e["x_min"] = np.where(e["period"] == 1, e["minute"], e["minute"] - 45 + end1 + 1)
    xs = np.arange(0, int(e["x_min"].max()) + 1)
    th = {tm: minute_threat(e, tm).reindex(xs, fill_value=0.0) for tm in (home, away)}
    diff = th[home] - th[away]
    smooth = diff.ewm(span=4, adjust=False).mean()
    smooth[(xs >= end1) & (xs <= end1)] = 0                       # the half-time gap

    def label(x):
        return int(x) if x < end1 else int(x - end1 - 1 + 45)

    nick = {int(r.player_id): str(r.player).split()[-1].split("-")[0] for r in load_lineups(args.match_id).itertuples()}
    goals = e[(e["type.name"] == "Shot") & (e["shot.outcome.name"] == "Goal")]
    subs = e[e["type.name"] == "Substitution"]
    marks = [dict(x=int(r["x_min"]), minute=int(r["minute"]) + 1, team=r["team.name"], kind="goal",
                  text=f"{nick.get(int(r['player.id']), '?')}") for _, r in goals.iterrows()]
    marks += [dict(x=int(r["x_min"]), minute=int(r["minute"]) + 1, team=r["team.name"], kind="sub",
                   text=f"{nick.get(int(r['substitution.replacement.id']), '?')} on, "
                        f"{nick.get(int(r['player.id']), '?')} off") for _, r in subs.iterrows()]

    fig, ax = plt.subplots(figsize=(14, 4.6), facecolor=BG)
    ax.set_facecolor(BG)
    v = smooth.to_numpy()
    ax.bar(xs, np.clip(v, 0, None), width=0.85, color=HOME_COLOUR)
    ax.bar(xs, np.clip(v, None, 0), width=0.85, color=AWAY_COLOUR)
    ax.axhline(0, color="#8a8f98", lw=0.8)
    top = max(abs(v).max(), 0.5) * 1.35
    ax.set_ylim(-top, top)
    ax.axvspan(end1 - 0.5, end1 + 0.5, color="#2c2f36")
    ax.text(end1, top * 0.9, "HT", color="#c9ced6", ha="center", fontsize=9)
    last_sub_x = {}
    for mk in marks:
        col = HOME_COLOUR if mk["team"] == home else AWAY_COLOUR
        up = mk["team"] == home
        if mk["kind"] == "goal":
            ax.scatter(mk["x"], top * (0.8 if up else -0.8), s=180, color="white", edgecolors=col, linewidths=2.5, zorder=4)
            ax.text(mk["x"] + 0.8, top * (0.8 if up else -0.8), f"GOAL {mk['minute']}' {mk['text']}",
                    color="white", fontsize=10, va="center", fontweight="bold")
        else:
            y = top * (0.55 if up else -0.55)
            ax.annotate("", xy=(mk["x"], y * 0.75), xytext=(mk["x"], y),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
            if mk["x"] - last_sub_x.get(mk["team"], -99) > 3:      # don't stack labels of close changes
                ax.text(mk["x"], y * 1.12, f"{mk['minute']}'", color=col, fontsize=8, ha="center")
            last_sub_x[mk["team"]] = mk["x"]
    ticks = [x for x in xs if label(x) % 15 == 0 and not (end1 <= x <= end1)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{label(x)}'" for x in ticks], color="#c9ced6")
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(-1.5, top * 0.45, home.upper(), color=HOME_COLOUR, fontsize=11, fontweight="bold", ha="right", va="center")
    ax.text(-1.5, -top * 0.45, away.upper(), color=AWAY_COLOUR, fontsize=11, fontweight="bold", ha="right", va="center")
    ax.set_title(f"Match momentum  ·  {home} {m.score} {away}  ·  arrows = substitutions",
                 color="white", fontsize=13, loc="left", pad=14)
    OUTPUT_DIR.mkdir(exist_ok=True)
    png = OUTPUT_DIR / f"momentum_{args.match_id}.png"
    fig.savefig(png, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    data = dict(home=home, away=away, score=m.score, half_gap=end1,
                minutes=[label(x) if x != end1 else None for x in xs],
                momentum=[round(float(x), 3) for x in v], marks=marks,
                threat={home: [round(float(x), 2) for x in th[home]], away: [round(float(x), 2) for x in th[away]]})
    (OUTPUT_DIR / f"momentum_{args.match_id}.json").write_text(json.dumps(data))

    for name, (a, b) in (("first half", (0, end1)), ("second half before the goal", (end1 + 1, goals["x_min"].min() if len(goals) else 0)),
                         ("after the goal", (goals["x_min"].min() if len(goals) else 0, xs.max() + 1))):
        seg = smooth[(xs >= a) & (xs < b)]
        if len(seg):
            print(f"{name:28s}: {home} on top in {int((seg > 0.05).sum())} min, {away} in {int((seg < -0.05).sum())} min")
    print(f"Saved {png.name} and momentum_{args.match_id}.json")


if __name__ == "__main__":
    main()
