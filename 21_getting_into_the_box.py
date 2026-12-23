"""
Step 21 - What could Belgium have done better? How teams get into the box.

Run:  python 21_getting_into_the_box.py --match-id 8655 --team Belgium

Counts every open-play attempt to get the ball into the penalty area, in three kinds:
  cross   StatsBomb calls the pass a cross
  pass    any other pass into the box
  carry   a player runs into the box with the ball
and what each led to: the expected goals (xG) of the team's shots in the same move within
10 seconds. All 64 World Cup 2018 matches give the going rate for each kind; the chosen
team's own matches show what it normally did, and what it did in this one.

A TRAP.  A cross that fails is still counted as a cross, but a run that fails just outside
the box never becomes a "carry into the box". Compared like that, carries look better than
they are. So balls lost on the run near the box (a failed dribble, a tackle, a bad touch)
are added as failed carries, which gives a second, tougher figure.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sb_data import load_events, load_matches

OUT_DIR = Path(__file__).resolve().parent / "outputs"
COMPETITION, SEASON = 43, 3
KINDS = ["cross", "pass", "carry"]
RESTARTS = ["Corner", "Free Kick", "Throw-in", "Kick Off", "Goal Kick"]


def in_box(x, y):
    return (x >= 102) & y.between(18, 62)              # StatsBomb's 120 x 80 pitch


def entries(match_id):
    e = load_events(match_id)
    e = e[e["period"] <= 2].sort_values("index").copy()
    e["s"] = e["minute"] * 60 + e["second"]
    shots = e[(e["type.name"] == "Shot") & (e["shot.type.name"] == "Open Play")]
    rows, dribbles = [], []
    for tm, t in e.groupby("team.name"):
        outside = ~in_box(t["x"], t["y"])
        p = t[(t["type.name"] == "Pass") & in_box(t["pass_end_x"], t["pass_end_y"]) & outside & ~t["pass.type.name"].isin(RESTARTS)]
        cross = p["pass.cross"].eq(True) if "pass.cross" in p else pd.Series(False, index=p.index)
        c = t[(t["type.name"] == "Carry") & in_box(t["carry_end_x"], t["carry_end_y"]) & outside]
        lost = t[(t["type.name"].isin(["Dispossessed", "Miscontrol"]) | ((t["type.name"] == "Dribble") & (t["dribble.outcome.name"] == "Incomplete")))
                 & (t["x"] >= 87) & outside]
        mine = shots[shots["team.name"] == tm]
        for kind, d in (("cross", p[cross]), ("pass", p[~cross]), ("carry", c), ("lost", lost)):
            for r in d.itertuples():
                q = mine[(mine["possession"] == r.possession) & mine["s"].between(r.s, r.s + 10) & (mine["index"] > e.at[r.Index, "index"])]
                rows.append(dict(match=match_id, team=tm, kind=kind, t=r.s / 60, y=r.y,
                                 xg=0.0 if kind == "lost" else 1 - np.prod(1 - q["shot.statsbomb_xg"])))
        d = t[t["type.name"] == "Dribble"]
        for n, g in d.groupby("player.name"):
            dribbles.append(dict(match=match_id, team=tm, player=n, tried=len(g), won=int((g["dribble.outcome.name"] == "Complete").sum())))
    return pd.DataFrame(rows), pd.DataFrame(dribbles)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match-id", type=int, default=8655)
    ap.add_argument("--team", default="Belgium")
    args = ap.parse_args()
    m = load_matches(COMPETITION, SEASON)
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(entries, m["match_id"]))
    a, dr = pd.concat([g[0] for g in got]), pd.concat([g[1] for g in got])

    rng = np.random.default_rng(0)
    ids = m["match_id"].to_numpy()
    rate = {}
    for name, kinds in [(k, [k]) for k in KINDS] + [("carry, counting lost balls", ["carry", "lost"])]:
        by = a[a["kind"].isin(kinds)].groupby("match")["xg"].agg(["sum", "size"]).reindex(ids, fill_value=0).to_numpy()
        boot = [np.divide(*by[rng.integers(0, len(ids), len(ids))].sum(axis=0)) for _ in range(2000)]
        rate[name] = dict(n=int(by[:, 1].sum()), xg=round(float(np.divide(*by.sum(axis=0))), 3),
                          low=round(float(np.percentile(boot, 2.5)), 3), high=round(float(np.percentile(boot, 97.5)), 3))
    print("Worth of one attempt (xG within 10 seconds), all 64 matches:")
    print(pd.DataFrame(rate).T.to_string(), "\n")

    e = load_events(args.match_id)
    goal = e[(e["type.name"] == "Shot") & (e["shot.outcome.name"] == "Goal") & (e["team.name"] != args.team)]
    behind = float((goal["minute"] + goal["second"] / 60).min())
    mine = a[(a["team"] == args.team) & a["kind"].isin(KINDS)]
    per = mine.groupby(["match", "kind"]).size().unstack(fill_value=0).reindex(columns=KINDS, fill_value=0)
    here = mine[mine["match"] == args.match_id]
    subs = e[(e["type.name"] == "Substitution") & (e["team.name"] == args.team) & (e["period"] <= 2)]
    cuts = [0.0, behind] + sorted(t for t in (subs["minute"] + subs["second"] / 60) if behind < t < 90) + [200.0]
    whole = e[e["period"] <= 2]
    end = float((whole["minute"] + whole["second"] / 60).max())
    shots = e[(e["type.name"] == "Shot") & (e["team.name"] == args.team)]
    shot_t = shots["minute"] + shots["second"] / 60
    count = lambda d: {k: int((d["kind"] == k).sum()) for k in KINDS}
    others = per.drop(index=args.match_id)
    d = dr[(dr["match"] == args.match_id) & (dr["team"] == args.team)].sort_values("won", ascending=False)
    out = dict(team=args.team, behind_from=round(behind, 1), rate=rate, usual={k: round(float(others[k].mean()), 1) for k in KINDS},
               usual_matches=len(others), before=count(here[here["t"] < behind]), after=count(here[here["t"] >= behind]),
               spells=[dict(start=round(lo, 1), end=round(min(hi, end), 1), **count(here[here["t"].between(lo, hi, inclusive="left")]),
                            shots=int(shot_t.between(lo, hi, inclusive="left").sum()),
                            xg=round(float(shots["shot.statsbomb_xg"][shot_t.between(lo, hi, inclusive="left")].sum()), 2))
                       for lo, hi in zip(cuts, cuts[1:])],
               dribbles=[dict(player=r.player, tried=int(r.tried), won=int(r.won)) for r in d.itertuples()])
    print(per.to_string(), "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rate"}, indent=1, ensure_ascii=False))
    (OUT_DIR / f"into_the_box_{args.match_id}.json").write_text(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
