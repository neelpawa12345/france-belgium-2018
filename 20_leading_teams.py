"""
Step 20 - Do teams really drop deeper once they lead? (all 64 World Cup 2018 matches)

Run:  python 20_leading_teams.py

France v Belgium is one match, and one match can't show a habit. This script asks the
same question of the whole tournament, with StatsBomb's free event data.

HOW DEEP IS A TEAM?  Two measures, in metres from the team's own goal line:
  defending   the average spot of its defensive actions (pressures, tackles, blocks,
              interceptions, clearances, ball recoveries)
  on the ball the average spot of its passes, receptions, carries, dribbles and shots
Goalkeepers are left out. So is everything after a red card, and extra time.

A FAIR COMPARISON.  Good teams lead more often, and every team changes as a match goes
on. So each match is cut into 5-minute blocks and a regression (least squares) compares
each team WITH ITSELF in the same match, and takes off what the average team does at that
minute. What is left is the effect of leading, compared with being level.

HOW SURE?  The ranges are 95% bootstrap ranges: whole matches are re-drawn 1,000 times,
because blocks from the same match are not independent.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import TEAM
from sb_data import load_events, load_lineups, load_matches

OUT_DIR = Path(__file__).resolve().parent / "outputs"
COMPETITION, SEASON = 43, 3                   # World Cup 2018
SCALE = 105 / 120                             # StatsBomb's pitch is 120 long; ours is 105 m
BLOCK, MIN_ACTIONS, DRAWS = 5, 3, 1000
DEFENDING = ["Pressure", "Duel", "Block", "Interception", "Clearance", "Ball Recovery", "Foul Committed"]
ON_BALL = ["Pass", "Ball Receipt*", "Carry", "Dribble", "Shot"]
SINCE = [(0, 10), (10, 20), (20, 30), (30, 99)]      # minutes since going ahead
BG, INK, MUTE, BLUE, YELLOW = "#0f3d26", "#f3f6ec", "#b3ccbc", "#3d7bff", "#ffd23f"


def one_match(match_id):
    """Every outfield action of a match, with the score at that moment from that team's side."""
    e = load_events(match_id)
    e = e[e["period"] <= 2].sort_values(["period", "minute", "second", "index"]).copy()
    # a clock that never overlaps: first-half added time stays before the second half
    e["t"] = e["minute"] + e["second"] / 60
    e["block"] = np.where(e["period"] == 1, np.minimum(e["t"], 44.9) // BLOCK, np.minimum(e["t"], 89.9) // BLOCK).astype(int)
    keepers = {r.player_id for r in load_lineups(match_id).itertuples()
               if any(p["position"] == "Goalkeeper" for p in r.positions)}
    teams = e["team.name"].dropna().unique()
    goal = ((e["type.name"] == "Shot") & (e.get("shot.outcome.name") == "Goal")) | (e["type.name"] == "Own Goal For")
    red = pd.Series(False, index=e.index)
    for col in ("foul_committed.card.name", "bad_behaviour.card.name"):
        if col in e:
            red |= e[col].isin(["Red Card", "Second Yellow"])
    out = []
    for tm in teams:
        other = [t for t in teams if t != tm][0]
        diff = (goal & (e["team.name"] == tm)).cumsum() - (goal & (e["team.name"] == other)).cumsum()
        state = np.sign(diff)
        # minutes played since this lead began (the half-time break doesn't count)
        starts = (state != state.shift()).cumsum()
        since = e["t"] - e.groupby(starts)["t"].transform("first")
        k = (e["team.name"] == tm) & e["x"].notna() & ~e["player.id"].isin(keepers) & (red.cumsum() == 0)
        k &= e["type.name"].isin(DEFENDING + ON_BALL)
        d = e[k]
        out.append(pd.DataFrame(dict(match=match_id, team=tm, other=other, t=d["t"], period=d["period"], block=d["block"],
                                     state=state[k], since=since[k].clip(lower=0), x=d["x"] * SCALE,
                                     kind=np.where(d["type.name"].isin(DEFENDING), "defending", "on the ball"))))
    return pd.concat(out)


def blocks(a, by_since=False):
    """Average depth per team, match, 5-minute block and score state."""
    a = a.copy()
    a["since_n"] = 0
    if by_since:
        for n, (lo, hi) in enumerate(SINCE):
            a.loc[(a["state"] == 1) & a["since"].between(lo, hi, inclusive="left"), "since_n"] = n
    g = a.groupby(["match", "team", "block", "state", "since_n"])["x"].agg(["mean", "size"]).reset_index()
    return g[g["size"] >= MIN_ACTIONS]


def effects(g, by_since=False):
    """Least squares: depth ~ team-in-this-match + minute block + score state, weighted by actions."""
    unit = pd.factorize(g["match"].astype(str) + g["team"] + (g["copy"].astype(str) if "copy" in g else ""))[0]
    block = pd.factorize(g["block"])[0]
    n = len(g)
    state = g["state"].to_numpy()
    if by_since:
        last = np.c_[[(state == 1) & (g["since_n"].to_numpy() == k) for k in range(len(SINCE))]].T
    else:
        last = (state == 1)[:, None]
    X = np.zeros((n, unit.max() + 1 + block.max() + 1 + last.shape[1]))
    X[np.arange(n), unit] = 1
    X[np.arange(n), unit.max() + 1 + block] = 1
    X[:, -last.shape[1]:] = last
    X = np.c_[X, state == -1]
    w = np.sqrt(g["size"].to_numpy())
    b = np.linalg.lstsq(X * w[:, None], g["mean"].to_numpy() * w, rcond=None)[0]
    return b[-last.shape[1] - 1:]                      # leading (or each spell of it), then trailing


def with_range(g, by_since=False, draws=DRAWS):
    rng = np.random.default_rng(0)
    parts = {m: d for m, d in g.groupby("match")}
    ids = list(parts)
    est = effects(g, by_since)

    def draw(pick):
        return effects(pd.concat([parts[m].assign(copy=c) for c, m in enumerate(pick)]), by_since)
    picks = [rng.choice(ids, len(ids)) for _ in range(draws)]
    with ThreadPoolExecutor(4) as ex:
        boot = np.array(list(ex.map(draw, picks)))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return [dict(metres=round(float(m), 1), low=round(float(a), 1), high=round(float(b), 1)) for m, a, b in zip(est, lo, hi)]


def each_match(a, team, kind):
    """One team's matches: average depth while level and while ahead, straight from the actions."""
    rng = np.random.default_rng(0)
    rows = []
    d = a[(a["team"] == team) & (a["kind"] == kind)]
    for m, g in d.groupby("match"):
        lev, up = (g[g["state"] == s]["x"].to_numpy() for s in (0, 1))
        r = dict(match=int(m), other=g["other"].iloc[0], n_level=len(lev), n_ahead=len(up))
        if len(lev) >= 15 and len(up) >= 15:
            boot = [rng.choice(up, len(up)).mean() - rng.choice(lev, len(lev)).mean() for _ in range(2000)]
            r.update(level=round(lev.mean(), 1), ahead=round(up.mean(), 1), change=round(up.mean() - lev.mean(), 1),
                     low=round(np.percentile(boot, 2.5), 1), high=round(np.percentile(boot, 97.5), 1))
        rows.append(r)
    return rows


def spells_of(a, match_id, team):
    """One match in four parts: up to the first goal, up to the next change, up to the other
    team's first change after that, and the rest."""
    e = load_events(match_id)
    e = e[e["period"] <= 2].assign(t=e["minute"] + e["second"] / 60)
    goal = float(e[(e["type.name"] == "Shot") & (e["shot.outcome.name"] == "Goal")]["t"].min())
    subs = e[(e["type.name"] == "Substitution") & (e["t"] > goal)].sort_values("t")
    if subs["team.name"].nunique() < 2:                 # no goal, or only one team made changes after it
        return []
    first = subs.iloc[0]
    reply = float(subs[subs["team.name"] != first["team.name"]]["t"].min())
    cuts = [0, goal, float(first["t"]), reply, 200]
    d = a[(a["match"] == match_id) & (a["team"] == team)]
    out = []
    for lo, hi in zip(cuts, cuts[1:]):
        g = d[d["t"].between(lo, hi, inclusive="left")]
        k = {n: g[g["kind"] == n]["x"] for n in ("defending", "on the ball")}
        out.append(dict(start=round(lo), end=round(min(hi, 95)), defending=round(k["defending"].mean(), 1), n_defending=len(k["defending"]),
                        on_ball=round(k["on the ball"].mean(), 1), n_on_ball=len(k["on the ball"])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match-id", type=int, default=8655, help="the match to split into spells")
    args = ap.parse_args()
    matches = load_matches(COMPETITION, SEASON)
    with ThreadPoolExecutor(4) as ex:                 # the first run downloads them (about 180 MB)
        a = pd.concat(ex.map(one_match, matches["match_id"]))
    order = {m: i for i, m in enumerate(matches["match_id"])}
    ahead = a[a["state"] == 1].groupby(["match", "team"]).ngroups
    print(f"{len(matches)} matches, {len(a):,} outfield actions, {ahead} times a team was ahead\n")
    result = dict(matches=len(matches), actions=len(a), leads=ahead, since=[list(s) for s in SINCE], effect={}, spells={}, team={}, teams={})
    for kind in ("defending", "on the ball"):
        k = a[a["kind"] == kind]
        lead, trail = with_range(blocks(k))
        result["effect"][kind] = dict(leading=lead, trailing=trail)
        spells = with_range(blocks(k, True), True)[:-1]
        result["spells"][kind] = spells
        print(f"{kind.upper()}: leading {lead['metres']:+.1f} m ({lead['low']:+.1f} to {lead['high']:+.1f}), "
              f"trailing {trail['metres']:+.1f} m ({trail['low']:+.1f} to {trail['high']:+.1f}), compared with level")
        for (lo, hi), s in zip(SINCE, spells):
            print(f"   {lo}-{hi} min after going ahead: {s['metres']:+.1f} m ({s['low']:+.1f} to {s['high']:+.1f})")
        rows = sorted(each_match(a, TEAM, kind), key=lambda r: order[r["match"]])
        result["team"][kind] = rows
        print(pd.DataFrame(rows).to_string(index=False), "\n")
        # the simple version for every team, to see where this one ranks
        alls = []
        for tm in a["team"].unique():
            q = [r for r in each_match(a, tm, kind) if "change" in r] if tm != TEAM else [r for r in rows if "change" in r]
            if len(q) >= 3:
                alls.append(dict(team=tm, matches=len(q), change=round(float(np.mean([r["change"] for r in q])), 1)))
        alls.sort(key=lambda r: r["change"])
        result["teams"][kind] = alls
        print(pd.DataFrame(alls).to_string(index=False), "\n")
    result["match_spells"] = spells_of(a, args.match_id, TEAM)
    print(f"{TEAM} in match {args.match_id}:\n{pd.DataFrame(result['match_spells']).to_string(index=False)}")
    (OUT_DIR / "leading_teams_wc2018.json").write_text(json.dumps(result, ensure_ascii=False))
    chart(result)


def chart(r):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=BG, gridspec_kw=dict(width_ratios=[1, 1.25]))
    for ax in axs:
        ax.set_facecolor(BG)
        ax.tick_params(colors=INK, labelsize=11)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axhline(0, color=MUTE, lw=1)
    s = r["spells"]["defending"]
    x = np.arange(len(s))
    y = [q["metres"] for q in s]
    axs[0].bar(x, y, color=YELLOW, width=0.62)
    axs[0].errorbar(x, y, yerr=[[q["metres"] - q["low"] for q in s], [q["high"] - q["metres"] for q in s]], fmt="none", ecolor=INK, capsize=4)
    axs[0].set_xticks(x, [f"{a}-{b} min" if b < 99 else f"{a}+ min" for a, b in SINCE])
    axs[0].set_title(f"All teams: metres higher or deeper than when level\nby time since going ahead ({r['matches']} matches)", color=INK, fontsize=12, loc="left")
    m = [q for q in r["team"]["defending"] if "change" in q]
    x = np.arange(len(m))
    y = [q["change"] for q in m]
    axs[1].bar(x, y, color=BLUE, width=0.62)
    axs[1].errorbar(x, y, yerr=[[q["change"] - q["low"] for q in m], [q["high"] - q["change"] for q in m]], fmt="none", ecolor=INK, capsize=4)
    axs[1].set_xticks(x, [q["other"] for q in m])
    axs[1].set_title(f"{TEAM}, match by match: ahead compared with level", color=INK, fontsize=12, loc="left")
    fig.suptitle("Where teams defend once they lead, World Cup 2018 (StatsBomb open data)", color=INK, fontsize=15, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Average spot of defensive actions, metres from own goal. Lines: 95% bootstrap ranges.", color=MUTE, fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(OUT_DIR / "leading_teams_wc2018.png", dpi=130, facecolor=BG)


if __name__ == "__main__":
    main()
