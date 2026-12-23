"""
Step 14 - Find the TACTICAL moments of a match (not just the shots).

Run:  python 14_tactical_moments.py --match-id 8655
          --clock outputs/key_moments_fra_bel_clock.csv --name fra_bel

Script 09 picks the highlights (goals, saves, big chances). This one picks the
moments where a tactical decision shows on the pitch, straight from StatsBomb's
event data, and writes a short analysis for each:

  COUNTER      the team without the ball breaks into the space behind
  SET PIECE    the goal's routine (who delivered, who attacked the ball)
  LOW BLOCK    after scoring, the leading team sits deep and the other side passes
               in front of it (the longest such spell)
  SUBSTITUTION each change before the 90th minute, shown by a chance the substitute
               set up, or else the first proper attack (4+ passes) after it

Each moment is placed in your recording with the TV-clock readings from script
09, so script 08 --radar can track the clips and script 13 can draw them:

  python 08_broadcast_yolo.py videos/fra_bel_full.mov --moments outputs/tactical_moments_fra_bel.csv
         --radar --no-cards --name fra_bel_tactics

The analysis text may contain {line}, {box} and {space}: script 13 fills them in
live from the video (back-line height, players in the box, share of the space).
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from sb_data import load_events, load_lineups

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"


def load_script(fname, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


km = load_script("09_find_key_moments.py", "km")


def nick_of(match_id):
    lu = load_lineups(match_id)
    return {int(r.player_id): str(r.player).split()[-1].split("-")[0] for r in lu.itertuples()}


def roles_of(match_id):
    """player id -> (position at the end, how they went off), from the lineup."""
    lu = load_lineups(match_id)
    out = {}
    for r in lu.itertuples():
        if r.positions:
            last = r.positions[-1]
            why = str(last.get("end_reason") or "")
            out[int(r.player_id)] = (str(last["position"]).lower().replace("center", "centre"),
                                     "injured" if "Injury" in why else "")
    return out


def possessions(e):
    g = e.groupby("possession").agg(
        team=("possession_team.name", "first"), t0=("t", "min"), t1=("t", "max"),
        period=("period", "first"), pattern=("play_pattern.name", "first"),
        passes=("type.name", lambda s: int((s == "Pass").sum())),
        shots=("type.name", lambda s: int((s == "Shot").sum())),
        xg=("shot.statsbomb_xg", "sum"))
    return g


def spell(e, team, a, b):
    d = e[(e["t"] >= a) & (e["t"] < b) & (e["team.name"] == team)]
    p = d[d["type.name"] == "Pass"]
    cr = p[p["pass.cross"].fillna(False).astype(bool)]
    sh = d[d["type.name"] == "Shot"]
    return dict(crosses=len(cr), found=int(cr["pass.outcome.name"].isna().sum()),
                shots=len(sh), xg=float(sh["shot.statsbomb_xg"].sum()), passes=len(p))


def pick(match_id):
    e = load_events(match_id)
    e = e[e["period"] <= 2].copy()
    e["t"] = e["minute"] + e["second"] / 60
    nick = nick_of(match_id)
    teams = list(e["team.name"].dropna().unique())
    poss = possessions(e)
    shots = e[e["type.name"] == "Shot"]
    goals = shots[shots["shot.outcome.name"] == "Goal"].sort_values("t")
    out = []

    def add(kind, team, t_start, t_end, label_t, period, caption, analysis, shot=None):
        out.append(dict(kind=kind, team=team, t0=t_start, t1=t_end, t_label=label_t, period=int(period),
                        caption=caption, analysis=analysis,
                        xg=float(shot["shot.statsbomb_xg"]) if shot is not None else np.nan,
                        shot_t=float(shot["t"]) if shot is not None else np.nan))

    g = goals.iloc[0] if len(goals) else None
    leader = g["team.name"] if g is not None else None
    chaser = next((t for t in teams if t != leader), None)
    gt = float(g["t"]) if g is not None else 999.0

    # 1. counters by the team that ends up winning, before the goal (best one)
    pre = poss[(poss["pattern"] == "From Counter") & (poss["team"] == leader) & (poss["t0"] < gt)]
    if len(pre):
        c = pre.sort_values(["xg", "passes"], ascending=False).iloc[0]
        before = spell(e, chaser, 0, gt)
        add("counter", leader, c["t0"], c["t1"], c["t0"], c["period"],
            f"{leader.upper()} COUNTER-ATTACK",
            f"{chaser} had {before['passes']} passes before the goal, this is one of {len(pre)} {leader} counters StatsBomb tags  ·  "
            f"{chaser}'s back line {{line}}  ·  space on screen: {{space}}")

    # 2. the goal: set-piece routine
    if g is not None:
        kp = e[e["id"] == g.get("shot.key_pass_id")]
        how = ""
        if len(kp):
            k = kp.iloc[0]
            kind = str(k.get("pass.type.name") or "pass").lower()
            how = f"{nick.get(int(k['player.id']), '?')} {kind if kind != 'nan' else 'pass'}"
        add("set piece", leader, gt - 0.25, gt, gt, g["period"],
            f"THE GOAL: {how.upper()} -> {nick.get(int(g['player.id']), '?').upper()} "
            f"{str(g['shot.body_part.name']).upper()}",
            f"{how} into the box  ·  {{box}}  ·  {nick.get(int(g['player.id']), '?')} attacks the ball  ·  "
            f"xG {g['shot.statsbomb_xg']:.2f}", shot=g)

    # 3. low block: the chasing team's longest passing spell before the first change after the goal
    subs = e[e["type.name"] == "Substitution"].sort_values("t")
    first_sub = float(subs["t"].min()) if len(subs) else 999.0
    lb = poss[(poss["team"] == chaser) & (poss["t0"] > gt + 1) & (poss["t0"] < first_sub)]
    lb = lb[lb["pattern"] != "From Kick Off"]
    if len(lb):
        c = lb.sort_values("passes", ascending=False).iloc[0]
        sp = spell(e, chaser, gt, first_sub)
        add("low block", chaser, c["t0"], c["t1"], c["t0"], c["period"],
            f"{leader.upper()} PROTECT THE LEAD",
            f"{leader}'s back line {{line}}  ·  {chaser} pass in front of them  ·  "
            f"{chaser} xG from the goal to the first change: {sp['xg']:.2f}  ·  space: {{space}}")

    # 4. each change, shown by the first play that tells you what it did
    nicknames = nick
    roles = roles_of(match_id)
    used = set()
    for t, grp in subs.groupby((subs["t"].diff().fillna(99) > 3).cumsum()):
        team = grp["team.name"].iloc[0]
        if grp["t"].min() >= 90:                          # stoppage-time changes waste time, not tactics
            continue
        other = next(x for x in teams if x != team)
        t_in, t_last = float(grp["t"].min()), float(grp["t"].max())
        ons = " & ".join(nicknames.get(int(r["substitution.replacement.id"]), "?") for _, r in grp.iterrows())
        swaps = " · ".join(
            f"{nicknames.get(int(r['substitution.replacement.id']), '?')} "
            f"({roles.get(int(r['substitution.replacement.id']), ('?', ''))[0]}) for "
            f"{nicknames.get(int(r['player.id']), '?')} ({roles.get(int(r['player.id']), ('?', ''))[0]}"
            f"{', injured' if roles.get(int(r['player.id']), ('', ''))[1] else ''})"
            for _, r in grp.iterrows())
        offs = " & ".join(nicknames.get(int(r["player.id"]), "?") for _, r in grp.iterrows())
        nxt = subs[subs["t"] > t_last + 3]["t"]
        t_next = float(nxt.min()) if len(nxt) else float(e["t"].max())
        prev = subs[subs["t"] < t_in - 3]["t"]
        t_prev = max(float(prev.max()) if len(prev) else gt, gt)
        b, a = spell(e, team, t_prev, t_in), spell(e, team, t_last, max(t_next, t_last + 8))
        ob, oa = spell(e, other, t_prev, t_in), spell(e, other, t_last, max(t_next, t_last + 8))
        on_ids = [int(r["substitution.replacement.id"]) for _, r in grp.iterrows()]
        # the play to show: a shot set up by the substitute, else the team's (or the
        # opponent's) longest possession soon after the change
        shown = None
        assists = e[(e["player.id"].isin(on_ids)) & (e["type.name"] == "Pass") &
                    e["pass.shot_assist"].fillna(False).astype(bool)]
        if len(assists):
            sh = shots[shots["id"].isin(assists["pass.assisted_shot_id"])]
            if len(sh):
                s0 = sh.iloc[0]
                shown = ("sub", team, float(s0["t"]) - 0.25, float(s0["t"]), s0)
        if shown is None:
            side = team if team == chaser else other            # the team with the ball
            c = poss[(poss["team"] == side) & (poss["t0"] > t_last) & (poss["t0"] < t_last + 8)]
            c = c[~c.index.isin(used) & (c["passes"] >= 4)]
            if len(c):
                c0 = c.sort_values("t0").iloc[0]               # the first proper attack after it
                used.add(c0.name)
                shown = ("sub", side, float(c0["t0"]), float(c0["t1"]), None)
        if shown is None:
            continue
        kind, side, s_t0, s_t1, shot = shown
        minute = int(grp["minute"].iloc[0]) + 1
        if team == chaser:
            text = (f"{swaps}  ·  {team} crosses before {b['crosses']} "
                    f"({b['found']} found), after {a['crosses']} ({a['found']} found)  ·  xG before "
                    f"{b['xg']:.2f}, after {a['xg']:.2f}  ·  {{box}}")
        else:
            text = (f"{swaps}  ·  closing the game: {other} xG before "
                    f"{ob['xg']:.2f}, after {oa['xg']:.2f}  ·  {team} back line {{line}}")
        add(kind, side, s_t0, s_t1, s_t0, 2, f"{minute}' {team.upper()} CHANGE: {ons.upper()} ON, {offs.upper()} OFF",
            text, shot=shot)

    # 5. a late counter into the chasing team's high line
    late = poss[(poss["pattern"] == "From Counter") & (poss["team"] == leader) & (poss["t0"] > gt + 30)]
    if len(late):
        c = late.sort_values("t0").iloc[-1]
        sp = spell(e, chaser, gt, e["t"].max())
        add("counter", leader, c["t0"], c["t1"], c["t0"], c["period"],
            f"{leader.upper()} COUNTER LATE ON",
            f"{chaser} are chasing the game, {leader} win the ball and go  ·  "
            f"{chaser}'s back line {{line}}  ·  {chaser} xG after the goal: {sp['xg']:.2f}")
    return sorted(out, key=lambda m: m["t0"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match-id", type=int, default=8655)
    ap.add_argument("--clock", required=True, help="key_moments_<name>_clock.csv from script 09")
    ap.add_argument("--name", default="fra_bel")
    args = ap.parse_args()

    c = pd.read_csv(args.clock)
    readings = km.split_halves(list(zip(c["video_s"], c["clock_s"])))
    rows = []
    for m in pick(args.match_id):
        v0 = km.video_time(readings, m["period"], m["t0"] * 60)
        v1 = km.video_time(readings, m["period"], m["t1"] * 60)
        if v0 is None:
            print(f"  not in the video: {m['caption']}")
            continue
        v1 = v1 if v1 is not None else v0
        start = v0 - (6 if m["kind"] in ("set piece", "sub") and m["xg"] == m["xg"] else 3)
        dur = float(np.clip(v1 - start + 4, 14, 22))
        shot_v = km.video_time(readings, m["period"], m["shot_t"] * 60) if m["shot_t"] == m["shot_t"] else None
        mm, ss = int(m["t_label"]), int(round((m["t_label"] % 1) * 60))
        rows.append(dict(label=km.minute_label(m["period"], mm, ss), caption=m["caption"], team=m["team"],
                         kind=m["kind"], start_s=round(start, 1), duration_s=round(dur, 1),
                         event_video_s=round(shot_v if shot_v else v1, 1), xg=round(m["xg"], 3) if m["xg"] == m["xg"] else "",
                         period=m["period"], match_clock=f"{mm}:{ss:02d}",
                         shot_clock=(f"{int(m['shot_t'])}:{int(round((m['shot_t'] % 1) * 60)):02d}"
                                     if m["shot_t"] == m["shot_t"] else ""),
                         analysis=m["analysis"]))
    tab = pd.DataFrame(rows)
    out = OUT_DIR / f"tactical_moments_{args.name}.csv"
    tab.to_csv(out, index=False, encoding="utf-8-sig")
    print(tab[["label", "kind", "team", "caption", "start_s", "duration_s"]].to_string(index=False))
    print(f"\nSaved {out.name}: {len(tab)} moments, {tab['duration_s'].sum() / 60:.1f} min of footage")


if __name__ == "__main__":
    main()
