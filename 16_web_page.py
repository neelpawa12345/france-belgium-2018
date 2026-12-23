"""
Step 16 - Build the interactive web page (web/index.html + web/data.js).

Run (after scripts 14, 08 --radar on the tactical moments, 15, 17, 18 and 20-22):
  python 16_web_page.py --tracks outputs/broadcast_fra_bel_tactics_tracks.csv
         --summary outputs/broadcast_fra_bel_tactics_summary.json
         --moments outputs/tactical_moments_fra_bel.csv
         --clock outputs/key_moments_fra_bel_clock.csv
         --video videos/fra_bel_full.mov        (optional: adds the real clips)

Then double-click web/index.html: no server needed.

Every timing shows the same seconds in step with each other: the view from the TV
camera, the board from above and the ball's speed, with both formations underneath.
The camera view comes in two versions:

  COMPUTER VIEW   redrawn from the data alone: YOLO's boxes with the players' names, the ball, and the pitch
                  lines put back where the camera saw them. No TV picture, so this is
                  the one you can put online.
  TV FOOTAGE      the real clip with the same drawings on top. Only with --video, and
                  only in web/clips on your computer: match footage is copyrighted.

To put the page online, upload index.html and data.js ONLY, never the clips folder.
"""

import argparse
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
L, W = 105.0, 68.0
VIDEO_FPS, STEP = 25, 3          # the tracks have 25 frames a second; the page keeps every third
                                # and glides between them (the ball keeps all 25)


def load_script(fname, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s11 = load_script("11_video_formations.py", "s11")
t14 = load_script("14_tactical_moments.py", "t14")
s13 = load_script("13_space_control_video.py", "s13")
b17 = s13.b17
MATCH = s13.MATCH


def space_share(att, dfd, step=1.5, reach=18.0):
    """Share of the grass near the players on screen that the attacking team is closer to."""
    if not len(att) and not len(dfd):
        return None
    xs, ys = np.meshgrid(np.arange(step / 2, L, step), np.arange(step / 2, W, step))
    def near(p):
        if not len(p):
            return np.full(xs.shape, 1e9)
        return np.min(np.hypot(xs[..., None] - p[:, 0], ys[..., None] - p[:, 1]), axis=2)
    da, dd = near(att), near(dfd)
    ok = np.minimum(da, dd) < reach
    return round(float((da < dd)[ok].mean()), 3) if ok.any() else None



def substitutions(match_id):
    e = load_events_90(match_id)
    nick, roles = t14.nick_of(match_id), t14.roles_of(match_id)
    goals = e[(e["type.name"] == "Shot") & (e["shot.outcome.name"] == "Goal")].sort_values("t")
    gt = float(goals["t"].iloc[0]) if len(goals) else 0.0
    leader = goals["team.name"].iloc[0] if len(goals) else None
    subs = e[(e["type.name"] == "Substitution") & (e["t"] < 90)].sort_values("t")
    groups = list(subs.groupby((subs["t"].diff().fillna(99) > 3).cumsum()))
    marks = sorted([gt] + [float(g["t"].min()) for _, g in groups])
    end = float(e["t"].max())
    out = []
    for _, g in groups:
        team = g["team.name"].iloc[0]
        other = MATCH["away"] if team == MATCH["home"] else MATCH["home"]
        t0, t1 = float(g["t"].min()), float(g["t"].max())
        prev = max([m for m in marks if m < t0 - 0.5], default=gt)
        nxt = min([m for m in marks if m > t1 + 0.5], default=end)
        b = t14.spell(e, team if team != leader else other, prev, t0)
        a = t14.spell(e, team if team != leader else other, t1, max(nxt, t1 + 8))
        role = lambda pid: roles.get(int(pid), ("?", ""))
        out.append(dict(
            minute=int(g["minute"].iloc[0]) + 1, team=team,
            on=" & ".join(nick.get(int(r["substitution.replacement.id"]), "?") for _, r in g.iterrows()),
            off=" & ".join(nick.get(int(r["player.id"]), "?") for _, r in g.iterrows()),
            roles=" · ".join(f"{nick.get(int(r['substitution.replacement.id']), '?')} ({role(r['substitution.replacement.id'])[0]}) "
                             f"for {nick.get(int(r['player.id']), '?')} ({role(r['player.id'])[0]}"
                             f"{', injured' if role(r['player.id'])[1] else ''})" for _, r in g.iterrows()),
            metric=(f"{team} crosses (found) / xG" if team != leader else f"{other} xG"),
            before=(f"{b['crosses']} ({b['found']}) / {b['xg']:.2f}" if team != leader else f"{b['xg']:.2f}"),
            after=(f"{a['crosses']} ({a['found']}) / {a['xg']:.2f}" if team != leader else f"{a['xg']:.2f}")))
    return out


def shapes_at(match_id, t, period, half_width=8.0, min_touches=3):
    """Both teams' formation around minute t, from StatsBomb: the formation listed at
    that time, and each player's average position on the ball in the 8 minutes either
    side (never mixing play from before and after the first goal). Only players who
    were on the pitch at minute t are shown."""
    e = load_events_90(match_id)
    goal = float(e[(e["type.name"] == "Shot") & (e["shot.outcome.name"] == "Goal")]["t"].min())
    a, b = t - half_width, t + half_width
    if t <= goal + 0.1:
        b = min(b, goal)
        a = min(a, b - 12)
    else:
        a = max(a, goal)
    end = float(e["t"].max())
    lu = {int(r.player_id): r for r in s13.load_lineups(match_id).itertuples()}
    on = e[e["type.name"].isin(["Pass", "Ball Receipt*", "Carry", "Shot", "Dribble"]) & e["location"].notna()]
    on = on[on["t"].between(a, b)]
    if period == 1:                                   # 45'-47' exists in both halves
        on = on[on["period"] == 1]
    out = dict(window=[max(0, round(a)), round(min(b, end))], teams={})
    for tm in (MATCH["home"], MATCH["away"]):
        listed = e[(e["team.name"] == tm) & e["type.name"].isin(["Starting XI", "Tactical Shift"]) & (e["t"] <= t)]
        off = set(e[(e["type.name"] == "Substitution") & (e["t"] <= t)]["player.id"].astype(int))
        later = set(e[(e["type.name"] == "Substitution") & (e["t"] > t)]["substitution.replacement.id"].astype(int))
        players = []
        for pid, g in on[on["team.name"] == tm].groupby("player.id"):
            r = lu[int(pid)]
            if int(pid) in off | later or len(g) < min_touches or any(p["position"] == "Goalkeeper" for p in r.positions):
                continue
            x, y = np.mean([l[:2] for l in g["location"]], axis=0)
            nm = str(r.player)
            players.append(dict(name=" ".join(nm.split()[-2:]) if " De " in nm else nm.split()[-1],
                                x=round(x * L / 120, 1), y=round(y * W / 80, 1), n=len(g)))
        out["teams"][tm] = dict(listed="-".join(str(int(listed["tactics.formation"].iloc[-1]))), players=players,
                                height=round(float(np.mean([p["x"] for p in players])), 1))
    return out


def load_events_90(match_id):
    from sb_data import load_events
    e = load_events(match_id)
    e = e[e["period"] <= 2].copy()
    e["t"] = e["minute"] + e["second"] / 60
    return e


def cut_clip(video, sm, crop, n):
    """The real footage of one moment, cropped exactly as script 08 saw it."""
    (WEB / "clips").mkdir(parents=True, exist_ok=True)
    x, y, w, h = crop[0], crop[1], crop[2], crop[3]
    info = s13.b08.probe(Path(video).expanduser())
    subprocess.run([s13.b08.FFMPEG, "-loglevel", "error", "-y", "-ss", str(sm["start_s"]), "-i", str(Path(video).expanduser()),
                    "-t", str(sm["duration_s"]), "-an", "-vf",
                    f"scale={info['w']}:{info['h']},crop={w}:{h}:{x}:{y},fps={VIDEO_FPS},scale=1280:-2",
                    "-c:v", "libx264", "-crf", "24", "-preset", "fast", "-g", "12", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(WEB / "clips" / f"{n}.mp4")], check=True, stdin=subprocess.DEVNULL)
    (WEB / "clips" / "clips.js").write_text("window.CLIPS = true;\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--moments", required=True)
    ap.add_argument("--clock", required=True)
    ap.add_argument("--match-id", type=int, default=8655)
    ap.add_argument("--name", default="fra_bel")
    ap.add_argument("--names", default=None, help="who is in each box (default: outputs/player_names_<match>.csv)")
    ap.add_argument("--video", default=None, help="the recording: also cut the real clips into web/clips")
    args = ap.parse_args()

    home, away = MATCH["home"], MATCH["away"]
    code = {home: 0, away: 1}
    tr = pd.read_csv(args.tracks)
    tr["minute"], tr["period"] = s11.match_clock(tr["video_time_s"], args.clock)
    summ = json.loads(Path(args.summary).read_text())
    tr = s13.add_names(tr, summ["moments"], args.names or s13.names_file(args.tracks), args.match_id)
    left_of = {p: s11.team_defending_left(g[g["team"].isin([home, away])], [home, away])[0]
               for p, g in tr.dropna(subset=["pitch_x"]).groupby("period")}
    by_t = {round(t, 3): g for t, g in tr.groupby("video_time_s")}
    cw, ch = summ["crop"][2], summ["crop"][3]
    ow = min(1920, cw) // 2 * 2
    shape = (int(round(ch * ow / cw / 2)) * 2, ow)          # the video frame the pixels refer to
    mom = pd.read_csv(args.moments, encoding="utf-8-sig")
    mom["moment"] = mom["label"] + " " + mom["caption"]
    shots = s13.shooter_names(args.match_id, mom)
    balls = b17.live_speed(args.tracks.replace("_tracks.csv", "_ball.csv"), b17.air_times(args.match_id, args.clock))

    moments = []
    for sm in summ["moments"]:
        row = mom[mom["moment"] == sm["moment"]]
        if row.empty:
            continue
        r = row.iloc[0]
        att = r["team"]
        dfd = away if att == home else home
        frames, ball, flips = [], [], set()
        n = int(round(sm["duration_s"] * VIDEO_FPS))
        for k in range(n):
            vt = round(sm["start_s"] + k / VIDEO_FPS, 3)
            q = balls.get(vt)
            if q:
                on = q["px"] == q["px"]
                ball.append([k, round(q["x"]), round(q["y"]), round(q["px"], 1) if on else None,
                             round(q["py"], 1) if on else None, None if q["kmh"] is None else round(q["kmh"]), int(q["air"])])
            if k % STEP:
                continue
            g = by_t.get(vt)
            if g is None or g.empty:
                frames.append(None)
                continue
            period = int(g["period"].iloc[0])
            flips.add(left_of.get(period) != att)
            H = s13.t12.view_homography(g)
            rows = []
            for r2 in g.itertuples():
                on = r2.pitch_x == r2.pitch_x
                rows.append([int(r2.track_id), code.get(r2.team, 2), int(r2.x1), int(r2.y1), int(r2.x2), int(r2.y2),
                             round(r2.pitch_x, 1) if on else None, round(r2.pitch_y, 1) if on else None,
                             r2.name])
            m = g.dropna(subset=["pitch_x"])
            own = 0.0 if left_of.get(period) == dfd else L
            towards = lambda t: np.c_[np.abs(m["pitch_x"] - own), m["pitch_y"]][(m["team"] == t).to_numpy()]
            A, D = towards(att), towards(dfd)
            box = lambda q: int(((q[:, 0] <= 16.5) & (np.abs(q[:, 1] - W / 2) <= 20.16)).sum())
            line = None
            if len(D) and s13.t12.line_in_shot(H, shape, abs(own - D[:, 0].min()), own):
                line = round(float(D[:, 0].min()), 1)
            frames.append(dict(s=int(g["shot"].iloc[0]), p=rows, l=[line, box(A), box(D), space_share(A, D)],
                               h=None if H is None else [float(f"{v:.6g}") for v in (H / H[2, 2]).ravel()]))
        flip = flips.pop() if len(flips) == 1 else False    # True: the attack goes right to left on screen
        shot = None
        name_loc = shots.get(r["event_video_s"])
        if name_loc:
            sx, sy = name_loc[1]
            shot = dict(x=round(sx, 1), y=round(sy, 1), t=round(float(r["event_video_s"] - sm["start_s"]), 2),
                        name=name_loc[0])
        mm, ss = map(int, str(r["shot_clock"] if isinstance(r["shot_clock"], str) else r["match_clock"]).split(":"))
        moments.append(dict(shapes=shapes_at(args.match_id, mm + ss / 60, int(r["period"])), label=r["label"], caption=r["caption"], team=att, analysis=r["analysis"],
                            dur=n / VIDEO_FPS, flip=bool(flip), frames=frames, ball=ball, shot=shot))
        if args.video:
            cut_clip(args.video, sm, summ["crop"], len(moments) - 1)

    sheet = s13.stat_sheet(args.match_id)
    stats = [dict(label=k, home=str(sheet[0][k]), away=str(sheet[1][k])) for k in sheet[0]]
    momentum = json.loads((ROOT / "outputs" / f"momentum_{args.match_id}.json").read_text())
    load = lambda f: json.loads((ROOT / "outputs" / f).read_text())
    extra = {}                                              # scripts 20-22: the page skips a section with no data
    for key, f in (("leading", "leading_teams_wc2018.json"), ("box", f"into_the_box_{args.match_id}.json"),
                   ("speeds", f"player_speeds_{args.name}.json")):
        extra[key] = load(f) if (ROOT / "outputs" / f).exists() else None
    data = dict(size=[shape[1], shape[0]], step=STEP / VIDEO_FPS, formations=load(f"formations_{args.match_id}.json"), ball=load(f"ball_speed_{args.name}.json"), home=home, away=away, home_short=MATCH["home_short"], away_short=MATCH["away_short"],
                moments=moments, momentum=momentum, stats=stats, subs=substitutions(args.match_id), **extra)
    WEB.mkdir(exist_ok=True)
    out = WEB / "data.js"
    out.write_text("window.DATA=" + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n")
    print(f"Saved web/data.js: {len(moments)} moments, {sum(f is not None for m in moments for f in m['frames'])} "
          f"tracked frames, {sum(len(m['ball']) for m in moments)} ball positions ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
