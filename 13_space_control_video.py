"""
Step 13 - Space control: who owns the grass, painted onto the TV picture.

Run (after script 14 has picked the tactical moments and script 08 --radar has
tracked them; it also works with script 09's key moments):
  python 13_space_control_video.py videos/fra_bel_full.mov
         --radar-summary outputs/broadcast_fra_bel_tactics_summary.json
         --tracks outputs/broadcast_fra_bel_tactics_tracks.csv
         --moments outputs/tactical_moments_fra_bel.csv
         --clock outputs/key_moments_fra_bel_clock.csv --match-id 8655
         --name fra_bel_space

The trick: for every player in every frame, script 08 saved two positions - where
they stand in the TV picture (pixels) and where they stand on the pitch (metres).
Four or more such pairs are enough to rebuild the camera's view of the pitch for
that frame (a homography, see pitch_map.py), so anything measured in metres can
be painted onto the real grass at the right angle:

  SPACE CONTROL     every patch of grass tinted in the colour of the team whose
                    nearest player is closer to it (a "Voronoi" map), with white
                    borders where the territories meet. Only grass within 18 m of a
                    player on screen is painted - nothing is invented off screen.
  LAST DEFENDER     a VAR-style line across the full width of the pitch through
                    the deepest defender - only when the camera can see the grass
                    behind him, so a deeper defender can't be hiding out of shot.
  SHOT CONE + xG    in the last second before each shot: the lane from StatsBomb's
                    shot spot to the posts lit up, the xG, and how many defenders
                    stand in it. The player on the spot is named as the shooter.
  STAT SHEET        the full-match numbers from StatsBomb's event data. Other
                    stats sites agree on shots and corners but differ a little
                    on shots on target, passes and possession.
  ANALYSIS          a panel on screen with what is happening tactically in each
                    moment (script 14's text), with live numbers from the video:
                    the back line's distance from goal, players in the box and
                    the share of the space.
  BALL SPEED        where YOLO sees the ball, its trail over the last second and its
                    speed in km/h, plus the fastest speed so far in the clip. The
                    speed is hidden when the ball is in the air (see script 17).
  YOLO BOXES        every player the detector found, with the player's name. YOLO only
                    knows "a person", so the names come from a list made by reading the
                    shirt numbers in close-up crops of every box
                    (outputs/player_names_<match>.csv). A box nobody could name for
                    certain has no label.

Like script 12 it re-uses the saved positions, so no detection runs. The output
stays on your computer (git-ignored).
"""

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import pitch_map as pm
from sb_data import load_events, load_lineups

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
SPACE_RANGE = 18.0           # only paint grass within this many metres of a player on screen
GOAL_HALF = 3.66             # half the goal width (m)


def load_script(fname, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t12 = load_script("12_tactical_video.py", "t12")
b17 = load_script("17_ball_speed.py", "b17")
b08, s11 = t12.b08, t12.s11
MATCH = b08.MATCH
L, W = pm.L, pm.W
colour_of, short, pill = t12.colour_of, t12.short, t12.pill


# ---------------------------------------------------------------------------
# Names we can be sure of: shooters and goalkeepers (StatsBomb)
# ---------------------------------------------------------------------------
def shooter_names(match_id, moments):
    """For each moment with a shot: the shooter's name and where StatsBomb says the
    shot was taken (metres, attacking to the right)."""
    ev = load_events(match_id)
    shots = ev[ev["type.name"] == "Shot"]
    nick = nicknames(match_id)
    out = {}
    for m in moments.itertuples():
        clock = getattr(m, "shot_clock", None)
        clock = clock if isinstance(clock, str) and ":" in clock else m.match_clock
        mm, ss = map(int, str(clock).split(":"))
        sh = shots[(shots["period"] == m.period) & (shots["minute"] == mm) & ((shots["second"] - ss).abs() <= 1)]
        if len(sh):
            r = sh.iloc[0]
            x, y = r["location"][:2]
            out[m.event_video_s] = (nick.get(int(r["player.id"]), "?"), (x * L / 120, y * W / 80))
    return out


def nicknames(match_id):
    lu = load_lineups(match_id)
    return {int(r.player_id): str(r.player).split()[-1].split("-")[0].upper() for r in lu.itertuples()}


def events_90(match_id):
    e = load_events(match_id)
    e = e[e["period"] <= 2].copy()
    e["t"] = e["minute"] + e["second"] / 60
    return e


def stat_sheet(match_id):
    """Full-match team numbers from the event data, like an official stat sheet."""
    e = events_90(match_id)
    poss = e.groupby("possession_team.name")["duration"].sum()
    rows = []
    for tm in (MATCH["home"], MATCH["away"]):
        x = e[e["team.name"] == tm]
        p, sh = x[x["type.name"] == "Pass"], x[x["type.name"] == "Shot"]
        rows.append({"possession": f"{100 * poss.get(tm, 0) / poss.sum():.0f}%",
                     "shots": len(sh),
                     "on target": int(sh["shot.outcome.name"].isin(["Goal", "Saved", "Saved To Post"]).sum()),
                     "expected goals (xG)": f"{sh['shot.statsbomb_xg'].sum():.2f}",
                     "passes": len(p), "pass accuracy": f"{100 * p['pass.outcome.name'].isna().mean():.0f}%",
                     "crosses": int(p["pass.cross"].fillna(False).astype(bool).sum()),
                     "corners": int((p["pass.type.name"] == "Corner").sum()),
                     "fouls": int((x["type.name"] == "Foul Committed").sum())})
    return rows


def table_card(ow, oh, title, subtitle, header, rows, footer, accent=True):
    """A full-screen card with a small table (BGR)."""
    from PIL import Image, ImageDraw
    s = ow / 1920.0
    base = b08.card(ow, oh, [(title, 64, (255, 255, 255), "DIN Condensed Bold.ttf", 0),
                             (subtitle, 28, (190, 198, 215), "Avenir Next.ttc", 0)], accent=accent, top=0.10)
    img = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    f_head = b08.load_font(int(28 * s))
    f_row = b08.load_font(int(27 * s), ("Avenir Next.ttc",), index=0)
    xs = [int(ow * 0.12)] + [int(ow * x) for x in np.linspace(0.56, 0.80, len(header))]
    y = int(oh * 0.30)
    for x, (txt, col) in zip(xs[1:], header):
        d.text((x, y), txt, font=f_head, fill=col, anchor="mm")
    y += int(50 * s)
    for label, vals, hi in rows:
        d.text((xs[0], y), label, font=f_row, fill=(200, 205, 215), anchor="lm")
        for i, (x, v) in enumerate(zip(xs[1:], vals)):
            d.text((x, y), str(v), font=f_row, fill=(255, 225, 77) if i in hi else (235, 235, 240), anchor="mm")
        y += int(46 * s)
    if footer:
        d.text((ow // 2, int(oh * 0.86)), footer, font=b08.load_font(int(26 * s), ("Avenir Next.ttc",), index=0),
               fill=(255, 225, 77), anchor="mm")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def stat_card(ow, oh, sheet):
    home, away = MATCH["home"], MATCH["away"]
    rows = [(k, [sheet[0][k], sheet[1][k]], []) for k in sheet[0]]
    return table_card(ow, oh, "THE STAT SHEET", "full match  ·  StatsBomb event data",
                      [(home.upper(), colour_of(home, "rgb")), (away.upper(), colour_of(away, "rgb"))],
                      rows, MATCH["result"])


def analysis_panel(label, title, text, colour, width, s):
    """Lower-third panel: minute + headline, then the analysis split into lines."""
    from PIL import Image, ImageDraw
    f_title = b08.load_font(int(30 * s))
    f_text = b08.load_font(int(22 * s), ("Avenir Next.ttc",), index=0)
    pad = int(16 * s)
    lines, cur = [], ""
    for part in [x.strip() for x in str(text).split("·") if x.strip()]:
        trial = f"{cur}  ·  {part}" if cur else part
        if f_text.getlength(trial) > width - 2 * pad and cur:
            lines.append(cur)
            cur = part
        else:
            cur = trial
    if cur:
        lines.append(cur)
    lh = int(30 * s)
    h = pad * 2 + int(40 * s) + lh * len(lines)
    img = Image.new("RGBA", (width, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, width - 1, h - 1], radius=int(12 * s), fill=(10, 14, 26, 222))
    d.rectangle([0, int(10 * s), int(6 * s), h - int(10 * s)], fill=colour)
    tag_w = int(f_title.getlength(label)) + 2 * pad
    d.rounded_rectangle([pad, pad, pad + tag_w, pad + int(36 * s)], radius=int(8 * s), fill=colour)
    d.text((pad + tag_w // 2, pad + int(18 * s)), label, font=f_title, fill=(255, 255, 255), anchor="mm")
    d.text((pad * 2 + tag_w, pad + int(18 * s)), title, font=f_title, fill=(255, 255, 255), anchor="lm")
    y = pad + int(40 * s) + lh // 2
    for ln in lines:
        d.text((pad + int(4 * s), y), ln, font=f_text, fill=(225, 230, 240), anchor="lm")
        y += lh
    return img


# ---------------------------------------------------------------------------
# Rebuilding the camera view for one frame
# ---------------------------------------------------------------------------
def frame_homography(rows):
    """pitch metres -> image pixels, from the players' (feet pixel, pitch metre) pairs."""
    if len(rows) < 5:
        return None
    src = rows[["pitch_x", "pitch_y"]].to_numpy(np.float32)
    dst = t12.feet(rows)
    if cv2.contourArea(cv2.convexHull(src)) < 60:       # players almost in a line: unreliable
        return None
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        return None
    err = np.linalg.norm(cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2) - dst, axis=1)
    return H if np.median(err) < 3.0 else None


def image_to_pitch(H, shape, step):
    """Pitch metres for a grid of image pixels (every `step` pixels)."""
    h, w = shape
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
    pts = np.c_[xs.ravel(), ys.ravel(), np.ones(xs.size)].T
    q = np.linalg.inv(H) @ pts
    ok = q[2] > 1e-9
    q = q[:2] / np.where(ok, q[2], 1)
    return q[0].reshape(xs.shape), q[1].reshape(xs.shape), ok.reshape(xs.shape)


def paint_space(frame, H, att_xy, dfd_xy, att_col, dfd_col, boxes, step=4):
    """Tint the grass by which team is closer. Returns the attacking team's share."""
    h, w = frame.shape[:2]
    px, py, ok = image_to_pitch(H, (h, w), step)
    inside = ok & (px >= 0) & (px <= L) & (py >= 0) & (py <= W)

    def nearest(xy):
        if not len(xy):
            return np.full(px.shape, 99.0)
        d = np.hypot(px[..., None] - xy[:, 0], py[..., None] - xy[:, 1])
        return np.minimum(d.min(axis=2), 99.0)
    da, dd = nearest(att_xy), nearest(dfd_xy)
    valid_small = inside & (np.minimum(da, dd) < SPACE_RANGE)
    if not valid_small.any():
        return None
    share = float((da < dd)[valid_small].mean())
    up = lambda a: cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    diff = up(np.clip(dd - da, -10, 10))               # > 0: the attacking team is closer
    V = (up(valid_small) > 0.5).astype(np.uint8)
    A = (diff > 0).astype(np.uint8)
    for x1, y1, x2, y2 in boxes:                       # don't tint the players themselves
        V[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = 0
    # OpenCV's own blending: about ten times quicker than picking pixels with numpy
    tint = cv2.merge([cv2.LUT(A, np.array([d, a] + [0] * 254, np.uint8)) for a, d in zip(att_col, dfd_col)])
    alpha = 0.26
    cv2.copyTo(cv2.addWeighted(frame, 1 - alpha, tint, alpha, 0), V, frame)
    edge = cv2.morphologyEx(A, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) & V      # thin territory borders
    cv2.copyTo(cv2.addWeighted(frame, 0.3, np.full_like(frame, 255), 0.7, 0), edge, frame)
    return share


def draw_pitch_line(frame, H, p, q, colour, thick):
    a = cv2.perspectiveTransform(np.float32([p, q]).reshape(-1, 1, 2), H).reshape(-1, 2)
    if not np.all(np.isfinite(a)) or np.abs(a).max() > 20000:
        return None
    ok, a0, a1 = cv2.clipLine((0, 0, frame.shape[1], frame.shape[0]), tuple(a[0].astype(int)), tuple(a[1].astype(int)))
    if ok:
        cv2.line(frame, a0, a1, colour, thick, cv2.LINE_AA)
        return a0, a1
    return None


def shot_cone(frame, H, ball, goal_x, colour):
    tri = np.float32([ball, (goal_x, W / 2 - GOAL_HALF), (goal_x, W / 2 + GOAL_HALF)])
    img = cv2.perspectiveTransform(tri.reshape(-1, 1, 2), H).reshape(-1, 2)
    if not np.all(np.isfinite(img)) or np.abs(img).max() > 20000:
        return
    over = frame.copy()
    cv2.fillPoly(over, [img.astype(np.int32)], colour)
    cv2.addWeighted(over, 0.35, frame, 0.65, 0, frame)
    cv2.polylines(frame, [img.astype(np.int32)], True, (255, 255, 255), 2, cv2.LINE_AA)


def in_triangle(p, a, b, c):
    v0, v1, v2 = c - a, b - a, p - a
    den = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(den) < 1e-9:
        return False
    u = (v2[0] * v1[1] - v1[0] * v2[1]) / den
    v = (v0[0] * v2[1] - v2[0] * v0[1]) / den
    return u >= 0 and v >= 0 and u + v <= 1


def draw_ball(frame, H, ball, vt, fps, s):
    """Ring round the ball, its trail on the grass and its speed. Returns the speed."""
    b = ball.get(vt)
    if H is not None:                                  # the last second, re-projected so it stays on the grass
        past = [ball.get(round(vt - k / fps, 3)) for k in range(int(fps), -1, -1)]
        pts = np.float32([[q["px"], q["py"]] for q in past if q and q["px"] == q["px"]])
        if len(pts) >= 2:
            img = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
            for n in range(1, len(img)):
                if np.all(np.abs(img[n - 1:n + 1]) < 5000) and np.hypot(*(img[n] - img[n - 1])) < 160 * s:
                    cv2.line(frame, tuple(int(v) for v in img[n - 1]), tuple(int(v) for v in img[n]), (77, 225, 255),
                             max(1, int(5 * s * n / len(img)) + 1), cv2.LINE_AA)
    if b is None:
        return None
    x, y = int(b["x"]), int(b["y"])
    cv2.circle(frame, (x, y), int(15 * s), (77, 225, 255), max(2, int(3 * s)), cv2.LINE_AA)
    if b["kmh"] is not None:
        tag = pill(f"{b['kmh']:.0f} km/h", (255, 225, 77), int(24 * s), fg=(20, 20, 20))
        b08.paste_rgba(frame, tag, int(np.clip(x + 20 * s, 0, frame.shape[1] - tag.width)),
                       int(np.clip(y - 50 * s, 0, frame.shape[0] - tag.height)))
    return b["kmh"]


def names_file(tracks_csv):
    """broadcast_fra_bel_tactics_tracks.csv -> outputs/player_names_fra_bel.csv"""
    match = Path(tracks_csv).stem.replace("broadcast_", "").replace("_tracks", "").replace("_tactics", "")
    return OUT_DIR / f"player_names_{match}.csv"


def add_names(tracks, moments, names_csv, match_id):
    """Put a player's name on every box, from the list read off the shirt numbers.

    The tracker sometimes slides from one player to another, so each name in the list has
    a start and end time (seconds into the moment). Where the name shows that the kit
    colour was misjudged, the team is corrected too; the referees, coaches and the
    goalkeepers count as "other", as everywhere else in this project. Without a list for
    this match the boxes simply have no names."""
    tracks = tracks.copy()
    tracks["name"] = ""
    if not Path(names_csv).exists():
        print(f"No {names_csv}: boxes will have no names.")
        return tracks
    names = pd.read_csv(names_csv, encoding="utf-8-sig", keep_default_na=False)
    team_of = {}
    for r in load_lineups(match_id).itertuples():
        full = str(r.player)
        keeper = any(p["position"] == "Goalkeeper" for p in r.positions)
        team_of[" ".join(full.split()[-2:]) if " De " in full else full.split()[-1]] = "other" if keeper else r.team
    # two Dembélés: only Belgium's played
    team_of["Dembélé"] = MATCH["away"]
    for m in moments:
        start, end = m["start_s"] - 0.001, m["start_s"] + m["duration_s"]
        here = tracks["video_time_s"].between(start, end)
        for n in names[names["timing"] == m["moment"].split(" ")[0]].itertuples():
            k = (here & tracks["team"].eq(n.team_seen) & tracks["track_id"].eq(n.track_id)
                 & (tracks["video_time_s"] - m["start_s"]).between(n.from_s - 0.005, n.to_s + 0.005))
            tracks.loc[k, "name"] = n.player
    known = tracks["name"].ne("")
    tracks.loc[known, "team"] = tracks.loc[known, "name"].map(team_of).fillna("other")
    tracks.loc[tracks["name"] == "-", "name"] = ""              # "-": not a player (a ball boy, an official)
    # one player, one label: while two boxes briefly overlap, the surer one keeps the name
    order = tracks[tracks["name"].ne("") & ~tracks["name"].isin(["Referee", "Assistant", "Coach"])]
    order = order.sort_values("confidence", ascending=False)
    tracks.loc[order.index[order.duplicated(["video_time_s", "name"])], "name"] = ""
    return tracks


def yolo_box(frame, r, colour, label, s):
    """Corner-bracket box like a detection read-out, with a label tag above."""
    x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
    k = max(6, int(0.25 * (x2 - x1)))
    t = max(2, int(2 * s))
    for (ax, ay), (dx, dy) in (((x1, y1), (1, 1)), ((x2, y1), (-1, 1)), ((x1, y2), (1, -1)), ((x2, y2), (-1, -1))):
        cv2.line(frame, (ax, ay), (ax + dx * k, ay), colour, t, cv2.LINE_AA)
        cv2.line(frame, (ax, ay), (ax, ay + dy * k), colour, t, cv2.LINE_AA)
    if not label:
        return
    tag = pill(label, colour[::-1], int(17 * s))
    b08.paste_rgba(frame, tag, int(np.clip((x1 + x2) / 2 - tag.width / 2, 0, frame.shape[1] - tag.width)),
                   max(0, y1 - tag.height - 3))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--radar-summary", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--moments", required=True)
    ap.add_argument("--clock", required=True)
    ap.add_argument("--match-id", type=int, default=8655)
    ap.add_argument("--name", default="space")
    ap.add_argument("--names", default=None, help="who is in each box (default: outputs/player_names_<match>.csv)")
    ap.add_argument("--only", type=int, default=None, help="just this moment (1 = first)")
    args = ap.parse_args()

    summ = json.loads(Path(args.radar_summary).read_text())
    fps, crop = float(summ["fps"]), tuple(summ["crop"])
    video = Path(args.video).expanduser().resolve()
    info = b08.probe(video)
    ow = min(1920, crop[2]) // 2 * 2
    oh = int(round(crop[3] * ow / crop[2] / 2)) * 2
    s = ow / 1920.0

    tracks = pd.read_csv(args.tracks)
    tracks["minute"], tracks["period"] = s11.match_clock(tracks["video_time_s"], args.clock)
    tracks = add_names(tracks, summ["moments"], args.names or names_file(args.tracks), args.match_id)
    mapped = tracks.dropna(subset=["pitch_x", "pitch_y"])
    teams = [MATCH["home"], MATCH["away"]]
    left_of = {p: s11.team_defending_left(g[g["team"].isin(teams)], teams)[0]
               for p, g in mapped.groupby("period")}
    by_time = {round(t, 3): g for t, g in tracks.groupby("video_time_s")}
    moments = pd.read_csv(args.moments, encoding="utf-8-sig")
    moments["moment"] = moments["label"] + " " + moments["caption"]
    shooters = shooter_names(args.match_id, moments)

    ball = b17.live_speed(args.tracks.replace("_tracks.csv", "_ball.csv"), b17.air_times(args.match_id, args.clock))

    segs = []
    for m in summ["moments"]:
        row = moments[moments["moment"] == m["moment"]]
        if row.empty:
            continue
        r = row.iloc[0]
        xg = pd.to_numeric(r.get("xg"), errors="coerce")
        segs.append(dict(start=m["start_s"], dur=m["duration_s"], label=r["label"], caption=r["caption"],
                         team=r["team"], event=float(r["event_video_s"]), xg=float(xg),
                         analysis=r.get("analysis") if isinstance(r.get("analysis"), str) else r["caption"]))
    if args.only:
        segs = [segs[args.only - 1]]

    out_mp4 = OUT_DIR / f"broadcast_{args.name}.mp4"
    writer = b08.FrameWriter(out_mp4, ow, oh, fps)
    b08.write_card(writer, b08.card(ow, oh, [
        (MATCH["subtitle"], 30, (170, 185, 215), "Avenir Next.ttc", 2),
        (MATCH["title"], 120, (255, 255, 255), "DIN Condensed Bold.ttf", 0),
        ("THE TACTICAL MOMENTS  ·  WHO OWNS THE SPACE?", 40, (235, 235, 240), "DIN Condensed Bold.ttf", 0),
        ("space control painted on the grass  ·  VAR-style last-defender line  ·  shot cones with xG  ·  "
         "YOLO players and ball speed", 26, (150, 160, 185), "Avenir Next.ttc", 5)]), 3.0, fps)

    b08.write_card(writer, stat_card(ow, oh, stat_sheet(args.match_id)), 6.0, fps)
    results = []
    n = 0
    for gi, g in enumerate(segs):
        att = g["team"]
        dfd = teams[1] if att == teams[0] else teams[0]
        acol, dcol = colour_of(att), colour_of(dfd)
        live = {"line": "-", "box": "-", "space": "-"}     # held between mapped frames
        shares = []
        top_speed = 0.0
        _, shot_loc = shooters.get(g["event"], (None, None))
        rd = b08.FrameReader(video, g["start"], g["dur"], crop, fps, ow, oh, info["w"], info["h"])
        for k, frame in enumerate(rd):
            vt = round(g["start"] + k / fps, 3)
            rows = by_time.get(vt)
            share = H = None
            if rows is not None and len(rows):
                period = int(rows["period"].iloc[0])
                dfd_goal_x = 0.0 if left_of.get(period) == dfd else L
                mp = rows.dropna(subset=["pitch_x", "pitch_y"])
                H = frame_homography(mp)
                A = mp[mp["team"] == att]
                D = mp[mp["team"] == dfd]
                near_shot = g["event"] - 1.2 <= vt <= g["event"] + 0.3
                if H is not None:
                    share = paint_space(frame, H, A[["pitch_x", "pitch_y"]].to_numpy(),
                                        D[["pitch_x", "pitch_y"]].to_numpy(), acol, dcol,
                                        rows[["x1", "y1", "x2", "y2"]].to_numpy())
                    dx = D["pitch_x"].to_numpy()
                    x_last = (dx.min() if dfd_goal_x == 0 else dx.max()) if len(D) else None
                    if len(D) and not t12.line_in_shot(H, frame.shape[:2], x_last, dfd_goal_x):
                        live["line"] = "out of shot"          # a deeper defender may be off screen
                    elif len(D):                                 # VAR-style last-defender line
                        live["line"] = f"{abs(x_last - dfd_goal_x):.0f} m from goal"
                        seg = draw_pitch_line(frame, H, (x_last, 0), (x_last, W), (60, 230, 255), max(2, int(3 * s)))
                        if seg:
                            lab = pill("LAST DEFENDER", (255, 230, 60), int(16 * s), fg=(20, 20, 20))
                            top = min(seg, key=lambda p: p[1])
                            b08.paste_rgba(frame, lab, int(np.clip(top[0] - lab.width / 2, 0, ow - lab.width)),
                                           int(np.clip(top[1] + 6, 0, oh - lab.height)))
                    if near_shot and shot_loc is not None:     # shot cone + xG (StatsBomb's shot spot)
                        bxy = np.array(shot_loc if dfd_goal_x == L else (L - shot_loc[0], W - shot_loc[1]))
                        shot_cone(frame, H, bxy, dfd_goal_x, (77, 225, 255))
                        tri = [bxy, np.array([dfd_goal_x, W / 2 - GOAL_HALF]), np.array([dfd_goal_x, W / 2 + GOAL_HALF])]
                        blockers = sum(in_triangle(p, *tri) for p in D[["pitch_x", "pitch_y"]].to_numpy())
                        bp = cv2.perspectiveTransform(np.float32([bxy]).reshape(-1, 1, 2), H).reshape(2)
                        tag = pill(f"SHOT FROM HERE  ·  xG {g['xg']:.2f}  ·  {blockers} IN THE WAY",
                                   (255, 225, 77), int(20 * s), fg=(20, 20, 20))
                        b08.paste_rgba(frame, tag, int(np.clip(bp[0] - tag.width / 2, 0, ow - tag.width)),
                                       int(np.clip(bp[1] + 18 * s, 0, oh - tag.height)))
                # YOLO boxes, each with the player's name
                for _, r in rows.iterrows():
                    yolo_box(frame, r, colour_of(r.team) if r.team in teams else (77, 210, 255), r["name"], s)
                if share is not None:
                    shares.append(share)
                    live["space"] = f"{short(att)} {share * 100:.0f}%"
                near_goal = lambda d: (np.abs(d["pitch_x"] - dfd_goal_x) <= 16.5) & (np.abs(d["pitch_y"] - W / 2) <= 20.16)
                if len(A) or len(D):
                    live["box"] = f"in the box {int(near_goal(A).sum())} {short(att)} v {int(near_goal(D).sum())} {short(dfd)}"
            kmh = draw_ball(frame, H, ball, vt, fps, s)
            top_speed = max(top_speed, kmh or 0.0)
            if top_speed:
                now = "in the air or hidden" if kmh is None else f"{kmh:.0f} km/h"
                tag = pill(f"BALL (YOLO):  {now}  ·  fastest in clip {top_speed:.0f}", (12, 16, 30), int(20 * s))
                b08.paste_rgba(frame, tag, ow - tag.width - int(28 * s), int(108 * s))
            text = g["analysis"].replace("{line}", live["line"]).replace("{box}", live["box"]).replace("{space}", live["space"])
            panel = analysis_panel(g["label"], g["caption"], text, colour_of(att, "rgb"), int(1150 * s), s)
            b08.paste_rgba(frame, panel, int(28 * s), oh - panel.height - int(36 * s))
            if share is not None:                              # live space-control bar
                bw, bh = int(420 * s), int(16 * s)
                x0, y0 = ow - bw - int(28 * s), int(40 * s)
                head = pill(f"SPACE ON SCREEN:  {short(att)} {share * 100:.0f}%  ·  {short(dfd)} {100 - share * 100:.0f}%",
                            (12, 16, 30), int(20 * s))
                b08.paste_rgba(frame, head, ow - head.width - int(28 * s), y0)
                yb = y0 + head.height + int(6 * s)
                cv2.rectangle(frame, (x0, yb), (x0 + bw, yb + bh), dcol, -1)
                cv2.rectangle(frame, (x0, yb), (x0 + int(bw * share), yb + bh), acol, -1)
                cv2.rectangle(frame, (x0, yb), (x0 + bw, yb + bh), (255, 255, 255), 1)
            writer.write(frame)
            n += 1
            if n % 250 == 0:
                print(f"  moment {gi + 1}/{len(segs)}  {n} frames", flush=True)
        rd.close()
        results.append((g, float(np.mean(shares)) if shares else None))

    lines = [("WHO OWNED THE SPACE IN EACH MOMENT?", 60, (255, 255, 255), "DIN Condensed Bold.ttf", 0),
             ("average share of the grass on screen controlled by the team with the ball",
              24, (150, 160, 185), "Avenir Next.ttc", 5), ("", 10, (0, 0, 0), "Avenir Next.ttc", 0)]
    for g, sh in results:
        txt = "no wide picture" if sh is None else f"{short(g['team'])} {sh * 100:.0f}%"
        lines.append((f"{g['label']}  {g['caption']}   —   {txt}", 24,
                      colour_of(g["team"], "rgb") if sh is not None else (150, 160, 185), "Avenir Next.ttc", 0))
    lines += [("", 10, (0, 0, 0), "Avenir Next.ttc", 0), (MATCH["result"], 30, (255, 225, 77), "Avenir Next.ttc", 0)]
    b08.write_card(writer, b08.card(ow, oh, lines, top=0.12), 8.0, fps)
    writer.close()
    print("\nAverage space controlled by the team with the ball in each moment:")
    for g, sh in results:
        print(f"  {g['label']:6s} {g['caption'][:45]:45s} {'-' if sh is None else f'{sh * 100:.0f}%'}")
    print(f"\nDone: {out_mp4}  ({n} match frames)")


if __name__ == "__main__":
    main()
