"""
Step 12 - Tactical video: team shapes and the match story drawn on the footage.

Run (after scripts 08 --radar, 09 and 11):
  python 12_tactical_video.py videos/fra_bel_full.mov
         --radar-summary outputs/broadcast_fra_bel_radar_summary.json
         --tracks outputs/broadcast_fra_bel_radar_tracks.csv
         --extra-tracks outputs/broadcast_fra_bel_2nd_half_tracks.csv
         --moments outputs/key_moments_fra_bel.csv
         --clock outputs/key_moments_fra_bel_clock.csv
         --story outputs/before_after_goal_fra_bel.csv --name fra_bel_tactical

Script 08 --radar already found every player, their team and their spot on the
pitch, frame by frame. This script re-plays the same highlights and draws the
tactics live, like a TV analyst's telestrator:

  ON THE PICTURE   the defending team's back line, drawn through the defenders'
                   feet, with how far it is from goal; each team's area shaded;
                   a live "in the box" count.
  TACTICAL BOARD   a big top-down view in the corner: both teams, the defending
                   back line joined up, and a rough guess of where the players
                   off screen are (the team template from script 11).
  THE STORY        a caption saying how the game was going before and after the
                   first goal (from script 11's before/after numbers), and a
                   "how the game changed" card when the goal goes in.

No detection runs here (it was all saved by script 08), so it is quick: a few
minutes for a four-minute reel. The output stays on your computer (git-ignored).
"""

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import pitch_map as pm

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"


def load_script(fname, name):
    """Scripts 08 and 11 start with a number, so import them by file path."""
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b08 = load_script("08_broadcast_yolo.py", "b08")
s11 = load_script("11_video_formations.py", "s11")
MATCH = b08.MATCH
L, W = pm.L, pm.W
CHAPTER_SECONDS, INTRO_SECONDS = 1.8, 3.0
STORY_CARD_SECONDS, OUTRO_SECONDS = 6.0, 7.0


def colour_of(team, fmt="bgr"):
    h = MATCH["home_draw"] if team == MATCH["home"] else MATCH["away_draw"]
    rgb = b08.hex_rgb(h)
    return rgb[::-1] if fmt == "bgr" else rgb


def short(team):
    return MATCH["home_short"] if team == MATCH["home"] else MATCH["away_short"]


# ---------------------------------------------------------------------------
# Data: positions turned so each team attacks left -> right, plus templates
# ---------------------------------------------------------------------------
def prepare(tracks_csv, extra_csvs, clock_csv):
    main = pd.read_csv(tracks_csv)
    main["src"] = 0
    parts = [main] + [pd.read_csv(p).assign(src=i + 1) for i, p in enumerate(extra_csvs)]
    allt = pd.concat(parts, ignore_index=True)
    allt["frame"] = allt["frame"] + allt["src"] * 10_000_000
    allt = allt.dropna(subset=["pitch_x", "pitch_y"])
    teams = [MATCH["home"], MATCH["away"]]
    allt = allt[allt["team"].isin(teams)].copy()
    allt["minute"], allt["period"] = s11.match_clock(allt["video_time_s"], clock_csv)
    allt["nx"], allt["ny"] = allt["pitch_x"], allt["pitch_y"]
    left_of = {}
    for p, g in allt.groupby("period"):
        left, _ = s11.team_defending_left(g, teams)
        left_of[p] = left
        idx = g.index[(g["team"] != left).to_numpy()]
        allt.loc[idx, "nx"] = L - allt.loc[idx, "pitch_x"]
        allt.loc[idx, "ny"] = W - allt.loc[idx, "pitch_y"]
    # team templates (script 11's method) from frames with 6+ players of a team
    templates = {}
    samp = allt[(allt["video_time_s"] * 2).astype(int).diff().fillna(1) != 0]
    keep = set(samp["frame"])
    for tm in teams:
        frames = [g[["nx", "ny"]].to_numpy()[:10] for fr, g in
                  allt[(allt["team"] == tm) & allt["frame"].isin(keep)].groupby("frame")
                  if len(g) >= s11.MIN_PLAYERS]
        templates[tm], _ = s11.fit_template(frames)
    reel = allt[allt["src"] == 0]
    by_time = {round(t, 3): g for t, g in reel.groupby("video_time_s")}
    return by_time, templates, left_of


# ---------------------------------------------------------------------------
# Drawing on the TV picture
# ---------------------------------------------------------------------------
def feet(rows):
    return np.c_[(rows["x1"] + rows["x2"]) / 2, rows["y2"]].astype(np.float32)


view_homography, line_in_shot = pm.view_homography, pm.line_in_shot


def back_line_rows(d):
    """The defending team's back line: players within 7 m of its second-deepest
    player (in its own attacking direction, so its goal is at x = 0)."""
    if len(d) < 2:
        return None
    xs = np.sort(d["nx"].to_numpy())
    line = d[d["nx"] <= xs[1] + 7].sort_values("ny").head(5)
    if len(line) < 2 or np.ptp(line["ny"]) < 8:
        return None
    return line


def shade_team(frame, rows, colour, alpha=0.16):
    if len(rows) < 3:
        return
    hull = cv2.convexHull(feet(rows).astype(np.int32))
    over = frame.copy()
    cv2.fillPoly(over, [hull], colour)
    cv2.addWeighted(over, alpha, frame, 1 - alpha, 0, frame)
    cv2.polylines(frame, [hull], True, colour, 1, cv2.LINE_AA)


def pill(text, bg, size, fg=(255, 255, 255)):
    f = b08.load_font(size)
    w = int(f.getlength(text)) + size
    img = Image.new("RGBA", (w, int(size * 1.6)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, img.height - 1], radius=img.height // 2, fill=(*bg, 225))
    d.text((w // 2, img.height // 2), text, font=f, fill=fg, anchor="mm")
    return img


def draw_back_line(frame, line, colour, metres, s):
    pts = feet(line)                      # already in order across the pitch
    glow = frame.copy()
    cv2.polylines(glow, [pts.astype(np.int32)], False, (255, 255, 255), int(9 * s), cv2.LINE_AA)
    cv2.addWeighted(glow, 0.25, frame, 0.75, 0, frame)
    cv2.polylines(frame, [pts.astype(np.int32)], False, colour, max(2, int(4 * s)), cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(frame, (int(x), int(y)), int(7 * s), colour, -1, cv2.LINE_AA)
        cv2.circle(frame, (int(x), int(y)), int(7 * s), (255, 255, 255), 2, cv2.LINE_AA)
    lab = pill(f"BACK LINE  {metres:.0f} m FROM GOAL", colour[::-1], int(20 * s))
    x, y = pts[:, 0].mean() - lab.width / 2, pts[:, 1].max() + 14 * s
    b08.paste_rgba(frame, lab, int(np.clip(x, 0, frame.shape[1] - lab.width)),
                   int(min(y, frame.shape[0] - lab.height - 1)))


# ---------------------------------------------------------------------------
# The tactical board (top-down, attack left -> right)
# ---------------------------------------------------------------------------
def board(att, dfd, seen, guessed, back_x, height):
    """Top-down view of the attacking half (attack goes left -> right)."""
    x0 = L / 2 - 6                                  # show from just inside the other half
    head = int(height * 0.085)
    pad = int(height * 0.03)
    sc = (height - head - 2 * pad) / W              # pixels per metre
    fw, fh = int((L - x0) * sc), int(W * sc)
    w = fw + 2 * pad

    def px(p):
        return int((p[0] - x0) * sc), int(p[1] * sc)

    field = Image.new("RGBA", (fw, fh), (36, 96, 44, 255))
    f = ImageDraw.Draw(field)
    for p, q in pm.pitch_segments():
        f.line([px(p), px(q)], fill=(225, 238, 225, 255), width=max(1, int(sc * 0.25)))
    r = max(4, int(sc * 1.1))
    if back_x is not None:
        x = px((back_x, 0))[0]
        for y0 in range(0, fh, 12):
            f.line([(x, y0), (x, y0 + 6)], fill=(*colour_of(dfd, "rgb"), 255), width=2)
    for tm in (dfd, att):
        col = colour_of(tm, "rgb")
        g = guessed.get(tm)
        if g is not None:
            for p in g:
                c = px(p)
                f.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=(*col, 190), width=2)
        P = seen.get(tm)
        if P is not None and len(P):
            if tm == dfd and back_x is not None:          # join up the back line
                bl = P[np.abs(P[:, 0] - back_x) < 7]
                bl = bl[np.argsort(bl[:, 1])]
                if len(bl) >= 2:
                    f.line([px(p) for p in bl], fill=(*col, 255), width=max(2, int(sc * 0.5)))
            for p in P:
                c = px(p)
                f.ellipse([c[0] - r - 2, c[1] - r - 2, c[0] + r + 2, c[1] + r + 2], fill=(15, 15, 15, 255))
                f.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(*col, 255))
    img = Image.new("RGBA", (w, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, height - 1], radius=int(height * 0.03), fill=(10, 14, 26, 220))
    d.text((pad, head // 2 + 2), "TACTICAL VIEW", font=b08.load_font(int(head * 0.62)),
           fill=(235, 235, 240), anchor="lm")
    col = colour_of(att, "rgb")
    d.text((w - pad - int(head * 0.9), head // 2 + 2), f"{short(att)} ATTACK",
           font=b08.load_font(int(head * 0.52)), fill=col, anchor="rm")
    ax, ay = w - pad - int(head * 0.75), head // 2 + 2               # a drawn arrow
    d.line([(ax, ay), (ax + int(head * 0.6), ay)], fill=col, width=3)
    d.polygon([(ax + int(head * 0.75), ay), (ax + int(head * 0.45), ay - int(head * 0.2)),
               (ax + int(head * 0.45), ay + int(head * 0.2))], fill=col)
    img.paste(field, (pad, head + pad), field)
    return img


# ---------------------------------------------------------------------------
# The story (script 11's before/after numbers)
# ---------------------------------------------------------------------------
def story_lines(story):
    """Short captions for 'before' and 'after' the first goal, from the numbers."""
    def row(ph, tm):
        return story[(story["phase"] == ph) & (story["team"] == tm)].iloc[0]
    home, away = MATCH["home"], MATCH["away"]
    out = {}
    for ph, title in (("before", "BEFORE THE GOAL"), ("after", "AFTER THE GOAL")):
        h, a = row(ph, home), row(ph, away)
        more = (home, h) if h["share of passes %"] > a["share of passes %"] else (away, a)
        out[ph] = (f"{title}:  {short(more[0])} {more[1]['share of passes %']:.0f}% of passes"
                   f"  ·  xG {short(home)} {h['xG']:.2f} v {short(away)} {a['xG']:.2f}"
                   f"  ·  {short(away)} crosses {a['crosses']:.0f} "
                   f"({a['crosses that found a teammate %']:.0f}% found a teammate)")
    return out


def story_card(ow, oh, story):
    """Full-screen 'how the game changed' card (BGR)."""
    s = ow / 1920.0
    base = b08.card(ow, oh, [("HOW THE GAME CHANGED AFTER THE GOAL", 64, (255, 255, 255),
                              "DIN Condensed Bold.ttf", 0)], top=0.12)
    img = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    f_head = b08.load_font(int(30 * s))
    f_row = b08.load_font(int(28 * s), ("Avenir Next.ttc",), index=0)
    rows = [("share of passes", "share of passes %", "%"), ("shots", "shots", ""), ("xG", "xG", ""),
            ("crosses", "crosses", ""), ("crosses that found a teammate", "crosses that found a teammate %", "%"),
            ("counter-attacks", "counter-attacks", ""),
            ("won the ball back, m from own goal", "defending: m from own goal (StatsBomb)", " m"),
            ("back line, m from own goal (video)", "back line: m from own goal (video)", " m")]
    f_sub = b08.load_font(int(20 * s), ("Avenir Next.ttc",), index=5)
    xs = [int(ow * 0.08), int(ow * 0.56), int(ow * 0.80)]
    gap = int(ow * 0.055)                       # before / after columns either side
    y = int(oh * 0.25)
    for x, tm in zip(xs[1:], (MATCH["home"], MATCH["away"])):
        d.text((x, y), tm.upper(), font=f_head, fill=colour_of(tm, "rgb"), anchor="mm")
        d.text((x - gap, y + int(34 * s)), "before", font=f_sub, fill=(150, 160, 185), anchor="mm")
        d.text((x + gap, y + int(34 * s)), "after", font=f_sub, fill=(150, 160, 185), anchor="mm")
    y += int(80 * s)
    for label, col, unit in rows:
        d.text((xs[0], y), label, font=f_row, fill=(200, 205, 215), anchor="lm")
        for x, tm in zip(xs[1:], (MATCH["home"], MATCH["away"])):
            v = [story[(story["phase"] == ph) & (story["team"] == tm)][col].iloc[0] for ph in ("before", "after")]
            if any(pd.isna(v)):
                continue
            changed = abs(v[1] - v[0]) > 0.1 * max(abs(v[0]), 1)
            d.text((x - gap, y), f"{v[0]:g}{unit}", font=f_row, fill=(235, 235, 240), anchor="mm")
            d.text((x + gap, y), f"{v[1]:g}{unit}", font=f_row,
                   fill=(255, 225, 77) if changed else (235, 235, 240), anchor="mm")
        y += int(52 * s)
    d.text((ow // 2, int(oh * 0.92)), "before = first 51 minutes  ·  after = the rest  ·  "
           "StatsBomb events + radar from the TV pictures", font=b08.load_font(int(22 * s)),
           fill=(150, 160, 185), anchor="mm")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def outro_lines(story):
    def v(ph, tm, col):
        return story[(story["phase"] == ph) & (story["team"] == tm)][col].iloc[0]
    home, away = MATCH["home"], MATCH["away"]
    lines = [("WHAT THE TACTICS SHOWED", 64, (255, 255, 255), "DIN Condensed Bold.ttf", 0),
             (f"Before the goal {away} had {v('before', away, 'share of passes %'):.0f}% of the passes, "
              f"but {home} made the chances ({v('before', home, 'xG'):.2f} xG v "
              f"{v('before', away, 'xG'):.2f})", 28, (225, 228, 236), "Avenir Next.ttc", 0),
             (f"After it {home} sat a little deeper: back line "
              f"{v('before', home, 'back line: m from own goal (video)'):.0f} m to "
              f"{v('after', home, 'back line: m from own goal (video)'):.0f} m from goal",
              28, (225, 228, 236), "Avenir Next.ttc", 0),
             (f"{away} defended higher (average {v('after', away, 'defending: m from own goal (StatsBomb)'):.0f} m "
              f"from their own goal) and crossed {v('after', away, 'crosses'):.0f} times; "
              f"{v('after', away, 'crosses that found a teammate %'):.0f}% found a teammate",
              28, (225, 228, 236), "Avenir Next.ttc", 0),
             (f"{away} could have tried more through the middle: just "
              f"{v('after', away, 'xG'):.2f} xG from {v('after', away, 'share of passes %'):.0f}% of the passes",
              28, (255, 225, 77), "Avenir Next.ttc", 0),
             ("", 16, (0, 0, 0), "Avenir Next.ttc", 0),
             (MATCH["result"], 30, (255, 225, 77), "Avenir Next.ttc", 0)]
    spaced = [lines[0], ("", 14, (0, 0, 0), "Avenir Next.ttc", 0)]
    for ln in lines[1:5]:                           # a little space between the points
        spaced += [ln, ("", 12, (0, 0, 0), "Avenir Next.ttc", 0)]
    return spaced + lines[5:]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--radar-summary", required=True,
                    help="broadcast_<name>_summary.json of a script 08 --radar --moments run")
    ap.add_argument("--tracks", required=True, help="the tracks CSV of that same run")
    ap.add_argument("--extra-tracks", nargs="*", default=[],
                    help="more --radar tracks CSVs: only used to learn the team templates")
    ap.add_argument("--moments", required=True, help="key_moments_<name>.csv from script 09")
    ap.add_argument("--clock", required=True, help="key_moments_<name>_clock.csv from script 09")
    ap.add_argument("--story", required=True, help="before_after_goal_<name>.csv from script 11")
    ap.add_argument("--name", default="tactical")
    ap.add_argument("--only", type=int, default=None,
                    help="draw just this moment (1 = first), for a quick test")
    args = ap.parse_args()

    summ = json.loads(Path(args.radar_summary).read_text())
    fps = float(summ["fps"])
    crop = tuple(summ["crop"])
    video = Path(args.video).expanduser().resolve()
    info = b08.probe(video)
    cw, ch = crop[2], crop[3]
    ow = min(1920, cw) // 2 * 2
    oh = int(round(ch * ow / cw / 2)) * 2
    s = ow / 1920.0

    print("Preparing positions and team templates...")
    by_time, templates, left_of = prepare(args.tracks, args.extra_tracks, args.clock)
    moments = pd.read_csv(args.moments, encoding="utf-8-sig")
    moments["moment"] = moments["label"] + " " + moments["caption"]
    story = pd.read_csv(args.story)
    lines = story_lines(story)
    goal_rows = moments[moments["kind"] == "goal"]
    goal_s = float(goal_rows["event_video_s"].iloc[0]) if len(goal_rows) else np.inf

    segs = []
    for m in summ["moments"]:
        row = moments[moments["moment"] == m["moment"]]
        team = row["team"].iloc[0] if len(row) else MATCH["home"]
        segs.append(dict(start=m["start_s"], dur=m["duration_s"], label=m["moment"].split(" ")[0],
                         caption=m["moment"].split(" ", 1)[1], team=team))
    if args.only:
        segs = [segs[args.only - 1]]

    out_mp4 = OUT_DIR / f"broadcast_{args.name}.mp4"
    writer = b08.FrameWriter(out_mp4, ow, oh, fps)
    hud = b08.Hud(ow)
    b08.write_card(writer, b08.card(ow, oh, [
        (MATCH["subtitle"], 30, (170, 185, 215), "Avenir Next.ttc", 2),
        (MATCH["title"], 120, (255, 255, 255), "DIN Condensed Bold.ttf", 0),
        ("TACTICAL ANALYSIS  ·  TEAM SHAPES AT EVERY KEY MOMENT", 34, (235, 235, 240), "Avenir Next.ttc", 0),
        ("back lines · team areas · tactical board · how the game changed after the goal",
         26, (150, 160, 185), "Avenir Next.ttc", 5)]), INTRO_SECONDS, fps)

    smooth = {}
    story_shown = False
    n = 0
    for gi, g in enumerate(segs):
        if not story_shown and g["start"] > goal_s:          # the goal has gone in
            b08.write_card(writer, story_card(ow, oh, story), STORY_CARD_SECONDS, fps)
            story_shown = True
        att = g["team"]
        dfd = MATCH["away"] if att == MATCH["home"] else MATCH["home"]
        tcol = colour_of(att, "rgb")
        b08.write_card(writer, b08.card(ow, oh, [
            (g["label"], 150, (255, 255, 255), "DIN Condensed Bold.ttf", 0),
            (g["caption"], 40, (235, 235, 240), "Avenir Next.ttc", 2),
            (lines["before" if g["start"] < goal_s else "after"].split(":")[0], 26, tcol,
             "Avenir Next.ttc", 0)], accent=tcol, top=0.30), CHAPTER_SECONDS, fps)
        smooth.clear()
        rd = b08.FrameReader(video, g["start"], g["dur"], crop, fps, ow, oh, info["w"], info["h"])
        for k, frame in enumerate(rd):
            vt = round(g["start"] + k / fps, 3)
            rows = by_time.get(vt)
            seen, guessed, back_x = {}, {}, None
            if rows is not None and len(rows):
                A, D = rows[rows["team"] == att], rows[rows["team"] == dfd]
                shade_team(frame, D, colour_of(dfd))
                shade_team(frame, A, colour_of(att), alpha=0.10)
                line = back_line_rows(D)
                own_goal = 0.0 if left_of.get(int(rows["period"].iloc[0])) == dfd else L
                deepest = (D["pitch_x"].min() if own_goal == 0 else D["pitch_x"].max()) if len(D) else None
                if line is not None and not line_in_shot(view_homography(rows), frame.shape[:2], deepest, own_goal):
                    line = None                              # the real back line may be out of shot
                if line is not None:
                    metres = float(np.sort(D["nx"].to_numpy())[1])
                    draw_back_line(frame, line, colour_of(dfd), metres, s)
                    back_x = L - metres
                for tm, d in ((att, A), (dfd, D)):
                    P = d[["nx", "ny"]].to_numpy()[:10]
                    est = None
                    if len(P) >= 3:
                        off, a, _ = s11.align(P, templates[tm])
                        off = smooth.get(tm, off) * 0.8 + off * 0.2 if tm in smooth else off
                        smooth[tm] = off
                        est = np.delete(templates[tm] + off, a, axis=0)
                    if tm == dfd:                            # defenders face the other way
                        P = np.c_[L - P[:, 0], W - P[:, 1]] if len(P) else P
                        est = None if est is None else np.c_[L - est[:, 0], W - est[:, 1]]
                    seen[tm], guessed[tm] = P, est
                inbox_a = int(s11.in_box(seen[att][:, 0], seen[att][:, 1]).sum()) if len(seen[att]) else 0
                inbox_d = int(s11.in_box(seen[dfd][:, 0], seen[dfd][:, 1]).sum()) if len(seen[dfd]) else 0
                if inbox_a + inbox_d:
                    p = pill(f"IN THE BOX:  {inbox_a} {short(att)}  v  {inbox_d} {short(dfd)}",
                             (12, 16, 30), int(24 * s))
                    b08.paste_rgba(frame, p, int(28 * s), int(118 * s))
                bd = board(att, dfd, seen, guessed, back_x, int(470 * s))
                b08.paste_rgba(frame, bd, ow - bd.width - int(28 * s), oh - bd.height - int(40 * s))
            before = vt < goal_s
            cap = hud.caption_img(g["label"], g["caption"], tcol)
            b08.paste_rgba(frame, cap, int(28 * s), oh - cap.height - int(40 * s))
            st = pill(lines["before" if before else "after"], (12, 16, 30), int(21 * s))
            b08.paste_rgba(frame, st, int(28 * s), oh - cap.height - st.height - int(52 * s))
            writer.write(frame)
            n += 1
            if n % 250 == 0:
                print(f"  moment {gi + 1}/{len(segs)}  {n} frames", flush=True)
        rd.close()
    b08.write_card(writer, b08.card(ow, oh, outro_lines(story), top=0.28), OUTRO_SECONDS, fps)
    writer.close()
    print(f"\nDone: {out_mp4}  ({n} match frames)")


if __name__ == "__main__":
    main()
