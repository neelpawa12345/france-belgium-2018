"""
Step 19 - A video you can post: the tactics replayed top-down, with no TV footage.

Run:  python 19_linkedin_video.py --name fra_bel --match-id 8655

Match footage is copyrighted, so the videos from scripts 08, 12 and 13 should stay on
your computer. This one is drawn from the project's own data only: player positions
measured by script 08 --radar, and charts made from StatsBomb's open data. Square
(1080 x 1080), silent, about a minute, H.264: ready for LinkedIn.

Needs scripts 14, 08 --radar (on the tactical moments), 15, 17 and 18 to have run.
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
OUT = ROOT / "outputs"
S, FPS = 1080, 25
L, W = pm.L, pm.W
INK, MUTE, BG = (240, 246, 242), (168, 194, 178), (13, 45, 28)


def load_script(fname, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s11 = load_script("11_video_formations.py", "s11")
b08 = load_script("08_broadcast_yolo.py", "b08")
b17 = load_script("17_ball_speed.py", "b17")
MATCH = b08.MATCH
COL = {MATCH["home"]: b08.hex_rgb(MATCH["home_draw"]), MATCH["away"]: b08.hex_rgb(MATCH["away_draw"])}


def font(size, bold=False):
    return b08.load_font(size) if bold else b08.load_font(size, ("Avenir Next.ttc",), index=5)


def wrap(text, f, width):
    lines, cur = [], ""
    for word in text.split():
        t = f"{cur} {word}".strip()
        if f.getlength(t) > width and cur:
            lines.append(cur)
            cur = word
        else:
            cur = t
    return lines + [cur]


def text_block(d, xy, text, f, fill, width, lead=1.3):
    x, y = xy
    for ln in wrap(text, f, width):
        d.text((x, y), ln, font=f, fill=fill)
        y += int(f.size * lead)
    return y


def blank():
    img = Image.new("RGB", (S, S), BG)
    ImageDraw.Draw(img).text((60, S - 58), "Data: StatsBomb Open Data + my own player tracking (YOLO)", font=font(24), fill=MUTE)
    return img


def text_card(title, body):
    img = blank()
    d = ImageDraw.Draw(img)
    y = text_block(d, (60, 250), title, font(96, True), INK, S - 120, 1.08)
    text_block(d, (60, y + 36), body, font(38), MUTE, S - 120, 1.4)
    return img


def chart_card(title, png, body):
    img = blank()
    d = ImageDraw.Draw(img)
    y = text_block(d, (60, 60), title, font(64, True), INK, S - 120, 1.08) + 24
    pic = Image.open(png).convert("RGB")
    k = min((S - 120) / pic.width, 640 / pic.height)
    pic = pic.resize((int(pic.width * k), int(pic.height * k)), Image.LANCZOS)
    img.paste(pic, ((S - pic.width) // 2, y))
    text_block(d, (60, y + pic.height + 28), body, font(32), INK, S - 120, 1.35)
    return img


def replay(g, att, headline, note, trail, kmh, top):
    """One top-down frame. g has nx, ny (attack left to right) and team; trail is the
    ball's last second in the same metres, newest last."""
    img = blank()
    d = ImageDraw.Draw(img)
    y0 = text_block(d, (60, 56), headline, font(60, True), INK, S - 120, 1.08) + 20
    k = (S - 80) / L
    fw, fh = int(L * k), int(W * k)
    xs, ys = np.meshgrid(np.arange(0.5, L, 1.0), np.arange(0.5, W, 1.0))
    field = np.empty((*xs.shape, 3), np.float32)
    field[:] = (38, 104, 60)
    dist = {t: np.full(xs.shape, 99.0) for t in COL}
    for t in COL:
        p = g[g["team"] == t][["nx", "ny"]].to_numpy()
        if len(p):
            dist[t] = np.hypot(xs[..., None] - p[:, 0], ys[..., None] - p[:, 1]).min(axis=2)
    a, b = dist[MATCH["home"]], dist[MATCH["away"]]
    for t, m in ((MATCH["home"], a < b), (MATCH["away"], b <= a)):
        m = m & (np.minimum(a, b) < 18)
        field[m] = field[m] * 0.68 + np.array(COL[t]) * 0.32
    pic = Image.fromarray(cv2.resize(field, (fw, fh), interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8))
    f = ImageDraw.Draw(pic)
    for p, q in pm.pitch_segments():
        f.line([(p[0] * k, p[1] * k), (q[0] * k, q[1] * k)], fill=(225, 238, 228), width=2)
    for r in g.itertuples():
        if r.team in COL:
            x, y = r.nx * k, r.ny * k
            f.ellipse([x - 12, y - 12, x + 12, y + 12], fill=COL[r.team], outline=(255, 255, 255), width=3)
    for n in range(1, len(trail)):
        if np.hypot(*(np.subtract(trail[n], trail[n - 1]))) < 4:
            f.line([tuple(v * k for v in trail[n - 1]), tuple(v * k for v in trail[n])], fill=(255, 225, 77), width=2 + 5 * n // len(trail))
    if trail:
        x, y = trail[-1][0] * k, trail[-1][1] * k
        f.ellipse([x - 8, y - 8, x + 8, y + 8], fill=(255, 255, 255), outline=(20, 20, 20), width=2)
        if kmh is not None:
            t = f"{kmh:.0f} km/h"
            w = font(34, True).getlength(t) + 20
            x, y = min(max(x + 14, 4), fw - w - 4), min(max(y - 50, 4), fh - 46)
            f.rounded_rectangle([x, y, x + w, y + 42], radius=10, fill=(255, 225, 77))
            f.text((x + w / 2, y + 21), t, font=font(34, True), fill=(20, 20, 20), anchor="mm")
    img.paste(pic, (40, y0))
    y = y0 + fh + 24
    for t, x in ((MATCH["home"], 60), (MATCH["away"], 300)):
        d.ellipse([x, y + 6, x + 24, y + 30], fill=COL[t])
        d.text((x + 36, y), t, font=font(30), fill=INK)
    d.text((S - 60, y), f"{att} attack left to right", font=font(28), fill=MUTE, anchor="ra")
    y = text_block(d, (60, y + 56), note, font(32), INK, S - 120, 1.32)
    if top:
        d.text((60, y + 8), f"Ball speed from YOLO, fastest here: {top:.0f} km/h", font=font(32), fill=(255, 225, 77))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="fra_bel")
    ap.add_argument("--match-id", type=int, default=8655)
    args = ap.parse_args()
    home, away = MATCH["home"], MATCH["away"]

    tr = pd.read_csv(OUT / f"broadcast_{args.name}_tactics_tracks.csv").dropna(subset=["pitch_x"])
    _, tr["period"] = s11.match_clock(tr["video_time_s"], OUT / f"key_moments_{args.name}_clock.csv")
    left = {p: s11.team_defending_left(g[g["team"].isin(COL)], [home, away])[0] for p, g in tr.groupby("period")}
    mom = pd.read_csv(OUT / f"tactical_moments_{args.name}.csv", encoding="utf-8-sig")
    speed = json.loads((OUT / f"ball_speed_{args.name}.json").read_text())
    ball = b17.live_speed(OUT / f"broadcast_{args.name}_tactics_ball.csv",
                          b17.air_times(args.match_id, OUT / f"key_moments_{args.name}_clock.csv"))
    moves = pd.read_csv(OUT / f"formation_moves_{args.match_id}.csv")
    top = moves[(moves["team"] == home) & moves["real"]].sort_values("move_m").head(2)
    fell = " and ".join(f"{r.player} ({abs(r.move_m):.0f} m)" for r in top.itertuples())

    out = OUT / f"linkedin_{args.name}.mp4"
    wr = b08.FrameWriter(out, S, S, FPS)

    def show(img, seconds):
        f = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        for _ in range(int(seconds * FPS)):
            wr.write(f)

    show(text_card("How a World Cup semi-final changed shape on the hour",
                   f"{home} 1-0 {away}, 2018. Rebuilt from open event data and players I tracked with computer vision."), 4)
    show(chart_card("Who was on top, minute by minute", OUT / f"momentum_{args.match_id}.png",
                    f"{home} were on top for most of the first half. {away} pushed hardest just after their first change on the hour."), 6)
    # the replays: the best-covered 9 seconds of each chosen moment
    for r in mom[mom["kind"].isin(["low block", "sub"])].head(2).itertuples():
        seg = tr[tr["video_time_s"].between(r.start_s, r.start_s + r.duration_s)]
        times = np.sort(seg["video_time_s"].unique())
        if len(times) < 5 * FPS:
            continue
        best = max(times, key=lambda t: ((times >= t) & (times < t + 9)).sum())
        note = str(r.analysis).split("·")[0].strip() if r.kind == "sub" else \
            f"{home} let {away} have the ball in front of them and protect the space behind."
        head = r.caption.split(": ", 1)[1].title().replace(" On", " on").replace(" Off", " off") \
            if r.kind == "sub" else r.caption.capitalize()
        last, top = None, 0.0
        for k in range(9 * FPS):
            vt = round(best + k / FPS, 3)
            kmh = ball.get(vt, {}).get("kmh")
            top = max(top, kmh or 0.0)
            g = seg[(seg["video_time_s"] - (best + k / FPS)).abs() < 0.021]
            if len(g) >= 4:
                flip = left[g["period"].iloc[0]] != r.team
                past = [ball.get(round(vt - q / FPS, 3)) for q in range(FPS, -1, -1)]
                trail = [(L - b["px"], W - b["py"]) if flip else (b["px"], b["py"]) for b in past if b and b["px"] == b["px"]]
                last = replay(g.assign(nx=L - g["pitch_x"] if flip else g["pitch_x"],
                                       ny=W - g["pitch_y"] if flip else g["pitch_y"]),
                              r.team, f"{r.label}  {head}", note,
                              trail if ball.get(vt) and ball[vt]["px"] == ball[vt]["px"] else [], kmh, top)
            if last is not None:
                wr.write(cv2.cvtColor(np.asarray(last), cv2.COLOR_RGB2BGR))
    show(chart_card("The shape before the goal and after the hour", OUT / f"formation_conclusions_{args.match_id}.png",
                    f"{home} dropped off after {away} changed on the hour, not straight after scoring. Biggest moves back: {fell}."), 8)
    show(chart_card("Can a TV picture measure ball speed?", OUT / f"ball_speed_{args.name}.png",
                    f"On {speed['matched']} ground passes, my YOLO tracking was typically within "
                    f"{speed['median_error_kmh']:.0f} km/h of StatsBomb's timing."), 7)
    show(text_card("Built with Python", "YOLO player tracking, pitch homography and StatsBomb Open Data. "
                   "Positions on screen only: a TV camera never shows the whole pitch."), 4)
    wr.close()
    print(f"Saved {out.name}")


if __name__ == "__main__":
    main()
