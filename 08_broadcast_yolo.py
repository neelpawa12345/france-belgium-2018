"""
08_broadcast_yolo.py - TV-style computer-vision overlay for match footage
=========================================================================

What it does, step by step (plain English):

  1. CALIBRATE  Looks at ~40 frames spread across your chosen time window to
                (a) find where the match picture sits on screen, so it can crop
                away web-page clutter from a screen recording, and (b) learn
                the two kit colours.
  2. DETECT     YOLO11 finds every person and the ball in each frame.
  3. FILTER     A grass mask removes fans, photographers and stewards: only
                people standing on the pitch are kept.
  4. TRACK      ByteTrack gives each player an ID number that follows them.
  5. TEAMS      Each player's shirt colour is matched to the nearest kit colour.
                Anyone who matches neither (referee, goalkeepers) is "other".
  6. POSSESSION The player whose feet are closest to the ball "has" it, and
                their team gets the possession time.
  7. DRAW       Broadcast-style graphics: coloured ellipses under players, a
                ball marker, a live possession panel, title and end cards.

Close-ups and crowd shots are detected automatically (not enough grass, or
players too big) and tracking pauses there instead of drawing junk. Replays are
spotted because the TV scoreboard disappears (broadcasters hide it during
replays): wide replays are still drawn, labelled REPLAY, but they are left out
of possession and the CSV files so nothing is counted twice.

Outputs (in outputs/, all git-ignored because they can be huge):
  broadcast_<name>.mp4            the finished video (H.264, plays anywhere)
  broadcast_<name>_tracks.csv     every player box in every analysed frame
  broadcast_<name>_ball.csv       ball position per frame (when found)
  broadcast_<name>_summary.json   headline numbers (possession etc.)
  broadcast_<name>_frames/        a few still snapshots for a quick look

Usage (from the soccer-playbook folder):
  .venv/bin/python 08_broadcast_yolo.py videos/my_match.mov --start 600 --duration 120
  .venv/bin/python 08_broadcast_yolo.py videos/my_match.mov            # whole video

  --start / --duration   which part of the video to analyse (seconds)
  --crop x,y,w,h         force the crop box (default: found automatically)
  --fps 25               output frame rate (25 = normal TV)
  --name goal            the <name> used in the output file names
  --no-cards             skip the title and summary cards
  --moments FILE.csv     make a highlights reel from a list of moments
                         (made by 09_find_key_moments.py) instead of one window
  --radar                add a top-down mini-map and pitch positions in metres
                         (needs models/football-pitch-detection.pt, see README)

Press Ctrl+C to stop early: the video and CSVs made so far are still saved.
"""

import argparse
import csv
import json
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import supervision as sv  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# --------------------------------------------------------------------------
# Match settings: change these for a different game
# --------------------------------------------------------------------------
MATCH = dict(
    home="France", away="Belgium",
    home_short="FRA", away_short="BEL",
    home_kit="navy", away_kit="red",            # what the shirts look like
    home_draw="#3D7BFF", away_draw="#FF3B4E",    # colours used in the graphics
    other_draw="#FFD23F",                        # referee / goalkeepers
    title="FRANCE  v  BELGIUM",
    subtitle="FIFA WORLD CUP 2018  ·  SEMI-FINAL  ·  SAINT PETERSBURG",
    result="FULL TIME:  FRANCE 1 – 0 BELGIUM   (UMTITI 51')",
)

# Rough shirt colours as seen on TV (BGR order, as OpenCV uses)
KIT_BGR = {
    "navy": (85, 45, 35), "blue": (200, 90, 30), "sky": (230, 180, 110),
    "red": (50, 40, 210), "orange": (30, 120, 240), "yellow": (40, 215, 235),
    "green": (60, 160, 40), "white": (235, 235, 235), "black": (30, 30, 30),
}

INTRO_SECONDS = 3.0
OUTRO_SECONDS = 5.0
CHAPTER_SECONDS = 1.8       # reel mode: card before each moment
PERSON_CONF = 0.30          # minimum YOLO confidence for a person
BALL_CONF = 0.15            # ball is tiny, so accept lower confidence
CONTROL_DIST = 0.6          # ball within 0.6 x player height of feet = control
POSSESSION_MEMORY = 3.0     # seconds a team "keeps" possession after a touch


# --------------------------------------------------------------------------
# Video in / out (ffmpeg does the heavy lifting in a separate process)
# --------------------------------------------------------------------------
def probe(path):
    """Read duration, size, frame rate and whether there is sound."""
    txt = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-i", str(path)],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", txt)
    v = re.search(r"Stream #.*Video:.*?\b(\d{2,5})x(\d{2,5})\b", txt)
    if not m or not v:
        sys.exit(f"Can't read {path}. Is it still copying/exporting?")
    f = re.search(r"([\d.]+) fps", txt)
    return dict(
        duration=int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]),
        w=int(v[1]), h=int(v[2]),
        fps=float(f[1]) if f else 25.0,
        audio=bool(re.search(r"Stream #.*Audio:", txt)),
    )


def grab_frame(path, t, w, h):
    """One full-size frame at time t (seconds), or None."""
    out = subprocess.run(
        [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-ss", f"{t:.3f}",
         "-i", str(path), "-frames:v", "1", "-vf", f"scale={w}:{h}",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        capture_output=True, stdin=subprocess.DEVNULL).stdout
    if len(out) < w * h * 3:
        return None
    return np.frombuffer(out[: w * h * 3], np.uint8).reshape(h, w, 3)


class FrameReader:
    """Streams cropped, resized frames from ffmpeg on a background thread."""

    def __init__(self, path, start, dur, crop, fps, ow, oh, src_w, src_h):
        x, y, w, h = crop
        # some files decode a pixel or two narrower than their header says,
        # so first force the size the crop box was measured on
        vf = (f"scale={src_w}:{src_h},crop={w}:{h}:{x}:{y},fps={fps},"
              f"scale={ow}:{oh}:flags=area")
        cmd = [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error",
               "-hwaccel", "videotoolbox",
               "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path),
               "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.size = ow * oh * 3
        self.shape = (oh, ow, 3)
        # own session: Ctrl+C in the terminal goes to Python only, not to ffmpeg
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=self.size * 4,
                                     start_new_session=True)
        self.errors = []
        threading.Thread(target=lambda: self.errors.extend(
            self.proc.stderr.read().decode(errors="replace").splitlines()), daemon=True).start()
        self.q = queue.Queue(maxsize=24)
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        while True:
            buf = self.proc.stdout.read(self.size)
            if len(buf) < self.size:
                self.q.put(None)
                return
            self.q.put(np.frombuffer(buf, np.uint8).reshape(self.shape).copy())

    def __iter__(self):
        while True:
            f = self.q.get()
            if f is None:
                return
            yield f

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


class FrameWriter:
    """Pipes frames into ffmpeg -> H.264 mp4. If the source has sound, the
    picture is written first and the sound is added at the end, trimmed to
    exactly the length of the picture (so an early stop stays in sync)."""

    def __init__(self, out, ow, oh, fps, audio_src=None, audio_delay=0.0):
        self.out, self.fps, self.n = Path(out), fps, 0
        self.audio_src, self.audio_delay = audio_src, audio_delay
        self.video_path = self.out.with_suffix(".picture.mp4") if audio_src else self.out
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}",
               "-r", str(fps), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                      "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
               "-colorspace", "bt709", "-color_primaries", "bt709",
               "-color_trc", "bt709", "-color_range", "tv",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-movflags", "+faststart", str(self.video_path)]
        # own session: Ctrl+C in the terminal goes to Python only, not to ffmpeg
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, start_new_session=True)

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.n += 1

    def close(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        self.proc.wait()
        if not self.audio_src:
            return
        # add the original sound: only as much as the footage that was actually
        # written (so an early stop stays in sync), pushed back by the intro card.
        # The end card is silent because the sound simply finishes before it.
        path, start, dur = self.audio_src
        sound_len = min(dur, self.n / self.fps - self.audio_delay)
        if sound_len <= 0.05:                     # stopped during the intro card
            self.video_path.replace(self.out)
            return
        r = subprocess.run(
            [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
             "-i", str(self.video_path),
             "-ss", f"{start:.3f}", "-t", f"{sound_len:.3f}", "-i", str(path),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
             "-af", f"adelay={int(self.audio_delay * 1000)}:all=1",
             "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(self.out)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if r.returncode == 0:
            self.video_path.unlink()
        else:
            print("  Couldn't add the sound (the silent video is kept as "
                  f"{self.video_path.name}): {r.stderr.strip()[-300:]}")


# --------------------------------------------------------------------------
# Calibration: where is the match picture, and what are the kit colours?
# --------------------------------------------------------------------------
def find_crop(frames, W, H):
    """Screen recordings contain web-page clutter around the video. The
    video area is the part that keeps changing across frames: find that box."""
    if len(frames) < 4:
        return (0, 0, W, H)
    sw = 640
    sh = int(round(H * sw / W))
    g = np.stack([cv2.cvtColor(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    spread = np.percentile(g, 90, axis=0) - np.percentile(g, 10, axis=0)
    mask = (spread > 12).astype(np.uint8)
    pad = 40   # zero border so the clean-up below can't "grow" into the edges
    mask = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))   # cursor specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    mask = mask[pad:-pad, pad:-pad]
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return (0, 0, W, H)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    if w * h < 0.2 * sw * sh:          # implausible: keep the whole frame
        return (0, 0, W, H)
    s = W / sw
    x, y = int(x * s) + 2, int(y * s) + 2
    w, h = int(w * s) - 4, int(h * s) - 4
    w, h = min(w, W - x) // 2 * 2, min(h, H - y) // 2 * 2
    return (x, y, w, h)


def grass_info(frame_small_hsv):
    """Green mask + typical grass hue/brightness for this frame."""
    green = cv2.inRange(frame_small_hsv, (30, 40, 35), (90, 255, 255))
    px = frame_small_hsv[green > 0]
    if len(px) < 50:
        return green, 45.0, 160.0
    return green, float(np.median(px[:, 0])), float(np.percentile(px[:, 2], 95))


def pitch_top(green_small):
    """For every column, the y where the playing surface starts (the far
    touchline). Anything standing above that line is in the crowd/dug-out."""
    h, w = green_small.shape
    win = max(6, h // 12)
    g = (green_small > 0).astype(np.float32)
    cs = np.vstack([np.zeros((1, w), np.float32), np.cumsum(g, axis=0)])
    mean = (cs[win:] - cs[:-win]) / win          # mean of g[y:y+win]
    ok = mean > 0.7
    top = np.where(ok.any(axis=0), ok.argmax(axis=0), h).astype(np.float32)
    return median_filter(top, size=31, mode="nearest")   # smooth out players/lines


def shirt_feature(frame, box, grass_h, grass_v):
    """Average shirt colour (Lab) from the torso, ignoring grass pixels."""
    x1, y1, x2, y2 = box.astype(int)
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 14:
        return None
    crop = frame[y1 + int(0.18 * bh): y1 + int(0.50 * bh),
                 x1 + int(0.25 * bw): x2 - int(0.25 * bw)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = ((np.abs(hsv[..., 0].astype(np.int16) - grass_h) <= 9)
             & (hsv[..., 1] > 50) & (hsv[..., 2] <= grass_v + 15))
    keep = crop[~grass]
    if len(keep) < 8:
        return None
    lab = cv2.cvtColor(keep.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    L, a, b = np.median(lab.astype(np.float32), axis=0)
    return np.array([0.5 * L, a, b], np.float32)   # brightness counts half


def bgr_to_feature(bgr):
    L, a, b = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0]
    return np.array([0.5 * L, a, b], np.float32)


class TeamClassifier:
    """K-means on shirt colours -> two team clusters + 'other'."""

    def __init__(self, home_kit, away_kit):
        self.hints = [bgr_to_feature(KIT_BGR[home_kit]), bgr_to_feature(KIT_BGR[away_kit])]
        self.centroids = None
        self.limit = None

    def fit(self, feats):
        X = np.asarray(feats, np.float32)
        if len(X) < 30:
            return False
        km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
        sizes = np.bincount(km.labels_, minlength=3)
        # choose the pair of clusters that best matches (home kit, away kit)
        best, best_cost = None, 1e9
        for i in range(3):
            for j in range(3):
                if i == j or min(sizes[i], sizes[j]) < 0.12 * len(X):
                    continue
                cost = (np.linalg.norm(km.cluster_centers_[i] - self.hints[0])
                        + np.linalg.norm(km.cluster_centers_[j] - self.hints[1]))
                if cost < best_cost:
                    best, best_cost = (i, j), cost
        if best is None:
            return False
        self.centroids = km.cluster_centers_[list(best)].astype(np.float32)
        d = np.linalg.norm(X[:, None, :] - self.centroids[None], axis=2)
        near = d.min(axis=1)
        team_members = near[np.isin(km.labels_, best)]
        self.limit = float(max(14.0, 1.8 * np.percentile(team_members, 90)))
        return True

    def predict(self, feat):
        """0 = home, 1 = away, 2 = other (ref/keeper), -1 = unknown."""
        if feat is None or self.centroids is None:
            return -1
        d = np.linalg.norm(self.centroids - feat, axis=1)
        k = int(np.argmin(d))
        return k if d[k] <= self.limit else 2


# --------------------------------------------------------------------------
# Graphics
# --------------------------------------------------------------------------
def load_font(size, names=("DIN Condensed Bold.ttf",), index=0):
    for n in names:
        for d in ("/System/Library/Fonts/Supplemental", "/System/Library/Fonts",
                  "/Library/Fonts"):
            p = Path(d) / n
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size, index=index)
                except OSError:
                    pass
    return ImageFont.load_default()


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def paste_rgba(frame, rgba, x, y):
    """Alpha-blend a PIL RGBA image onto a BGR frame at (x, y)."""
    arr = np.asarray(rgba)
    h, w = arr.shape[:2]
    h, w = min(h, frame.shape[0] - y), min(w, frame.shape[1] - x)
    if h <= 0 or w <= 0:
        return
    arr = arr[:h, :w]
    a = arr[..., 3:4].astype(np.float32) / 255.0
    roi = frame[y:y + h, x:x + w].astype(np.float32)
    frame[y:y + h, x:x + w] = (arr[..., 2::-1] * a + roi * (1 - a)).astype(np.uint8)


class Hud:
    """The live panel in the top-right corner plus a small watermark."""

    def __init__(self, ow):
        self.s = ow / 1920.0
        s = self.s
        self.f_big = load_font(int(40 * s))
        self.f_mid = load_font(int(26 * s))
        self.f_small = load_font(int(19 * s), ("Avenir Next.ttc",), index=2)
        self.f_tiny = load_font(int(15 * s), ("Avenir Next.ttc",), index=5)
        self.home_c = hex_rgb(MATCH["home_draw"])
        self.away_c = hex_rgb(MATCH["away_draw"])
        self.other_c = hex_rgb(MATCH["other_draw"])
        self.cache_key, self.cache_img = None, None
        self.mark = self._watermark()

    def _watermark(self):
        s = self.s
        txt = "SOCCER-PLAYBOOK  ·  YOLO11 + BYTETRACK"
        img = Image.new("RGBA", (int(520 * s), int(34 * s)), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.text((img.width - 4, img.height // 2), txt, font=self.f_tiny,
               fill=(255, 255, 255, 150), anchor="rm")
        return img

    def panel(self, mode, poss, counts, show_poss=True):
        """mode: 'live' (tracking + stats), 'replay' (tracking only) or 'paused'.
        show_poss=False (highlights reels): just who is on screen, because
        possession added up over separate moments doesn't mean much."""
        key = (mode, None if poss is None else round(poss, 2), tuple(counts), show_poss)
        if key == self.cache_key:
            return self.cache_img
        s = self.s
        if not show_poss:
            return self._compact_panel(mode, counts, key)
        W, H = int(440 * s), int(156 * s)
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, W - 1, H - 1], radius=int(14 * s),
                            fill=(10, 14, 26, 205), outline=(255, 255, 255, 45))
        pad = int(18 * s)
        # status line
        dot, status = {"live": ((46, 230, 120), "LIVE TRACKING"),
                       "replay": ((255, 176, 46), "REPLAY  ·  STATS PAUSED"),
                       "paused": ((150, 150, 150), "TRACKING PAUSED  ·  CLOSE-UP / REPLAY"),
                       }[mode]
        r = int(6 * s)
        cy = int(24 * s)
        d.ellipse([pad, cy - r, pad + 2 * r, cy + r], fill=dot)
        d.text((pad + 3 * r, cy), status, font=self.f_small, fill=(235, 235, 240), anchor="lm")
        if mode == "live":
            d.text((W - pad, cy), "AI ANALYSIS", font=self.f_tiny,
                   fill=(160, 170, 190), anchor="rm")
        # team names + possession numbers
        y2 = int(64 * s)
        hp = 50 if poss is None else round(100 * poss)
        d.text((pad, y2), MATCH["home_short"], font=self.f_mid, fill=self.home_c, anchor="lm")
        d.text((W - pad, y2), MATCH["away_short"], font=self.f_mid, fill=self.away_c, anchor="rm")
        d.text((pad + int(58 * s), y2), "--" if poss is None else f"{hp}%", font=self.f_big,
               fill=(255, 255, 255), anchor="lm")
        d.text((W - pad - int(58 * s), y2), "--" if poss is None else f"{100 - hp}%",
               font=self.f_big, fill=(255, 255, 255), anchor="rm")
        d.text((W // 2, y2), "POSSESSION", font=self.f_tiny, fill=(160, 170, 190), anchor="mm")
        # possession bar
        by, bh = int(92 * s), int(10 * s)
        x0, x1 = pad, W - pad
        d.rounded_rectangle([x0, by, x1, by + bh], radius=bh // 2, fill=(60, 66, 84))
        if poss is not None:
            split = x0 + int((x1 - x0) * poss)
            if split - x0 > bh:
                d.rounded_rectangle([x0, by, split, by + bh], radius=bh // 2, fill=self.home_c)
            if x1 - split > bh:
                d.rounded_rectangle([split, by, x1, by + bh], radius=bh // 2, fill=self.away_c)
            d.rectangle([split - 1, by - 2, split + 1, by + bh + 2], fill=(255, 255, 255))
        # who is on screen
        y4 = int(130 * s)
        h_n, a_n, o_n = counts
        parts = [(f"{MATCH['home_short']} {h_n}", self.home_c),
                 (f"{MATCH['away_short']} {a_n}", self.away_c),
                 (f"REF/GK {o_n}", self.other_c)]
        d.text((pad, y4), "ON SCREEN", font=self.f_tiny, fill=(160, 170, 190), anchor="lm")
        x = pad + int(110 * s)
        for txt, col in parts:
            d.text((x, y4), txt, font=self.f_small, fill=col, anchor="lm")
            x += int(100 * s)
        self.cache_key, self.cache_img = key, img
        return img

    def _compact_panel(self, mode, counts, key):
        s = self.s
        W, H = int(440 * s), int(96 * s)
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, W - 1, H - 1], radius=int(14 * s),
                            fill=(10, 14, 26, 205), outline=(255, 255, 255, 45))
        pad = int(18 * s)
        dot, status = {"live": ((46, 230, 120), "LIVE TRACKING"),
                       "replay": ((255, 176, 46), "REPLAY"),
                       "paused": ((150, 150, 150), "TRACKING PAUSED"),
                       }[mode]
        r, cy = int(6 * s), int(24 * s)
        d.ellipse([pad, cy - r, pad + 2 * r, cy + r], fill=dot)
        d.text((pad + 3 * r, cy), status, font=self.f_small, fill=(235, 235, 240), anchor="lm")
        if mode != "paused":
            d.text((W - pad, cy), "ON SCREEN", font=self.f_tiny, fill=(160, 170, 190), anchor="rm")
        y = int(64 * s)
        cols = [(MATCH["home_short"], counts[0], self.home_c),
                (MATCH["away_short"], counts[1], self.away_c),
                ("REF/GK", counts[2], self.other_c)]
        x = pad
        for name, n, col in cols:
            d.text((x, y), name, font=self.f_mid, fill=col, anchor="lm")
            x += int(self.f_mid.getlength(name)) + int(10 * s)
            d.text((x, y), str(n), font=self.f_big, fill=(255, 255, 255), anchor="lm")
            x += int(self.f_big.getlength(str(n))) + int(34 * s)
        self.cache_key, self.cache_img = key, img
        return img

    def caption_img(self, label, text, colour):
        """Reel mode: a 'lower third' strip, e.g. [22'] ALDERWEIRELD SHOT - SAVED BY LLORIS."""
        key = (label, text, colour)
        if getattr(self, "_cap_key", None) == key:
            return self._cap_img
        s = self.s
        f_lab = load_font(int(34 * s))
        f_txt = load_font(int(21 * s), ("Avenir Next.ttc",), index=0)
        tw = int(f_txt.getlength(text))
        bw = int(f_lab.getlength(label)) + int(28 * s)
        W, H = bw + tw + int(36 * s), int(52 * s)
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, W - 1, H - 1], radius=int(10 * s), fill=(10, 14, 26, 215))
        d.rounded_rectangle([0, 0, bw, H - 1], radius=int(10 * s), fill=colour)
        d.text((bw // 2, H // 2), label, font=f_lab, fill=(255, 255, 255), anchor="mm")
        d.text((bw + int(18 * s), H // 2), text, font=f_txt, fill=(240, 240, 245), anchor="lm")
        self._cap_key, self._cap_img = key, img
        return img

    def draw(self, frame, mode, poss, counts, caption=None):
        p = self.panel(mode, poss, counts, show_poss=caption is None)
        m = int(28 * self.s)
        paste_rgba(frame, p, frame.shape[1] - p.width - m, m)
        paste_rgba(frame, self.mark, frame.shape[1] - self.mark.width - m,
                   frame.shape[0] - self.mark.height - int(12 * self.s))
        if caption:
            c = self.caption_img(*caption)
            paste_rgba(frame, c, m, frame.shape[0] - c.height - int(40 * self.s))


def card(ow, oh, lines, accent=True, top=0.36):
    """A full-screen title/end card (returns BGR array). accent: True for the
    two team colours, an (r, g, b) colour for one bar, or False for none."""
    s = ow / 1920.0
    img = Image.new("RGB", (ow, oh), (8, 12, 24))
    d = ImageDraw.Draw(img)
    # soft vertical gradient
    for y in range(oh):
        k = y / oh
        d.line([(0, y), (ow, y)], fill=(int(8 + 10 * k), int(12 + 16 * k), int(24 + 34 * k)))
    if accent:
        bw = int(ow * 0.18)
        cx = ow // 2
        ay = int(oh * (top - 0.06))
        left, right = ((hex_rgb(MATCH["home_draw"]), hex_rgb(MATCH["away_draw"]))
                       if accent is True else (accent, accent))
        d.rectangle([cx - bw, ay, cx, ay + int(6 * s)], fill=left)
        d.rectangle([cx, ay, cx + bw, ay + int(6 * s)], fill=right)
    y = int(oh * top)
    for text, size, colour, font_name, idx in lines:
        f = load_font(int(size * s), (font_name,), index=idx)
        d.text((ow // 2, y), text, font=f, fill=colour, anchor="mt")
        y += int(size * s * 1.35)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def write_card(writer, img, seconds, fps):
    n = int(round(seconds * fps))
    fade = max(1, int(0.4 * fps))
    for i in range(n):
        k = min(1.0, (i + 1) / fade, (n - i) / fade)
        writer.write((img * k).astype(np.uint8) if k < 1 else img)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def load_model():
    ml = ROOT / "yolo11s.mlpackage"
    if not ml.exists():
        try:   # one-off: convert for the Apple Neural Engine (much faster)
            YOLO(str(ROOT / "yolo11s.pt")).export(format="coreml", imgsz=[736, 1280],
                                                  half=True, nms=False)
        except Exception as e:  # noqa: BLE001
            print("CoreML export failed, using the normal model:", e)
    if ml.exists():
        return YOLO(str(ml), task="detect"), dict(imgsz=[736, 1280])
    import torch
    mps = torch.backends.mps.is_available()
    return YOLO(str(ROOT / "yolo11s.pt")), dict(
        imgsz=1280, device="mps" if mps else "cpu", half=mps)


def detect(model, kw, frame):
    r = model.predict(frame, conf=BALL_CONF, classes=[0, 32], verbose=False, **kw)[0]
    return sv.Detections.from_ultralytics(r)


def analyse_scene(frame):
    """Cheap per-frame checks on a quarter-size copy."""
    small = cv2.resize(frame, (frame.shape[1] // 4, frame.shape[0] // 4),
                       interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green, gh, gv = grass_info(hsv)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    # stewards' hi-vis vests are green-ish too, but much brighter than grass:
    # leave them out when finding where the pitch starts
    grass_only = cv2.bitwise_and(green, (hsv[..., 2] <= gv + 20).astype(np.uint8) * 255)
    return dict(green_ratio=float((green > 0).mean()), top=pitch_top(grass_only) * 4,
                grass_h=gh, grass_v=gv, hist=hist)


def find_scorebug(frames):
    """TV channels show a scoreboard ('scorebug') in a corner during live play
    and hide it during replays. Find it: a patch near the top of the screen that
    looks the same in most calibration frames and has detail (text, flags).
    Returns (x, y, w, h, template) or None if the footage has no scorebug."""
    # drop near-identical frames (e.g. a paused screen recording) so a frozen
    # picture can't masquerade as "always the same" scoreboard
    kept, prev = [], None
    for f in frames:
        tiny = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
        if prev is None or np.abs(tiny - prev).mean() >= 2:
            kept.append(f)
            prev = tiny
    frames = kept
    if len(frames) < 8:
        return None
    H, W = frames[0].shape[:2]
    band = int(0.22 * H)
    g = np.stack([cv2.cvtColor(f[:band], cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    med = np.median(g, axis=0)
    agree = (np.abs(g - med) < 18).mean(axis=0)           # same in most frames
    edges = cv2.Canny(med.astype(np.uint8), 60, 160)
    detail = cv2.dilate(edges, np.ones((9, 9), np.uint8)) > 0
    mask = ((agree > 0.6) & detail).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 25), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 0.002 * W * H or w < 0.08 * W or h < 0.02 * H:
            continue                                     # too small
        if w > 0.45 * W or h > 0.10 * H:
            continue                                     # too big to be a scoreboard
        if best is None or a > best[4]:
            best = (x, y, w, h, a)
    if best is None:
        return None
    x, y, w, h, _ = best
    bug = (x, y, w, h, med[y:y + h, x:x + w].copy())
    seen = np.mean([scorebug_score(f, bug) > 0.55 for f in frames])
    return bug if seen >= 0.5 else None


def scorebug_score(frame, bug):
    """How well the scorebug template matches this frame (1 = perfect)."""
    x, y, w, h, tmpl = bug
    pad = 6
    y0, x0 = max(0, y - pad), max(0, x - pad)
    roi = cv2.cvtColor(frame[y0:y + h + pad, x0:x + w + pad], cv2.COLOR_BGR2GRAY)
    if roi.shape[0] < h or roi.shape[1] < w:
        return 0.0
    return float(cv2.matchTemplate(roi.astype(np.float32), tmpl, cv2.TM_CCOEFF_NORMED).max())


def on_pitch(dets, top, oh):
    """Keep people whose feet are on the pitch and who are a sensible size."""
    if len(dets) == 0:
        return dets
    xy = dets.xyxy
    fx = np.clip(((xy[:, 0] + xy[:, 2]) / 2 / 4).astype(int), 0, len(top) - 1)
    bh = xy[:, 3] - xy[:, 1]
    keep = ((xy[:, 3] >= top[fx] - 0.10 * bh)
            & (bh > 0.025 * oh) & (bh < 0.55 * oh))
    return dets[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--crop", default="auto")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-cards", action="store_true")
    ap.add_argument("--moments", default=None)
    ap.add_argument("--radar", action="store_true")
    args = ap.parse_args()

    video = Path(args.video).expanduser().resolve()
    info = probe(video)
    start = max(0.0, args.start)
    dur = (info["duration"] - start) if args.duration is None else \
        min(args.duration, info["duration"] - start)
    if dur <= 0.5:
        sys.exit(f"Nothing to analyse: --start {start:.0f}s is at or past the end "
                 f"of the video ({info['duration']:.0f}s).")
    name = args.name or video.stem.replace(" ", "_")
    print(f"Video: {info['w']}x{info['h']} @ {info['fps']:.0f}fps, "
          f"{info['duration'] / 60:.1f} min, sound: {'yes' if info['audio'] else 'no'}")
    # segments: one window normally, or one per key moment in reel mode
    if args.moments:
        with open(args.moments, newline="", encoding="utf-8-sig") as fh:  # Excel-safe
            rows = list(csv.DictReader(fh))
        need = {"start_s", "duration_s", "label", "caption"}
        if rows and not need <= set(rows[0]):
            sys.exit(f"{args.moments} needs the columns {', '.join(sorted(need))}.")
        segments = []
        for r in sorted(rows, key=lambda r: float(r["start_s"])):
            s0 = max(0.0, float(r["start_s"]))
            d0 = min(float(r["duration_s"]), info["duration"] - s0)
            if d0 <= 0.5:
                continue
            prev = segments[-1] if segments else None
            if prev and s0 < prev["start"] + prev["dur"]:   # overlaps the previous clip:
                prev["dur"] = max(prev["dur"], s0 + d0 - prev["start"])   # one longer clip
                print(f"  note: {r['label']} overlaps {prev['label']}, so they share one clip")
                continue
            segments.append(dict(start=s0, dur=d0, label=r["label"], caption=r["caption"],
                                 team=r.get("team", "")))
        if not segments:
            sys.exit(f"No usable moments in {args.moments}.")
        print(f"Highlights reel: {len(segments)} moments, "
              f"{sum(g['dur'] for g in segments) / 60:.1f} min of footage, as '{name}'")
    else:
        segments = [dict(start=start, dur=dur, label=None, caption=None, team="")]
        print(f"Analysing {start:.0f}s -> {start + dur:.0f}s ({dur / 60:.1f} min) as '{name}'")
    reel = args.moments is not None

    # ---- 1. calibration frames -------------------------------------------
    print("Calibrating (crop + kit colours)...")
    per = max(3, 40 // len(segments))
    times = np.concatenate([np.linspace(g["start"] + 0.2, g["start"] + g["dur"] - 0.2, per)
                            for g in segments])
    samples = [f for f in (grab_frame(video, t, info["w"], info["h"]) for t in times)
               if f is not None]
    if args.crop == "auto":
        if len(samples) < 4:
            print("  WARNING: too few frames decoded to find the crop box; using the "
                  "whole picture (use --crop x,y,w,h to set it).")
        crop = find_crop(samples, info["w"], info["h"])
    elif args.crop == "none":
        crop = (0, 0, info["w"], info["h"])
    else:
        crop = tuple(int(v) for v in args.crop.split(","))
    cx, cy, cw, ch = crop
    ow = min(args.width, cw) // 2 * 2
    oh = int(round(ch * ow / cw / 2)) * 2
    print(f"  crop box: x={cx} y={cy} w={cw} h={ch}  ->  output {ow}x{oh}")

    model, kw = load_model()
    teams = TeamClassifier(MATCH["home_kit"], MATCH["away_kit"])
    feats = []
    small_samples = [cv2.resize(f[cy:cy + ch, cx:cx + cw], (ow, oh), interpolation=cv2.INTER_AREA)
                     for f in samples]
    bug = find_scorebug(small_samples)
    print(f"  TV scoreboard: {'found - frames without it count as replays' if bug else 'not found - replay check off'}")
    for f in small_samples:
        sc = analyse_scene(f)
        if sc["green_ratio"] < 0.30:
            continue
        d = detect(model, kw, f)
        d = on_pitch(d[(d.class_id == 0) & (d.confidence >= PERSON_CONF)], sc["top"], oh)
        for b in d.xyxy:
            ft = shirt_feature(f, b, sc["grass_h"], sc["grass_v"])
            if ft is not None:
                feats.append(ft)
    fitted = teams.fit(feats)
    print(f"  kit colours learned from {len(feats)} shirts: {'OK' if fitted else 'will learn on the fly'}")

    cal = None
    if args.radar:                           # top-down pitch map (see pitch_map.py)
        import pitch_map as pm
        if not pm.PITCH_MODEL.exists():
            sys.exit(f"--radar needs {pm.PITCH_MODEL} - see the README for the download.")
        cal = pm.Calibrator()
        bug_box = tuple(int(v) for v in bug[:4]) if bug is not None else None

        def grab_small(t):
            f = grab_frame(video, t, info["w"], info["h"])
            return None if f is None else cv2.resize(f[cy:cy + ch, cx:cx + cw], (ow, oh),
                                                     interpolation=cv2.INTER_AREA)

        def people_boxes(f):
            d = detect(model, kw, f)
            return d[(d.class_id == 0) & (d.confidence >= PERSON_CONF)].xyxy

        stem = re.sub(r"[^A-Za-z0-9]+", "_", video.stem).strip("_")
        pm.build_keyframes(cal, grab_small, people_boxes, info["duration"],
                           OUT_DIR / f"pitchmap_keyframes_{stem}_{ow}x{oh}.json",
                           scorebug=bug_box)
        n_mapped = 0
        team_bgr = [hex_rgb(MATCH[k])[::-1] for k in ("home_draw", "away_draw", "other_draw")] \
            + [(200, 200, 200)]

    # ---- outputs -----------------------------------------------------------
    OUT_DIR.mkdir(exist_ok=True)
    out_mp4 = OUT_DIR / f"broadcast_{name}.mp4"
    snap_dir = OUT_DIR / f"broadcast_{name}_frames"
    snap_dir.mkdir(exist_ok=True)
    tracks_f = open(OUT_DIR / f"broadcast_{name}_tracks.csv", "w", newline="")
    ball_f = open(OUT_DIR / f"broadcast_{name}_ball.csv", "w", newline="")
    tracks_w = csv.writer(tracks_f)
    ball_w = csv.writer(ball_f)
    tracks_w.writerow(["frame", "video_time_s", "shot", "track_id", "team", "x1", "y1",
                       "x2", "y2", "confidence", "has_ball", "pitch_x", "pitch_y"])
    ball_w.writerow(["frame", "video_time_s", "x", "y", "confidence", "pitch_x", "pitch_y"])
    team_names = {0: MATCH["home"], 1: MATCH["away"], 2: "other", -1: "unknown"}

    if reel and info["audio"]:
        print("  note: highlights reels are made without sound for now")
    writer = FrameWriter(out_mp4, ow, oh, args.fps,
                         (video, start, dur) if info["audio"] and not reel else None,
                         audio_delay=0.0 if args.no_cards else INTRO_SECONDS)
    cur = {"reader": None}

    def all_frames():
        """Frames of every segment in turn: (segment number, frame number, frame)."""
        for i, g in enumerate(segments):
            rd = FrameReader(video, g["start"], g["dur"], crop, args.fps, ow, oh,
                             info["w"], info["h"])
            cur["reader"] = rd
            for k, f in enumerate(rd):
                yield i, k, f
            rd.close()

    # ---- annotators ----------------------------------------------------------
    s = ow / 1920.0
    palette = sv.ColorPalette.from_hex([MATCH["home_draw"], MATCH["away_draw"],
                                        MATCH["other_draw"], "#C8C8C8"])
    ellipse = sv.EllipseAnnotator(color=palette, thickness=max(2, int(3 * s)))
    labels = sv.LabelAnnotator(color=palette,
                               text_color=sv.ColorPalette.from_hex(
                                   ["#FFFFFF", "#FFFFFF", "#111111", "#111111"]),
                               text_scale=0.42 * s * 1.4, text_thickness=1,
                               text_padding=int(4 * s) + 1, border_radius=int(4 * s),
                               text_position=sv.Position.BOTTOM_CENTER,
                               text_offset=(0, int(16 * s)))
    holder = sv.TriangleAnnotator(color=palette, base=int(20 * s), height=int(16 * s),
                                  position=sv.Position.TOP_CENTER, outline_thickness=2,
                                  outline_color=sv.Color.WHITE)
    ball_mark = sv.TriangleAnnotator(color=sv.Color.from_hex("#FFE14D"), base=int(22 * s),
                                     height=int(18 * s), position=sv.Position.TOP_CENTER,
                                     outline_thickness=2, outline_color=sv.Color.BLACK)
    hud = Hud(ow)

    if not args.no_cards:
        write_card(writer, card(ow, oh, [
            (MATCH["subtitle"], 30, (170, 185, 215), "Avenir Next.ttc", 2),
            (MATCH["title"], 120, (255, 255, 255), "DIN Condensed Bold.ttf", 0),
            (f"KEY MOMENTS  ·  {len(segments)} HIGHLIGHTS" if reel else
             "COMPUTER-VISION MATCH TRACKER", 34, (235, 235, 240), "Avenir Next.ttc", 0),
            ("YOLO11 player & ball detection  ·  ByteTrack IDs  ·  K-means kit colours",
             26, (150, 160, 185), "Avenir Next.ttc", 5),
        ]), INTRO_SECONDS, args.fps)

    # ---- 2-7. main loop ------------------------------------------------------
    # Tuned on the France-Belgium footage (30 s wide shot): needing 3 sightings
    # before giving an ID, and allowing looser box overlap for small fast players,
    # cut the number of IDs from 95 to 42 for the same ~13 people on screen.
    tracker = sv.ByteTrack(frame_rate=int(args.fps), lost_track_buffer=int(2 * args.fps),
                           minimum_consecutive_frames=3, minimum_matching_threshold=0.9,
                           track_activation_threshold=PERSON_CONF - 0.1)
    votes = {}
    poss_frames = np.zeros(2)
    last_team, last_touch_t = None, -1e9
    last_ball, last_ball_t = None, -1e9
    prev_hist = None
    shot_id = 0
    n_frames = n_live = n_ball = 0
    players_on_screen = []
    label_frames = {}               # (shot, track) -> frames seen as home/away/other
    late_feats, next_fit = [], 200
    bug_seen_t = 0.0
    stopped_early = False

    # Ctrl+C: finish the current frame cleanly, then wrap up (never mid-write)
    stop = {"flag": False}

    def _on_ctrl_c(*_):
        if not stop["flag"]:
            print("\nStopping after this frame - saving what has been done so far...")
        stop["flag"] = True

    old_handler = signal.signal(signal.SIGINT, _on_ctrl_c)
    total = sum(int(g["dur"] * args.fps) for g in segments)
    seg_now, shown = -1, []          # moments actually started (for the end card)
    snap_every = max(1, int(args.fps * max(10.0, total / args.fps / 12)))
    t0 = time.time()

    try:
        for seg_i, k_in_seg, frame in all_frames():
            if stop["flag"]:
                stopped_early = True
                break
            t = n_frames / args.fps                  # seconds of footage so far
            vt = segments[seg_i]["start"] + k_in_seg / args.fps   # seconds into the video
            if seg_i != seg_now:                     # a new moment starts
                seg_now = seg_i
                g = segments[seg_i]
                if reel and not args.no_cards:
                    team_c = (hex_rgb(MATCH["home_draw"]) if g["team"] == MATCH["home"] else
                              hex_rgb(MATCH["away_draw"]) if g["team"] == MATCH["away"] else
                              (200, 200, 200))
                    write_card(writer, card(ow, oh, [
                        (g["label"], 150, (255, 255, 255), "DIN Condensed Bold.ttf", 0),
                        (g["caption"], 40, (235, 235, 240), "Avenir Next.ttc", 2),
                        (g["team"].upper(), 26, team_c, "Avenir Next.ttc", 0),
                    ], accent=team_c, top=0.30), CHAPTER_SECONDS, args.fps)
                shown.append(seg_i)
                cut_now = True
                if seg_i > 0:
                    shot_id += 1
                tracker.reset()
                votes.clear()
                last_ball, last_team, prev_hist = None, None, None
                bug_seen_t = t                       # fresh start for the replay check
            else:
                cut_now = False
            sc = analyse_scene(frame)
            if prev_hist is not None and cv2.compareHist(
                    prev_hist, sc["hist"], cv2.HISTCMP_BHATTACHARYYA) > 0.35:
                shot_id += 1                          # camera cut: fresh IDs
                cut_now = True
                tracker.reset()
                votes.clear()
                last_ball = None
                last_team = None                      # possession doesn't carry over a cut
            prev_hist = sc["hist"]

            wide = sc["green_ratio"] >= 0.30          # enough pitch in view
            replay = False
            if bug is not None:                       # no scoreboard for 0.5 s = replay
                if scorebug_score(frame, bug) > 0.55:
                    bug_seen_t = t
                elif t - bug_seen_t > 0.5:
                    replay = True
            counts = [0, 0, 0]
            if wide:
                det = detect(model, kw, frame)
                raw = det[(det.class_id == 0) & (det.confidence >= PERSON_CONF)]
                people = on_pitch(raw, sc["top"], oh)
                raw_h = raw.xyxy[:, 3] - raw.xyxy[:, 1]
                if (len(people) and np.median(people.xyxy[:, 3] - people.xyxy[:, 1]) > 0.28 * oh) \
                        or (len(raw) and raw_h.max() > 0.45 * oh):
                    wide = False                      # close-up of a player
            Hpm = None
            if cal is not None:
                if wide:
                    Hpm, _, _ = cal.update(frame, raw.xyxy, t=vt, cut=cut_now, scorebug=bug_box)
                else:
                    cal.reset()
            # live = real play: drawn AND counted. Wide replays: drawn only.
            mode = ("replay" if replay else "live") if wide else "paused"
            live = mode == "live"
            if wide:
                n_live += live
                people = tracker.update_with_detections(people)
                team = np.full(len(people), 3, int)
                for k, (b, tid) in enumerate(zip(people.xyxy, people.tracker_id)):
                    ft = shirt_feature(frame, b, sc["grass_h"], sc["grass_v"])
                    if teams.centroids is None and ft is not None:
                        late_feats.append(ft)
                    p = teams.predict(ft)
                    v = votes.setdefault(int(tid), np.zeros(3))
                    v *= 0.97                         # old evidence fades
                    if p >= 0:
                        v[p] += 1
                    if v.sum() > 0.5:
                        team[k] = int(np.argmax(v))
                if teams.centroids is None and len(late_feats) >= next_fit:
                    late_feats = late_feats[-5000:]   # keep it quick
                    if not teams.fit(late_feats):
                        next_fit = len(late_feats) * 2
                people.class_id = team
                pitch_xy = None
                if Hpm is not None and len(people):
                    feet = np.c_[(people.xyxy[:, 0] + people.xyxy[:, 2]) / 2, people.xyxy[:, 3]]
                    pitch_xy = pm.to_pitch(Hpm, feet)
                    n_mapped += live

                # ball: best candidate, preferring one near the last position
                balls = det[det.class_id == 32]
                med_h = np.median(people.xyxy[:, 3] - people.xyxy[:, 1]) if len(people) else 80
                ball = None
                if len(balls):
                    xy = balls.xyxy
                    size = np.maximum(xy[:, 2] - xy[:, 0], xy[:, 3] - xy[:, 1])
                    ctr = np.c_[(xy[:, 0] + xy[:, 2]) / 2, (xy[:, 1] + xy[:, 3]) / 2]
                    col = np.clip((ctr[:, 0] / 4).astype(int), 0, len(sc["top"]) - 1)
                    okb = (size < 0.6 * med_h) & (ctr[:, 1] > sc["top"][col] - 0.12 * oh)
                    score = balls.confidence.copy()
                    if last_ball is not None and t - last_ball_t < 0.5:
                        dist = np.linalg.norm(ctr - last_ball, axis=1) / ow
                        score = score - 0.6 * np.minimum(1, dist / 0.15)
                    score[~okb] = -1
                    j = int(np.argmax(score))
                    if score[j] > 0:
                        ball = (ctr[j], xy[j], float(balls.confidence[j]))
                holder_idx = None
                if ball is not None:
                    last_ball, last_ball_t = ball[0], t
                    if live:
                        n_ball += 1
                        bp = pm.to_pitch(Hpm, ball[0][None])[0] if Hpm is not None else (None, None)
                        ball_w.writerow([n_frames, round(vt, 3), round(float(ball[0][0]), 1),
                                         round(float(ball[0][1]), 1), round(ball[2], 3),
                                         "" if bp[0] is None else round(float(bp[0]), 2),
                                         "" if bp[1] is None else round(float(bp[1]), 2)])
                    if len(people):
                        fx = (people.xyxy[:, 0] + people.xyxy[:, 2]) / 2
                        fy = people.xyxy[:, 3]
                        hh = people.xyxy[:, 3] - people.xyxy[:, 1]
                        rel = np.hypot(fx - ball[0][0], fy - ball[0][1]) / hh
                        j = int(np.argmin(rel))
                        if rel[j] < CONTROL_DIST:
                            if team[j] < 2:               # a team player has it
                                holder_idx = j
                                if live:
                                    last_team, last_touch_t = int(team[j]), t
                            elif live:                    # keeper/ref/unknown has it:
                                last_team = None          # credit nobody
                if live and last_team is not None and t - last_touch_t < POSSESSION_MEMORY:
                    poss_frames[last_team] += 1

                # draw
                if len(people):
                    ellipse.annotate(frame, people)
                    labels.annotate(frame, people, labels=[str(i) for i in people.tracker_id])
                    if holder_idx is not None:
                        holder.annotate(frame, people[np.array([holder_idx])])
                if ball is not None:
                    ball_mark.annotate(frame, sv.Detections(
                        xyxy=ball[1][None].astype(np.float32), class_id=np.array([0])))
                for k, tid in enumerate(people.tracker_id):
                    tm = int(team[k])
                    if tm < 3:
                        counts[tm] += 1
                    if not live:                      # replays: drawn, not recorded
                        continue
                    if tm < 3:
                        label_frames.setdefault((shot_id, int(tid)), np.zeros(3))[tm] += 1
                    x1, y1, x2, y2 = people.xyxy[k]
                    tracks_w.writerow([n_frames, round(vt, 3), shot_id, int(tid),
                                       team_names.get(tm if tm < 3 else -1),
                                       int(x1), int(y1), int(x2), int(y2),
                                       round(float(people.confidence[k]), 3),
                                       int(k == holder_idx),
                                       "" if pitch_xy is None else round(float(pitch_xy[k, 0]), 2),
                                       "" if pitch_xy is None else round(float(pitch_xy[k, 1]), 2)])
                if live:
                    players_on_screen.append(counts[0] + counts[1])

            poss = poss_frames[0] / poss_frames.sum() if poss_frames.sum() > 0 else None
            g = segments[seg_i]
            hud.draw(frame, mode, poss, counts,
                     caption=(g["label"], g["caption"],
                              hex_rgb(MATCH["home_draw"]) if g["team"] == MATCH["home"] else
                              hex_rgb(MATCH["away_draw"]) if g["team"] == MATCH["away"] else
                              (90, 96, 110)) if reel else None)
            if Hpm is not None and wide:
                pts = pitch_xy if pitch_xy is not None else np.zeros((0, 2))
                ball_m = pm.to_pitch(Hpm, ball[0][None])[0] if ball is not None else None
                rad = pm.radar(pts, [team_bgr[int(c)] for c in people.class_id],
                               size=(int(400 * s), int(259 * s)),
                               view_poly=pm.camera_view_polygon(Hpm, frame.shape[:2]),
                               ball=ball_m, highlight=holder_idx)
                m_ = int(28 * s)
                paste_rgba(frame, rad[..., [2, 1, 0, 3]], frame.shape[1] - rad.shape[1] - m_,
                           frame.shape[0] - rad.shape[0] - int(52 * s))
            writer.write(frame)
            if n_frames % snap_every == int(args.fps * 2):
                cv2.imwrite(str(snap_dir / f"t{vt:07.1f}s.jpg"), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
            n_frames += 1
            if n_frames % 100 == 0:
                el = time.time() - t0
                speed = n_frames / el
                eta = (total - n_frames) / max(speed, 1e-6)
                print(f"  {100 * n_frames / max(total, 1):5.1f}%  video {vt / 60:6.2f} min  "
                      f"{speed:5.1f} fps  ETA {eta / 60:5.1f} min", flush=True)
    finally:
        if cur["reader"] is not None:
            cur["reader"].close()
        tracks_f.close()
        ball_f.close()
    if not stopped_early and n_frames < 0.98 * total:
        print(f"  WARNING: only {n_frames} of ~{total} frames could be read - the output "
              f"is shorter than asked. ffmpeg said: "
              f"{(' | '.join(cur['reader'].errors[-3:]) if cur['reader'] else '') or 'nothing'}")

    # ---- summary + end card --------------------------------------------------
    poss = poss_frames[0] / poss_frames.sum() if poss_frames.sum() > 0 else None
    summary = dict(
        video=str(video.name), start_s=start, duration_s=round(n_frames / args.fps, 1),
        fps=args.fps, crop=list(map(int, crop)), output=str(out_mp4.name),
        frames=n_frames, live_tracking_pct=round(100 * n_live / max(n_frames, 1), 1),
        ball_found_pct_of_live=round(100 * n_ball / max(n_live, 1), 1),
        avg_outfield_players_on_screen=round(float(np.mean(players_on_screen)), 1)
        if players_on_screen else 0,
        possession_pct={MATCH["home"]: None if poss is None else round(100 * poss, 1),
                        MATCH["away"]: None if poss is None else round(100 - 100 * poss, 1)},
        # each tracked person counted once, under the team they were shown as most;
        # tracks shorter than 10 frames are ignored. IDs restart at every camera cut.
        player_tracks={nm: int(sum(1 for v in label_frames.values()
                                   if v.sum() >= 10 and int(np.argmax(v)) == k))
                       for k, nm in enumerate([MATCH["home"], MATCH["away"], "other"])},
        processing_fps=round(n_frames / max(time.time() - t0, 1e-6), 1),
    )
    if cal is not None:
        summary["radar_mapped_pct_of_live"] = round(100 * n_mapped / max(n_live, 1), 1)
    summary["stopped_early"] = stopped_early
    if reel:
        summary["start_s"] = None           # several windows, listed below
        summary["moments"] = [dict(moment=f"{segments[i]['label']} {segments[i]['caption']}",
                                   start_s=segments[i]["start"],
                                   duration_s=round(segments[i]["dur"], 1)) for i in shown]
    if reel and not args.no_cards:
        lines = [("KEY MOMENTS", 64, (255, 255, 255), "DIN Condensed Bold.ttf", 0)]
        done = [segments[i] for i in shown]
        fit = max(1, int((0.80 * oh / (ow / 1920.0) - 64 * 1.35 - 40 * 1.35 - 30 * 1.35)
                         // (24 * 1.35)))           # how many list lines fit on screen
        if len(done) > fit:                 # keep room for a "+ n more" line
            fit -= 1
        lines += [(f"{g['label']}   {g['caption']}", 24, (225, 228, 236), "Avenir Next.ttc", 5)
                  for g in done[:fit]]
        if len(done) > fit:
            lines.append((f"+ {len(done) - fit} MORE", 24, (160, 170, 190), "Avenir Next.ttc", 5))
        lines += [("", 10, (0, 0, 0), "Avenir Next.ttc", 0),
                  (MATCH["result"], 30, (255, 225, 77), "Avenir Next.ttc", 0)]
        write_card(writer, card(ow, oh, lines, top=0.14), OUTRO_SECONDS + 1, args.fps)
    elif not args.no_cards:
        ph = "--" if poss is None else f"{round(100 * poss)}%"
        pa = "--" if poss is None else f"{100 - round(100 * poss)}%"
        write_card(writer, card(ow, oh, [
            ("TRACKING SUMMARY", 34, (170, 185, 215), "Avenir Next.ttc", 2),
            (f"{MATCH['home_short']}  {ph}   ·   {pa}  {MATCH['away_short']}", 110,
             (255, 255, 255), "DIN Condensed Bold.ttf", 0),
            ("BALL POSSESSION (COMPUTER-VISION ESTIMATE)", 26, (150, 160, 185),
             "Avenir Next.ttc", 5),
            (f"Live tracking {summary['live_tracking_pct']}% of footage  ·  ball found in "
             f"{summary['ball_found_pct_of_live']}% of tracked frames  ·  "
             f"{summary['avg_outfield_players_on_screen']} players on screen on average",
             26, (210, 215, 225), "Avenir Next.ttc", 5),
            (MATCH["result"], 30, (255, 225, 77), "Avenir Next.ttc", 0),
        ]), OUTRO_SECONDS, args.fps)
    writer.close()
    (OUT_DIR / f"broadcast_{name}_summary.json").write_text(json.dumps(summary, indent=2))
    signal.signal(signal.SIGINT, old_handler)

    print("\nDone!")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nVideo:     {out_mp4}")
    print(f"Snapshots: {snap_dir}")


if __name__ == "__main__":
    main()
