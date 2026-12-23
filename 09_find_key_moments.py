"""
09_find_key_moments.py - find a match's big moments in your own video
=====================================================================

What it does, step by step (plain English):

  1. PICK     Uses StatsBomb's event data to choose the key moments: every goal,
              every shot a keeper saved, and the biggest chances (by xG). It
              keeps at least a few moments for each team.
  2. READ     Reads the TV scoreboard clock (e.g. "21:00") in your video every
              few seconds, using the Mac's built-in text recognition.
  3. MATCH    Lines each moment's match time up with the video time. This works
              even if the recording drifted (buffering, pauses), because it
              uses the clock reading closest to each moment.
  4. SAVE     Writes a list of moments (start time, length, caption) that
              script 08 turns into a highlights reel, plus a contact sheet of
              still frames so you can check each moment is the right one.

Usage (from the soccer-playbook folder):
  .venv/bin/python 09_find_key_moments.py videos/my_match.mov --match-id 8655 --name fra_bel

then make the reel:
  .venv/bin/python 08_broadcast_yolo.py videos/my_match.mov --moments outputs/key_moments_fra_bel.csv --name fra_bel_highlights

Options:
  --top 10            how many moments to keep
  --min-per-team 4    make sure each team gets at least this many
  --every 10          read the clock every N seconds of video

Needs a Mac (the clock reading uses Apple's Vision text recognition; the small
helper in tools/read_text.swift is compiled automatically the first time).
"""

import argparse
import csv
import importlib
import json
import re
import subprocess
import sys
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import sb_data  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
bc = importlib.import_module("08_broadcast_yolo")   # reuse its video helpers

BEFORE, AFTER = 12, 8            # seconds of video around each moment
GOAL_BEFORE, GOAL_AFTER = 15, 25  # goals get longer (build-up + celebration)
PARTICLES = {"de", "van", "der", "di", "da", "le", "la", "dos", "del"}


# --------------------------------------------------------------------------
# 1. Pick the moments from StatsBomb
# --------------------------------------------------------------------------
def short_name(full):
    """'Kevin De Bruyne' -> 'De Bruyne', 'Hugo Lloris' -> 'Lloris'."""
    parts = str(full).split()
    if len(parts) >= 3 and parts[-2].lower() in PARTICLES:
        return " ".join(parts[-2:])
    return parts[-1] if parts else "?"


# when each period's clock stops (minutes): 1st half, 2nd half, extra time 1 and 2
PERIOD_END = {1: 45, 2: 90, 3: 105, 4: 120}


def minute_label(period, minute, second):
    """Football-style minute: 20:15 is the 21st minute -> "21'"; added time -> "90+3'"."""
    m = minute + 1
    end = PERIOD_END.get(period)
    if end and m > end:
        return f"{end}+{m - end}'"
    return f"{m}'"


def window(kind):
    """Seconds of video before/after a moment."""
    return (GOAL_BEFORE, GOAL_AFTER) if kind == "goal" else (BEFORE, AFTER)


def pick_moments(match_id, top, min_per_team):
    ev = sb_data.load_events(match_id)
    ev = ev[ev["period"] <= 4]                    # leave out a penalty shoot-out
    lu = sb_data.load_lineups(match_id)
    names = {int(r.player_id): short_name(r.player) for r in lu.itertuples()}
    teams = list(dict.fromkeys(lu["team"]))
    other = {teams[0]: teams[1], teams[1]: teams[0]}
    shots = ev[ev["type.name"] == "Shot"]
    saves = ev[(ev["type.name"] == "Goal Keeper")
               & ev["goalkeeper.type.name"].isin(["Shot Saved", "Penalty Saved",
                                                   "Shot Saved to Post", "Shot Saved Off Target"])]

    # every goal, with the team it counts for (own goals count for the opponent)
    scored = [(int(r["period"]), r["minute"] * 60 + r["second"], r["team.name"])
              for r in shots[shots["shot.outcome.name"] == "Goal"].to_dict("records")]
    scored += [(int(r["period"]), r["minute"] * 60 + r["second"], r["team.name"])
               for r in ev[ev["type.name"] == "Own Goal For"].to_dict("records")]

    def score_line(period, clock):
        so_far = [t for p, c, t in scored if (p, c) <= (period, clock)]
        return (f"{teams[0].upper()} {so_far.count(teams[0])}–"
                f"{so_far.count(teams[1])} {teams[1].upper()}")

    def moment(r, team, kind, xg, importance, caption):
        return dict(period=int(r["period"]), minute=int(r["minute"]), second=int(r["second"]),
                    team=team, kind=kind, xg=round(xg, 3), importance=importance,
                    caption=caption,
                    label=minute_label(int(r["period"]), int(r["minute"]), int(r["second"])))

    moments = []
    for s in shots.to_dict("records"):
        outcome, xg = s["shot.outcome.name"], float(s["shot.statsbomb_xg"])
        who = names.get(int(s["player.id"]), "?").upper()
        what = ("PENALTY" if s.get("shot.type.name") == "Penalty" else
                "HEADER" if s["shot.body_part.name"] == "Head" else "SHOT")
        clock = s["minute"] * 60 + s["second"]
        if outcome == "Goal":
            caption = f"GOAL!  {who} {what}  ·  {score_line(s['period'], clock)}"
            kind, importance = "goal", 10.0
        elif outcome == "Saved":
            keeper = saves[(saves["period"] == s["period"])
                           & ((saves["minute"] * 60 + saves["second"] - clock).abs() <= 3)]
            kname = names.get(int(keeper["player.id"].iloc[0]), "") if len(keeper) else ""
            caption = f"{who} {what}  ·  SAVED BY {kname.upper()}" if kname else f"{who} {what}  ·  SAVED"
            kind, importance = "save", xg + 0.10   # a save is a highlight in itself
        else:
            nice = {"Off T": "OFF TARGET", "Wayward": "OFF TARGET", "Blocked": "BLOCKED",
                    "Post": "HITS THE POST"}.get(outcome, str(outcome).upper())
            caption = f"{who} {what}  ·  {nice}"
            kind, importance = "chance", xg
        moments.append(moment(s, s["team.name"], kind, xg, importance, caption))
    for r in ev[ev["type.name"] == "Own Goal Against"].to_dict("records"):
        who = names.get(int(r["player.id"]), "?").upper()
        gainer = other.get(r["team.name"], r["team.name"])
        clock = r["minute"] * 60 + r["second"]
        moments.append(moment(r, gainer, "goal", 0.0, 10.0,
                              f"OWN GOAL!  {who}  ·  {score_line(r['period'], clock)}"))

    # keep the best, but make sure each team gets a fair share, and skip a
    # moment whose clip would overlap one already chosen (rebounds, scrambles)
    def clashes(m, chosen):
        t = m["minute"] * 60 + m["second"]
        for c in chosen:
            if c["period"] == m["period"]:
                gap = abs(c["minute"] * 60 + c["second"] - t)
                if gap < sum(window(m["kind"])) or gap < sum(window(c["kind"])):
                    return True
        return False

    moments.sort(key=lambda m: -m["importance"])
    chosen = []
    for team in teams:
        mine = 0
        for m in moments:
            if mine >= min_per_team:
                break
            if m["team"] == team and not clashes(m, chosen):
                chosen.append(m)
                mine += 1
    for m in moments:
        if len(chosen) >= top:
            break
        if m not in chosen and not clashes(m, chosen):
            chosen.append(m)
    chosen.sort(key=lambda m: (m["period"], m["minute"], m["second"]))
    return chosen, teams


# --------------------------------------------------------------------------
# 2. Read the TV clock across the video
# --------------------------------------------------------------------------
def ocr_tool():
    """Compile the tiny macOS text-recognition helper once (needs Xcode tools)."""
    exe = ROOT / "data" / "read_text"
    src = ROOT / "tools" / "read_text.swift"
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        exe.parent.mkdir(exist_ok=True)
        print("  compiling the clock reader (one-off, ~40 s)...")
        r = subprocess.run(["swiftc", "-O", str(src), "-o", str(exe)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit("Couldn't build the clock reader. It needs a Mac with Xcode's command "
                     "line tools (run: xcode-select --install).\n" + r.stderr[-500:])
    return exe


def read_clocks(video, info, every):
    """Returns a list of (video_seconds, clock_seconds) readings."""
    # where is the scoreboard? (same calibration as script 08, at full size)
    probe_t = np.linspace(5, info["duration"] - 5, 40)
    raw = [f for f in (bc.grab_frame(video, t, info["w"], info["h"]) for t in probe_t)
           if f is not None]
    cx, cy, cw, ch = bc.find_crop(raw, info["w"], info["h"])
    bug = bc.find_scorebug([f[cy:cy + ch, cx:cx + cw] for f in raw])
    if bug is None:
        sys.exit("Couldn't find a TV scoreboard in this video, so the clock can't be read.")
    bx, by, bw, bh, _ = bug
    x0, y0 = max(0, cx + bx - 8), max(0, cy + by - 6)
    x1, y1 = min(info["w"], cx + bx + bw + 8), min(info["h"], cy + by + bh + 6)
    print(f"  scoreboard at x={x0}-{x1}, y={y0}-{y1}")

    times = np.arange(2.0, info["duration"] - 1, every)
    tmp = Path(tempfile.mkdtemp(prefix="clock_"))

    def grab(t):
        f = bc.grab_frame(video, t, info["w"], info["h"])
        if f is None:
            return None
        crop = cv2.resize(f[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        p = tmp / f"{t:09.2f}.png"
        cv2.imwrite(str(p), crop)
        return p

    print(f"  reading the clock at {len(times)} points (every {every:g} s)...")
    with ThreadPoolExecutor(6) as pool:
        paths = [p for p in pool.map(grab, times) if p is not None]
    r = subprocess.run([str(ocr_tool())], input="\n".join(map(str, paths)) + "\n",
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("The clock reader failed:\n" + r.stderr[-500:])
    readings = []
    for line in r.stdout.splitlines():
        path, _, text = line.partition("\t")
        found = [int(mm) * 60 + int(ss) for mm, ss in
                 re.findall(r"(\d{1,3})\s*[:.]\s*(\d{2})", text) if int(ss) < 60]
        if found:
            # the biggest time is the match clock (an added-time counter such
            # as "+2:22" can sit next to it)
            readings.append((float(Path(path).stem), max(found)))
    for p in paths:
        p.unlink()
    tmp.rmdir()
    return sorted(readings)


def split_halves(readings):
    """Label each reading with its period (1st/2nd half, extra time 1/2) and drop
    misreads.

    TV clocks stop at 45:00 during first-half added time (and at 90:00, 105:00
    later), so a new period starts when the clock moves on from a frozen 45:00,
    or when it drops back to 45:xx after having shown a later time."""
    if not readings:
        return []
    vt = np.array([r[0] for r in readings])
    cl = np.array([r[1] for r in readings])
    # misreads: a clock value far from its neighbours' values
    keep = np.array([abs(cl[i] - np.median(cl[max(0, i - 2):i + 3])) <= 60
                     for i in range(len(cl))])
    vt, cl = vt[keep], cl[keep]
    period = np.ones(len(cl), int)
    p, start = 1, 0
    for i in range(1, len(cl)):
        if p >= 4:
            break
        edge = PERIOD_END[p] * 60
        frozen_before = cl[i - 1] == edge and (i < 2 or cl[i - 2] == edge)
        restarted = edge < cl[i] <= edge + 120 and frozen_before
        dropped_back = edge <= cl[i] <= edge + 120 and cl[start:i].max() > cl[i] + 10 \
            and cl[start:i].max() > edge
        if restarted or dropped_back:
            p, start = p + 1, i
            period[i:] = p
    return list(zip(vt, cl, period))


def video_time(readings, period, clock_s, slack=40):
    """Video time of a match-clock moment, from the nearest clock reading.
    Returns None if the video doesn't seem to contain that moment."""
    same = [(v, c) for v, c, p in readings if p == period]
    if not same:
        return None
    cap = PERIOD_END.get(period, 999) * 60
    if clock_s >= cap:
        # added time: the TV clock sits at 45:00 / 90:00, so count on from the
        # moment it got there (estimated from the last reading before it) -
        # but only as far as the frozen clock is actually seen in the video
        before = [(v, c) for v, c in same if c < cap]
        frozen = [v for v, c in same if c == cap]
        if before and frozen:
            v, c = before[-1]
            t = v + (cap - c) + (clock_s - cap)
            return t if t <= frozen[-1] + slack else None
    c = min((c for _, c in same), key=lambda x: abs(x - clock_s))
    if abs(c - clock_s) > 90:                        # no reading close enough
        return None
    # if the clock sat still for a while (stream stalled), use the end of the
    # stall for later moments and the start of it for earlier ones
    at_c = [v for v, cc in same if cc == c]
    v = at_c[-1] if clock_s > c else at_c[0]
    return v + (clock_s - c)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--match-id", type=int, required=True)
    ap.add_argument("--name", default="match")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-per-team", type=int, default=4)
    ap.add_argument("--every", type=float, default=10.0)
    ap.add_argument("--reread", action="store_true", help="read the clock again")
    args = ap.parse_args()

    video = Path(args.video).expanduser().resolve()
    info = bc.probe(video)
    print(f"Video: {info['duration'] / 60:.1f} min")

    print("1. Picking key moments from StatsBomb...")
    moments, teams = pick_moments(args.match_id, args.top, args.min_per_team)
    print(f"   {len(moments)} moments ({teams[0]} v {teams[1]})")

    print("2. Reading the TV clock...")
    OUT_DIR.mkdir(exist_ok=True)
    cache = OUT_DIR / f"key_moments_{args.name}_clock.csv"
    meta_file = cache.with_suffix(".json")
    st = video.stat()
    meta = dict(video=str(video), size=st.st_size, mtime=int(st.st_mtime), every=args.every)
    same_video = meta_file.exists() and json.loads(meta_file.read_text()) == meta
    if cache.exists() and same_video and not args.reread:
        with open(cache) as fh:
            raw = [(float(r["video_s"]), int(r["clock_s"])) for r in csv.DictReader(fh)]
        print(f"   using the {len(raw)} saved clock readings in {cache.name} (--reread to redo)")
    else:
        raw = read_clocks(video, info, args.every)
        if not raw:
            sys.exit("   No clock readings at all - is the TV scoreboard visible in this video?")
        with open(cache, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["video_s", "clock_s"])
            w.writerows(raw)
        meta_file.write_text(json.dumps(meta))
    readings = split_halves(raw)
    for p, nm in [(2, "second half"), (3, "extra time"), (4, "second period of extra time")]:
        first = [v for v, c, pp in readings if pp == p]
        if first:
            print(f"   {nm} starts at video {first[0] / 60:.1f} min")
    print(f"   {len(readings)} good clock readings")

    print("3. Matching moments to the video...")
    rows, sheet = [], []
    for m in moments:
        t = video_time(readings, m["period"], m["minute"] * 60 + m["second"],
                       slack=args.every + 30)
        if t is None or t < 0 or t > info["duration"] - 1:
            print(f"   {m['label']:>6} {m['caption']}  -> NOT FOUND in the video, skipped")
            continue
        before, after = window(m["kind"])
        start = max(0.0, t - before)
        dur = min(before + after, info["duration"] - start)
        rows.append(dict(label=m["label"], caption=m["caption"], team=m["team"], kind=m["kind"],
                         xg=m["xg"], period=m["period"],
                         match_clock=f"{m['minute']}:{m['second']:02d}",
                         event_video_s=round(t, 1), start_s=round(start, 1),
                         duration_s=round(dur, 1)))
        print(f"   {m['label']:>6} {m['caption']:<48} video {t / 60:5.1f} min")
        f = bc.grab_frame(video, t, info["w"], info["h"])
        if f is not None:
            f = cv2.resize(f, (480, int(480 * info["h"] / info["w"])))
            plain = m["caption"].replace("·", "-").replace("–", "-")  # OpenCV can't draw these
            cv2.putText(f, f"{m['label']} {plain[:40]}", (6, f.shape[0] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
            sheet.append(f)

    out_csv = OUT_DIR / f"key_moments_{args.name}.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["label"])
        w.writeheader()
        w.writerows(rows)
    if sheet:
        while len(sheet) % 3:
            sheet.append(np.zeros_like(sheet[0]))
        grid = np.vstack([np.hstack(sheet[i:i + 3]) for i in range(0, len(sheet), 3)])
        cv2.imwrite(str(OUT_DIR / f"key_moments_{args.name}_check.jpg"), grid,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"\nSaved {len(rows)} moments to {out_csv}")
    print(f"Check sheet: {OUT_DIR / f'key_moments_{args.name}_check.jpg'}")
    print(f"Next: .venv/bin/python 08_broadcast_yolo.py \"{args.video}\" "
          f"--moments {out_csv.relative_to(ROOT)} --name {args.name}_highlights")


if __name__ == "__main__":
    main()
