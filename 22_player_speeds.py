"""
Step 22 - How fast did the players run? (from the tracked TV picture)

Run:  python 22_player_speeds.py            (after scripts 08 --radar and the names list)

Script 08 turns every box into a spot on the pitch in metres, 25 times a second, and
outputs/player_names_<match>.csv says who is in the box. Speed is how fast that spot moves.

  best second    the fastest one-second stretch (a straight line fitted through 25 frames)
  held           the fastest three-second stretch, which a blip can't fake

THE CAMERA PROBLEM.  When the TV camera swings, the pitch map wobbles a little, and every
player on screen seems to speed up at the same moment. So for each player, the sudden change
that everyone ELSE shares at that instant is taken off.

HOW GOOD?  On nine runs with the ball in the first six clips, the average speed was
typically within 4 to 5 km/h of StatsBomb's own distance and time (Griezmann's long run in
the 36' counter: 23.5 against 22.9). A player's top speed is missed if he is off screen or
hidden at that moment: Mbappé is untracked for two seconds of the 90+3' counter.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
FPS = 25


def load_script(fname, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s13 = load_script("13_space_control_video.py", "s13")


def velocity(z, half):
    """Metres a second along and across the pitch: a line fitted through `half` seconds each side."""
    t, xy = z["video_time_s"].to_numpy(), z[["pitch_x", "pitch_y"]].to_numpy()
    out = np.full((len(t), 2), np.nan)
    for i in range(len(t)):
        k = np.abs(t - t[i]) <= half + 1e-6
        if k.sum() >= half * 2 * FPS * 0.6 and t[k].min() <= t[i] - half * 0.7 and t[k].max() >= t[i] + half * 0.7:
            out[i] = np.polyfit(t[k] - t[i], xy[k], 1)[0]
    return pd.DataFrame(out, columns=["vx", "vy"], index=np.round(t, 3))


def speeds(g, start):
    """Best second and best three seconds for each named player of one clip."""
    players = {n: z.sort_values("confidence").drop_duplicates("video_time_s", keep="last").sort_values("video_time_s")
               for n, z in g.groupby("name") if len(z) >= 3 * FPS}
    fast = {n: velocity(z, 0.5) for n, z in players.items()}
    slow = {n: velocity(z, 1.5) for n, z in players.items()}
    jump = {c: pd.DataFrame({n: fast[n][c] - slow[n][c] for n in players}) for c in ("vx", "vy")}
    rows = {}
    for n in players:
        others = [p for p in players if p != n]
        v = {}
        for c in ("vx", "vy"):
            shared = jump[c][others].median(axis=1).where(jump[c][others].notna().sum(axis=1) >= 5)
            v[c] = fast[n][c] - shared.reindex(fast[n].index)
        one = (np.hypot(v["vx"], v["vy"]) * 3.6).dropna()
        three = (np.hypot(slow[n]["vx"], slow[n]["vy"]) * 3.6).dropna()
        if len(one) and len(three):
            rows[n] = dict(best=round(float(one.max())), held=round(float(three.max())), at=round(float(one.idxmax() - start), 1))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="fra_bel")
    ap.add_argument("--match-id", type=int, default=8655)
    ap.add_argument("--timings", nargs="+", default=["36'", "90+3'"], help="which clips (their labels)")
    args = ap.parse_args()
    tracks = OUT_DIR / f"broadcast_{args.name}_tactics_tracks.csv"
    moments = json.loads((OUT_DIR / f"broadcast_{args.name}_tactics_summary.json").read_text())["moments"]
    tr = s13.add_names(pd.read_csv(tracks), moments, s13.names_file(tracks), args.match_id)
    tr = tr[tr["pitch_x"].notna() & tr["name"].ne("") & tr["team"].isin([s13.MATCH["home"], s13.MATCH["away"]])]
    out = []
    for m in moments:
        label = m["moment"].split(" ")[0]
        if label not in args.timings:
            continue
        g = tr[tr["video_time_s"].between(m["start_s"] - 0.001, m["start_s"] + m["duration_s"])]
        team = g.groupby("name")["team"].agg(lambda s: s.mode()[0])
        rows = [dict(player=n, team=team[n], **v) for n, v in speeds(g, m["start_s"]).items()]
        rows.sort(key=lambda r: -r["best"])
        out.append(dict(label=label, players=rows))
        print(f"\n{m['moment']}\n{pd.DataFrame(rows).to_string(index=False)}")
    (OUT_DIR / f"player_speeds_{args.name}.json").write_text(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
