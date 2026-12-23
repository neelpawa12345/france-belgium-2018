"""
Step 17 - How fast was the ball moving? YOLO ball tracking v StatsBomb.

Run:  python 17_ball_speed.py outputs/broadcast_fra_bel_tactics_ball.csv
          outputs/broadcast_fra_bel_radar_ball.csv outputs/broadcast_fra_bel_2nd_half_ball.csv
          --clock outputs/key_moments_fra_bel_clock.csv --match-id 8655 --name fra_bel

Script 08 --radar saved where YOLO saw the ball, in metres on the pitch. Speed is
distance over time, but one bad position gives a silly speed, so:

  1. A speed is only measured where the ball moves in a clean straight line for
     about half a second (a line is fitted; the points must sit within 0.6 m of it).
  2. Each StatsBomb pass is looked up in the video (same moment, same place, same
     direction). StatsBomb gives its own average speed: pass length / duration.
  3. Comparing the two, pass by pass, shows how far the YOLO speeds can be trusted.

Only passes along the GROUND are used. The camera maths assumes the ball is on the
grass, so a ball in the air appears in the wrong place and its speed is wrong too.
For shots, StatsBomb's distance / duration is used instead.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import TEAM
from sb_data import load_events, load_lineups

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
L, W = 105.0, 68.0
BG, TEAM_COLOUR, OPP_COLOUR = "#1d1f24", "#3D7BFF", "#FF3B4E"


def load_script(fname, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


km = load_script("09_find_key_moments.py", "km")
s11 = load_script("11_video_formations.py", "s11")


def straight_runs(path, window=0.5, max_gap=0.25, max_off=0.6):
    """Half-second windows where the ball moves in a clean straight line."""
    b = pd.read_csv(path).dropna(subset=["pitch_x", "pitch_y"]).sort_values("video_time_s")
    t, xy = b["video_time_s"].to_numpy(), b[["pitch_x", "pitch_y"]].to_numpy()
    rows = []
    for i in range(len(t)):
        j = np.searchsorted(t, t[i] + window + 1e-6)
        tt, p = t[i:j], xy[i:j]
        if len(tt) < 3 or tt[-1] - tt[0] < 0.35 or np.diff(tt).max() > max_gap:
            continue
        A = np.c_[tt - tt.mean(), np.ones(len(tt))]
        k, *_ = np.linalg.lstsq(A, p, rcond=None)
        off = np.sqrt(((p - A @ k) ** 2).sum(axis=1).mean())
        v = k[0]
        if off <= max_off and np.hypot(*v) * (tt[-1] - tt[0]) >= 2:
            rows.append((tt.mean(), *k[1], *v, np.hypot(*v) * 3.6))
    return pd.DataFrame(rows, columns=["t", "x", "y", "vx", "vy", "kmh"])


def air_times(match_id, clock_csv):
    """Video times when StatsBomb says the ball was in the air (high or low passes, shots)."""
    c = pd.read_csv(clock_csv)
    readings = km.split_halves(list(zip(c["video_s"], c["clock_s"])))
    e = load_events(match_id)
    e = e[(e["period"] <= 2) & (e["pass.height.name"].isin(["High Pass", "Low Pass"]) | (e["type.name"] == "Shot"))]
    out = []
    for r in e[["period", "minute", "second", "duration"]].itertuples(index=False):
        v = km.video_time(readings, int(r.period), r.minute * 60 + r.second)
        if v is not None:
            out.append((v - 0.6, v + (r.duration if r.duration == r.duration else 0) + 0.6))
    return out


def live_speed(ball_csv, air=(), half=0.2, max_off=0.5, too_fast=75):
    """Ball position and speed for every frame YOLO saw it: {video time: dict}.
    The speed is a straight-line fit over the 0.4 s around the frame. It is None when the
    points don't line up, or when the ball was in the air: StatsBomb says so, or the run
    of frames goes over 75 km/h (a falling ball seems to speed up; the fastest ground pass
    YOLO and StatsBomb agreed on in France v Belgium was under 60)."""
    b = pd.read_csv(ball_csv).sort_values("video_time_s")
    m = b.dropna(subset=["pitch_x", "pitch_y"])
    t, xy = m["video_time_s"].to_numpy(), m[["pitch_x", "pitch_y"]].to_numpy()
    out = {}
    for r in b.itertuples():
        v = None
        flying = any(a <= r.video_time_s <= z for a, z in air)
        i, j = np.searchsorted(t, [r.video_time_s - half - 1e-6, r.video_time_s + half + 1e-6])
        if not flying and j - i >= 5 and t[j - 1] - t[i] >= 0.24:
            A = np.c_[t[i:j] - t[i:j].mean(), np.ones(j - i)]
            k, *_ = np.linalg.lstsq(A, xy[i:j], rcond=None)
            if np.sqrt(((xy[i:j] - A @ k) ** 2).sum(axis=1).mean()) <= max_off:
                v = float(np.hypot(*k[0]) * 3.6)
        out[round(r.video_time_s, 3)] = dict(x=r.x, y=r.y, px=r.pitch_x, py=r.pitch_y, kmh=v, air=flying)
    # steady the read-out: the middle value of the last five frames
    keys = sorted(out)
    raw = [out[k]["kmh"] for k in keys]
    for n, k in enumerate(keys):
        near = [raw[q] for q in range(max(0, n - 2), min(len(keys), n + 3)) if raw[q] is not None and abs(keys[q] - k) < 0.13]
        out[k]["kmh"] = float(np.median(near)) if raw[n] is not None and len(near) >= 3 else None
    run = []
    for n, k in enumerate(keys + [None]):
        if k is not None and out[k]["kmh"] is not None and (not run or k - run[-1] < 0.13):
            run.append(k)
            continue
        if run and max(out[q]["kmh"] for q in run) > too_fast:
            for q in run:
                out[q]["kmh"] = None
        run = [k] if k is not None and out[k]["kmh"] is not None else []
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ball", nargs="+", help="broadcast_<name>_ball.csv files from script 08 --radar")
    ap.add_argument("--clock", required=True)
    ap.add_argument("--match-id", type=int, default=8655)
    ap.add_argument("--name", default="fra_bel")
    args = ap.parse_args()

    runs = pd.concat([straight_runs(p) for p in args.ball], ignore_index=True)
    c = pd.read_csv(args.clock)
    readings = km.split_halves(list(zip(c["video_s"], c["clock_s"])))
    # which team defends the left-hand goal in each half (from the player tracks)
    tr = pd.concat([pd.read_csv(str(p).replace("_ball.csv", "_tracks.csv")).assign(src=i)
                    for i, p in enumerate(args.ball)]).dropna(subset=["pitch_x"]).reset_index(drop=True)
    tr["frame"] += tr["src"] * 10_000_000
    _, tr["period"] = s11.match_clock(tr["video_time_s"], args.clock)
    teams = [x for x in tr["team"].value_counts().index if x not in ("other", "unknown")][:2]
    teams.sort(key=lambda x: x != TEAM)
    left = {p: s11.team_defending_left(g[g["team"].isin(teams)], teams)[0] for p, g in tr.groupby("period")}

    e = load_events(args.match_id)
    e = e[e["period"] <= 2]
    nick = {int(r.player_id): km.short_name(r.player).split("-")[0] for r in load_lineups(args.match_id).itertuples()}
    size = np.array([L / 120, W / 80])
    rows = []
    passes = e[(e["type.name"] == "Pass") & (e["pass.height.name"] == "Ground Pass") & (e["duration"] >= 0.3)]
    for _, r in passes.iterrows():
        a, b = np.array(r["location"][:2]) * size, np.array(r["pass.end_location"][:2]) * size
        dist = np.hypot(*(b - a))
        if dist < 6:
            continue
        if left.get(int(r["period"])) != r["team.name"]:       # this team attacks right to left
            a, b = np.array([L, W]) - a, np.array([L, W]) - b
        v0 = km.video_time(readings, int(r["period"]), r["minute"] * 60 + r["second"])
        if v0 is None:
            continue
        near = runs[runs["t"].between(v0 - 1.5, v0 + r["duration"] + 1.5)]
        if near.empty:
            continue
        u = (b - a) / dist
        p, v = near[["x", "y"]].to_numpy() - a, near[["vx", "vy"]].to_numpy()
        along = p @ u
        side = np.abs(p[:, 0] * u[1] - p[:, 1] * u[0])
        turn = (v @ u) / np.hypot(v[:, 0], v[:, 1])
        ok = (along > -4) & (along < dist + 4) & (side < 5) & (turn > np.cos(np.radians(20)))
        if not ok.any():
            continue
        rows.append(dict(minute=int(r["minute"]) + 1, team=r["team.name"], player=nick.get(int(r["player.id"]), "?"),
                         length_m=round(dist, 1), yolo_kmh=round(float(near["kmh"][ok].median()), 1),
                         statsbomb_kmh=round(dist / r["duration"] * 3.6, 1)))
    tab = pd.DataFrame(rows)
    if len(tab) < 10:
        raise SystemExit("Too few passes could be matched to the video to say anything.")
    err = (tab["yolo_kmh"] - tab["statsbomb_kmh"]).abs()
    corr = float(np.corrcoef(tab["yolo_kmh"], tab["statsbomb_kmh"])[0, 1])

    shots = []
    for _, r in e[e["type.name"] == "Shot"].iterrows():
        a, z = np.array(r["location"][:2]) * size, r["shot.end_location"]
        d = np.hypot(*(np.array(z[:2]) * size - a))
        if d >= 8 and r["duration"] >= 0.2:
            shots.append(dict(minute=int(r["minute"]) + 1, team=r["team.name"], player=nick.get(int(r["player.id"]), "?"),
                              distance_m=round(d, 1), kmh=round(d / r["duration"] * 3.6), outcome=r["shot.outcome.name"]))
    shots = pd.DataFrame(shots).sort_values("kmh", ascending=False)

    all_p = passes.assign(d=[np.hypot(*((np.array(b[:2]) - np.array(a[:2])) * size))
                             for a, b in zip(passes["location"], passes["pass.end_location"])])
    all_p = all_p[all_p["d"] >= 6]
    all_p = all_p.assign(kmh=all_p["d"] / all_p["duration"] * 3.6)
    out = dict(matched=len(tab), median_error_kmh=round(float(err.median()), 1), correlation=round(corr, 2),
               yolo_median={t: round(float(tab[tab["team"] == t]["yolo_kmh"].median())) for t in teams},
               yolo_n={t: int((tab["team"] == t).sum()) for t in teams},
               statsbomb_median={t: round(float(all_p[all_p["team.name"] == t]["kmh"].median())) for t in teams},
               statsbomb_n={t: int((all_p["team.name"] == t).sum()) for t in teams},
               shots=shots.head(5).to_dict("records"))
    tab.to_csv(OUT_DIR / f"ball_speed_{args.name}.csv", index=False)
    (OUT_DIR / f"ball_speed_{args.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.4), facecolor=BG)
    cols = dict(zip(teams, (TEAM_COLOUR, OPP_COLOUR)))
    for t in teams:
        d = tab[tab["team"] == t]
        a1.scatter(d["statsbomb_kmh"], d["yolo_kmh"], color=cols[t], s=34, alpha=0.75, label=t)
    m = float(max(tab["statsbomb_kmh"].max(), tab["yolo_kmh"].max())) * 1.05
    a1.plot([0, m], [0, m], color="#c9ced6", lw=1, ls="--")
    a1.set_xlabel("StatsBomb: pass length / duration (km/h)", color="#c9ced6")
    a1.set_ylabel("YOLO on the TV picture (km/h)", color="#c9ced6")
    a1.set_title(f"Ground passes: YOLO v StatsBomb ({len(tab)} passes)\n"
                 f"typical gap {out['median_error_kmh']:.0f} km/h, correlation {corr:.2f}", color="white", fontsize=12)
    a1.legend(frameon=False, labelcolor="white")
    s = shots.head(8).iloc[::-1]
    a2.barh([f"{r.player} {r.minute}'" for r in s.itertuples()], s["kmh"], color=[cols[t] for t in s["team"]])
    for i, v in enumerate(s["kmh"]):
        a2.text(v + 1, i, f"{v:.0f}", color="white", va="center", fontsize=10)
    a2.set_title("Fastest shots, roughly (StatsBomb: distance / time, km/h)", color="white", fontsize=12)
    for ax in (a1, a2):
        ax.set_facecolor(BG)
        ax.tick_params(colors="#c9ced6")
        for sp in ax.spines.values():
            sp.set_color("#3a3e47")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"ball_speed_{args.name}.png", dpi=130, facecolor=BG)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(tab.sort_values("yolo_kmh", ascending=False).head(8).to_string(index=False))


if __name__ == "__main__":
    main()
