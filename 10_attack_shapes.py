"""
Step 10 - Attack shapes: where everyone was when the shot was taken.

Run:  python 10_attack_shapes.py
      python 10_attack_shapes.py --video-tracks outputs/broadcast_fra_bel_radar_tracks.csv
             --moments outputs/key_moments_fra_bel.csv --match-id 8655

StatsBomb records a "freeze frame" with every shot: the position of every
player in view at the moment the ball was struck. That is a snapshot of the
attack's shape - who got into the box, how many defenders were in the way,
how high the defence was standing.

This script:
  1. KEY MOMENTS   draws every shot of one match (or just the key moments
                   from script 09) as a top-down picture, with the numbers
                   that describe the attack written underneath.
  2. TENDENCIES    does the same for every shot the team took in the whole
                   tournament, and shows the team's average shape when it
                   shoots (a heatmap of where its players were) and how
                   crowded the box usually was, match by match.
  3. VIDEO CHECK   (optional) if script 08 was run with --radar, the players it
                   tracked in YOUR video are put next to StatsBomb's freeze
                   frame for the same moment, and the error is measured in
                   metres - a fair test of the whole computer-vision pipeline.

The numbers (all from the shooting team's point of view):
  in box           attackers / defenders inside the penalty box
  blockers         defenders standing in the triangle between ball and posts
  support          attackers within ~9 m of the shooter
  last defender    how far from goal the deepest outfield defender stood (metres)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch, Standardizer, VerticalPitch
from scipy.optimize import linear_sum_assignment

from config import COMPETITION_ID, SEASON_ID, TEAM
from sb_data import load_events, load_lineups, load_matches

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

M_PER_UNIT = 105 / 120          # StatsBomb pitch is 120 units long; a real one ~105 m
TEAM_COLOUR, OPP_COLOUR, GK_COLOUR = "#3D7BFF", "#FF3B4E", "#FFD23F"


# ---------------------------------------------------------------------------
# Measuring one shot's freeze frame
# ---------------------------------------------------------------------------
def in_box(x, y):
    return x >= 102 and 18 <= y <= 62


def in_shot_cone(p, shooter):
    """Is point p inside the triangle shooter -> left post -> right post?"""
    a, b, c = np.array(shooter, float), np.array([120.0, 36.0]), np.array([120.0, 44.0])
    v0, v1, v2 = c - a, b - a, np.array(p, float) - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if den == 0:
        return False
    u = (d11 * d20 - d01 * d21) / den
    v = (d00 * d21 - d01 * d20) / den
    return u >= 0 and v >= 0 and u + v <= 1


def shot_shape(shot):
    """The attack-shape numbers for one shot (a row of the events table)."""
    loc = shot["location"]
    ff = shot["shot.freeze_frame"] if isinstance(shot["shot.freeze_frame"], list) else []
    mates = [p for p in ff if p["teammate"]]
    opps = [p for p in ff if not p["teammate"]]
    keeper = [p for p in opps if p["position"]["name"] == "Goalkeeper"]
    outfield = [p for p in opps if p["position"]["name"] != "Goalkeeper"]
    opp_x = sorted((p["location"][0] for p in opps), reverse=True)
    line_x = opp_x[1] if len(opp_x) >= 2 else np.nan          # the "offside line"
    angle = abs(np.degrees(np.arctan2(44 - loc[1], 120 - loc[0])
                           - np.arctan2(36 - loc[1], 120 - loc[0])))
    return dict(
        minute=int(shot["minute"]), second=int(shot["second"]), period=int(shot["period"]),
        player=shot["player.name"], team=shot["team.name"],
        outcome=shot["shot.outcome.name"], xg=round(float(shot["shot.statsbomb_xg"]), 3),
        x=loc[0], y=loc[1],
        distance_m=round(float(np.hypot(120 - loc[0], 40 - loc[1])) * M_PER_UNIT, 1),
        angle_deg=round(float(angle), 1),
        attackers_in_box=int(in_box(*loc)) + sum(in_box(*p["location"]) for p in mates),
        defenders_in_box=sum(in_box(*p["location"]) for p in outfield),
        blockers=sum(in_shot_cone(p["location"], loc) for p in outfield),
        support=sum(np.hypot(p["location"][0] - loc[0], p["location"][1] - loc[1]) <= 10
                    for p in mates),
        last_defender_m=round((120 - line_x) * M_PER_UNIT, 1) if line_x == line_x else np.nan,
        keeper_off_line_m=round((120 - keeper[0]["location"][0]) * M_PER_UNIT, 1)
        if keeper else np.nan,
        players_in_frame=len(ff),
    )


def draw_shot(ax, pitch, shot, colour_team, title):
    """One shot's freeze frame on a vertical half pitch (shooting upwards)."""
    loc = shot["location"]
    ff = shot["shot.freeze_frame"] if isinstance(shot["shot.freeze_frame"], list) else []
    pitch.draw(ax=ax)
    pitch.polygon([[loc, [120, 36], [120, 44]]], ax=ax, color="#FFFFFF", alpha=0.18, zorder=1)
    for p in ff:
        x, y = p["location"]
        if p["teammate"]:
            c = colour_team
        elif p["position"]["name"] == "Goalkeeper":
            c = GK_COLOUR
        else:
            c = OPP_COLOUR if colour_team == TEAM_COLOUR else TEAM_COLOUR
        pitch.scatter(x, y, s=70, color=c, edgecolors="black", linewidth=0.6, ax=ax, zorder=3)
    pitch.scatter(loc[0], loc[1], s=260, marker="*", color=colour_team,
                  edgecolors="white", linewidth=1.2, ax=ax, zorder=4)
    end = shot.get("shot_end_x"), shot.get("shot_end_y")
    if end[0] == end[0] and end[0] is not None:
        pitch.lines(loc[0], loc[1], end[0], end[1], ax=ax, color="white", lw=1.2,
                    comet=True, alpha=0.8, zorder=2)
    s = shot_shape(shot)
    ax.set_title(title, fontsize=10, color="white", pad=4)
    ax.text(0.5, -0.04, f"box {s['attackers_in_box']} v {s['defenders_in_box']}  ·  "
            f"blockers {s['blockers']}  ·  xG {s['xg']:.2f}  ·  {s['distance_m']:.0f} m out",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#c7d5cc")


# ---------------------------------------------------------------------------
# 1. Key moments of one match
# ---------------------------------------------------------------------------
def key_moment_shots(events, moments_csv):
    shots = events[events["type.name"] == "Shot"].copy()
    if moments_csv:
        mom = pd.read_csv(moments_csv, encoding="utf-8-sig")
        keep = set()
        for r in mom.itertuples():
            mm, ss = map(int, str(r.match_clock).split(":"))
            hit = shots[(shots["period"] == r.period) & (shots["minute"] == mm)
                        & ((shots["second"] - ss).abs() <= 1)]
            keep.update(hit.index)
        return shots.loc[sorted(keep)]
    return shots[(shots["shot.statsbomb_xg"] >= 0.07) | (shots["shot.outcome.name"].isin(["Goal", "Saved"]))]


def short_names(match_id):
    """player id -> surname as people know it ('Romelu Lukaku', not '... Menama')."""
    lu = load_lineups(match_id)
    return {int(r.player_id): str(r.player).split()[-1] for r in lu.itertuples()}


def plot_key_moments(events, shots, match_label, out_file, names):
    n = len(shots)
    cols = 5 if n > 8 else 4
    rows = int(np.ceil(n / cols))
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, pitch_color="#22312b",
                          line_color="#c7d5cc", pad_bottom=-14)
    fig, axs = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.1 * rows), facecolor="#22312b")
    axs = np.atleast_1d(axs).ravel()
    for ax, (_, shot) in zip(axs, shots.sort_values(["period", "minute", "second"]).iterrows()):
        mine = shot["team.name"] == TEAM
        surname = names.get(int(shot["player.id"]), str(shot["player.name"]).split()[-1])
        draw_shot(ax, pitch, shot, TEAM_COLOUR if mine else OPP_COLOUR,
                  f"{int(shot['minute']) + 1}'  {surname}  ({shot['shot.outcome.name']})")
    for ax in axs[n:]:
        ax.remove()
    fig.suptitle(f"{match_label}: the shape of every key attack, at the moment of the shot\n"
                 f"star = shooter · blue = {TEAM} · red = opponents · yellow = keeper · "
                 f"white triangle = the shooting lane", color="white", fontsize=13)
    fig.savefig(out_file, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Tournament tendencies
# ---------------------------------------------------------------------------
def plot_tendencies(all_shots, table, out_file):
    mine = all_shots[all_shots["team.name"] == TEAM]
    mates = np.array([p["location"] for ff in mine["shot.freeze_frame"] if isinstance(ff, list)
                      for p in ff if p["teammate"]])
    opps = np.array([p["location"] for ff in mine["shot.freeze_frame"] if isinstance(ff, list)
                     for p in ff if not p["teammate"] and p["position"]["name"] != "Goalkeeper"])
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, pitch_color="#22312b",
                          line_color="#c7d5cc", pad_bottom=-2)
    fig = plt.figure(figsize=(17, 6.4), facecolor="#22312b")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25])
    for k, (pts, cmap, title) in enumerate([
            (mates, "Blues", f"Where {TEAM}'s players were when {TEAM} shot\n(white dots = where the shots came from)"),
            (opps, "Reds", f"Where the defenders were when {TEAM} shot\n(white dots = where the shots came from)")]):
        ax = fig.add_subplot(gs[k])
        pitch.draw(ax=ax)
        if len(pts):
            pitch.kdeplot(pts[:, 0], pts[:, 1], ax=ax, cmap=cmap, fill=True, levels=40,
                          thresh=0.05, alpha=0.85, zorder=1)
        shots_xy = np.array(mine["location"].tolist())
        pitch.scatter(shots_xy[:, 0], shots_xy[:, 1], s=14, color="white", alpha=0.6, ax=ax, zorder=3)
        ax.set_title(title, color="white", fontsize=12)
    ax = fig.add_subplot(gs[2])
    ax.set_facecolor("#22312b")
    t = table[table["team"] == TEAM].groupby("match", sort=False)[
        ["attackers_in_box", "defenders_in_box", "blockers"]].mean()
    xs = np.arange(len(t))
    ax.bar(xs - 0.27, t["attackers_in_box"], 0.27, color=TEAM_COLOUR, label=f"{TEAM} players in box")
    ax.bar(xs, t["defenders_in_box"], 0.27, color=OPP_COLOUR, label="defenders in box")
    ax.bar(xs + 0.27, t["blockers"], 0.27, color="#c7d5cc", label="defenders in the shooting lane")
    ax.set_xticks(xs)
    ax.set_xticklabels(t.index, rotation=30, ha="right", color="white", fontsize=9)
    ax.tick_params(colors="white")
    for s in ax.spines.values():
        s.set_color("#5b6f66")
    ax.set_ylabel("average per shot", color="white")
    ax.set_title(f"How crowded was it when {TEAM} shot?", color="white", fontsize=12)
    ax.legend(facecolor="#22312b", labelcolor="white", fontsize=9, frameon=False)
    fig.suptitle(f"{TEAM}'s attacking shape at the moment of the shot - whole tournament "
                 f"({len(mine)} shots)", color="white", fontsize=15)
    fig.savefig(out_file, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Video check: our tracked positions vs StatsBomb's freeze frame
# ---------------------------------------------------------------------------
PITCH_L, PITCH_W = 105.0, 68.0
_to_metres = Standardizer(pitch_from="statsbomb", pitch_to="custom",
                          length_to=PITCH_L, width_to=PITCH_W)


def freeze_frame_metres(ff):
    """StatsBomb units -> metres, y measured from the far touchline (like pitch_map.py)."""
    xy = np.array([p["location"] for p in ff], float)
    x, y = _to_metres.transform(xy[:, 0], xy[:, 1])
    return np.c_[x, PITCH_W - y]


def match_players(video_xy, sb_xy, max_m=12.0):
    """Pair each StatsBomb player with the nearest unused video player (Hungarian)."""
    if not len(video_xy) or not len(sb_xy):
        return []
    cost = np.linalg.norm(sb_xy[:, None, :] - video_xy[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    return [(r, c, cost[r, c]) for r, c in zip(rows, cols) if cost[r, c] <= max_m]


def video_check(tracks_csv, moments_csv, match_id, home, out_file):
    tracks = pd.read_csv(tracks_csv).dropna(subset=["pitch_x", "pitch_y"])
    moments = pd.read_csv(moments_csv, encoding="utf-8-sig")
    events = load_events(match_id)
    shots = events[events["type.name"] == "Shot"]
    results, panels = [], []
    for m in moments.itertuples():
        mm, ss = map(int, str(m.match_clock).split(":"))
        shot = shots[(shots["period"] == m.period) & (shots["minute"] == mm)
                     & ((shots["second"] - ss).abs() <= 1)]
        if shot.empty or not isinstance(shot.iloc[0]["shot.freeze_frame"], list):
            continue
        shot = shot.iloc[0]
        # the mapped video frame closest to the moment of the shot (within 1 s)
        near = tracks[(tracks["video_time_s"] - m.event_video_s).abs() <= 1.0]
        if near.empty:
            results.append(dict(moment=f"{m.label} {m.caption}", mapped=False))
            continue
        frames = near.groupby("frame").size()
        best = (near.groupby("frame")["video_time_s"].first() - m.event_video_s).abs()
        frame = (best + 0.1 * (frames.max() - frames)).idxmin()
        vid = near[near["frame"] == frame]
        ff = shot["shot.freeze_frame"]
        sb_xy = freeze_frame_metres(ff)
        shooter_team = shot["team.name"]
        other_team = [t for t in vid["team"].unique() if t not in (shooter_team, "other", "unknown")]
        sb_team = np.array([shooter_team if p["teammate"] else
                            ("keeper" if p["position"]["name"] == "Goalkeeper" else "opponent")
                            for p in ff])
        # the TV camera never changes side, but teams swap ends at half-time, so
        # try StatsBomb's picture as it is and turned round 180 degrees; keep the better
        best_fit = None
        for flip in (False, True):
            xy = sb_xy.copy()
            if flip:
                xy = np.c_[PITCH_L - xy[:, 0], PITCH_W - xy[:, 1]]
            pairs = []
            for team_label, vid_team in ((shooter_team, shooter_team),
                                         ("opponent", other_team[0] if other_team else None)):
                if vid_team is None:
                    continue
                sb_idx = np.where(sb_team == team_label)[0]
                v = vid[vid["team"] == vid_team][["pitch_x", "pitch_y"]].to_numpy()
                pairs += [(sb_idx[r], v[c], d) for r, c, d in match_players(v, xy[sb_idx])]
            score = (len(pairs), -np.mean([d for *_, d in pairs]) if pairs else 0)
            if best_fit is None or score > best_fit[0]:
                best_fit = (score, flip, xy, pairs)
        _, flip, xy, pairs = best_fit
        errs = [d for *_, d in pairs]
        results.append(dict(moment=f"{m.label} {m.caption}", mapped=True,
                            video_time_s=float(vid["video_time_s"].iloc[0]),
                            statsbomb_players=len(ff), matched=len(pairs),
                            median_error_m=round(float(np.median(errs)), 2) if errs else np.nan,
                            mean_error_m=round(float(np.mean(errs)), 2) if errs else np.nan))
        panels.append((m, shot, xy, sb_team, vid, pairs))
    res = pd.DataFrame(results)
    if panels:
        cols = 3 if len(panels) > 4 else 2
        rows = int(np.ceil(len(panels) / cols))
        pitch = Pitch(pitch_type="custom", pitch_length=PITCH_L, pitch_width=PITCH_W,
                      pitch_color="#22312b", line_color="#c7d5cc")
        fig, axs = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.6 * rows), facecolor="#22312b")
        axs = np.atleast_1d(axs).ravel()
        for ax, (m, shot, xy, sb_team, vid, pairs) in zip(axs, panels):
            pitch.draw(ax=ax)
            mine = shot["team.name"]
            col = {mine: TEAM_COLOUR if mine == TEAM else OPP_COLOUR,
                   "opponent": OPP_COLOUR if mine == TEAM else TEAM_COLOUR, "keeper": GK_COLOUR}
            for t in ("opponent", mine, "keeper"):     # StatsBomb = rings
                k = sb_team == t
                ax.scatter(xy[k, 0], PITCH_W - xy[k, 1], s=150, facecolors="none",
                           edgecolors=col[t], linewidths=2.2, zorder=3)
            vcol = {home: TEAM_COLOUR, "other": GK_COLOUR}
            for _, r in vid.iterrows():                    # video = dots
                c = vcol.get(r["team"], OPP_COLOUR if r["team"] != "unknown" else "#999999")
                ax.scatter(r["pitch_x"], PITCH_W - r["pitch_y"], s=40, color=c,
                           edgecolors="black", linewidths=0.5, zorder=4)
            for i, v, d in pairs:
                ax.plot([xy[i, 0], v[0]], [PITCH_W - xy[i, 1], PITCH_W - v[1]],
                        color="white", lw=0.8, alpha=0.7, zorder=2)
            errs = [d for *_, d in pairs]
            ax.set_title(f"{m.label}  {m.caption}", color="white", fontsize=10)
            ax.text(0.5, -0.03, f"{len(pairs)} players matched  ·  typical error "
                    f"{np.median(errs):.1f} m" if errs else "no players matched",
                    transform=ax.transAxes, ha="center", va="top", color="#c7d5cc", fontsize=9)
        for ax in axs[len(panels):]:
            ax.remove()
        fig.suptitle("Video tracking vs StatsBomb, at the moment of each shot\n"
                     "rings = StatsBomb freeze frame  ·  dots = players our pipeline found in the TV "
                     "picture  ·  lines join matched pairs", color="white", fontsize=13)
        fig.savefig(out_file, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
    return res


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match-id", type=int, default=8655,
                    help="match for the key-moments picture (8655 = France v Belgium)")
    ap.add_argument("--moments", default=None,
                    help="key_moments CSV from script 09 (else: every big chance of the match)")
    ap.add_argument("--video-tracks", default=None,
                    help="broadcast_<name>_tracks.csv from script 08 run with --radar")
    args = ap.parse_args()

    matches = load_matches(COMPETITION_ID, SEASON_ID)
    games = matches[(matches["home_team"] == TEAM) | (matches["away_team"] == TEAM)]
    rows, all_shots = [], []
    for g in games.itertuples():
        opp = g.away_team if g.home_team == TEAM else g.home_team
        short = {"Round of 16": "R16", "Quarter-finals": "QF", "Semi-finals": "SF", "Final": "Final"}
        label = f"{opp} ({short.get(g.stage, g.stage)})" if "Group" not in g.stage else opp
        ev = load_events(g.match_id)
        shots = ev[(ev["type.name"] == "Shot") & (ev["period"] <= 4)].copy()
        shots["match"] = label
        all_shots.append(shots)
        for _, s in shots.iterrows():
            rows.append(dict(match=label, match_id=g.match_id, **shot_shape(s)))
    table = pd.DataFrame(rows)
    all_shots = pd.concat(all_shots)
    table_file = OUTPUT_DIR / f"attack_shapes_{TEAM.lower()}_tournament.csv"
    table.to_csv(table_file, index=False)

    # 1. key moments of one match
    events = load_events(args.match_id)
    m = matches[matches["match_id"] == args.match_id].iloc[0]
    label = f"{m.home_team} v {m.away_team} ({m.score})"
    shots = key_moment_shots(events, args.moments)
    km_file = OUTPUT_DIR / f"attack_shapes_match_{args.match_id}.png"
    plot_key_moments(events, shots, label, km_file, short_names(args.match_id))

    # 2. tournament tendencies
    tend_file = OUTPUT_DIR / f"attack_shapes_{TEAM.lower()}_tendencies.png"
    plot_tendencies(all_shots, table, tend_file)

    mine = table[table["team"] == TEAM]
    print(f"{TEAM}: {len(mine)} shots in {table['match'].nunique()} matches")
    print(mine.groupby("match", sort=False)[["xg", "attackers_in_box", "defenders_in_box",
                                             "blockers", "distance_m"]].mean().round(2).to_string())
    print(f"\nOn average {TEAM} had {mine['attackers_in_box'].mean():.1f} players in the box per shot, "
          f"against {mine['defenders_in_box'].mean():.1f} defenders; "
          f"{(mine['blockers'] >= 2).mean():.0%} of shots had 2+ defenders in the shooting lane.")
    goals = mine[mine["outcome"] == "Goal"]
    print(f"Goals came with {goals['blockers'].mean():.1f} blockers on average "
          f"(all shots: {mine['blockers'].mean():.1f}).")
    print(f"\nSaved: {km_file.name}, {tend_file.name}, {table_file.name}")

    if args.video_tracks:
        if not args.moments:
            raise SystemExit("--video-tracks also needs --moments (the key_moments CSV from script 09)")
        home = m.home_team if m.home_team == TEAM else m.away_team
        vc_file = OUTPUT_DIR / f"attack_video_vs_statsbomb_{args.match_id}.png"
        res = video_check(args.video_tracks, args.moments, args.match_id, home, vc_file)
        print("\nVideo vs StatsBomb at the moment of each shot:")
        print(res.to_string(index=False))
        ok = res[res.get("mapped", False) == True] if len(res) else res  # noqa: E712
        if len(ok) and ok["median_error_m"].notna().any():
            print(f"\nTypical position error: {ok['median_error_m'].median():.1f} m "
                  f"({int(ok['matched'].sum())} player positions compared)")
        res.to_csv(OUTPUT_DIR / f"attack_video_vs_statsbomb_{args.match_id}.csv", index=False)
        print(f"Saved: {vc_file.name}")


if __name__ == "__main__":
    main()
