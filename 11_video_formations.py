"""
Step 11 - Formations and team shape from TV footage.

Run (after script 08 has been run with --radar):
  python 11_video_formations.py outputs/broadcast_fra_bel_2nd_half_tracks.csv
         outputs/broadcast_fra_bel_radar_tracks.csv
         --clock outputs/key_moments_fra_bel_clock.csv
         --moments outputs/key_moments_fra_bel.csv --match-id 8655

Script 08 --radar writes every player's position on the pitch in metres for
every frame. This script turns those positions into the things a coach looks
at, for both teams, with and without the ball:

  1. FORMATION     the team's average shape, and the closest common formation
                   (4-4-2, 4-3-3, 4-2-3-1 ...).
  2. LINE HEIGHT   how far the back line stands from its own goal, minute by
                   minute (a high line = pressing, a low line = sitting deep).
  3. WIDTH/LENGTH  how spread out the team is across and along the pitch.
  4. KEY MOMENTS   (with --moments, the list from script 09) both teams' shape
                   at the moment of every big chance: who the camera saw, where
                   the players off screen most likely were, the defending back
                   line, and attackers v defenders in the box.
  5. BEFORE/AFTER  how both teams changed after the first goal: possession, where
                   they won the ball back, crosses, shots and xG (StatsBomb),
                   plus the back-line height from the video.

The hard part: the TV camera follows the ball, so often only 3-8 of a team's
10 outfield players are on screen, and nobody has a name (IDs restart at every
camera cut). So the script learns a 10-player "template" of the team's shape,
then for each frame slides the template until the players it can see sit on
it (each visible player is matched to one template spot with the Hungarian
method - the same matching used in script 10). Where the template ends up
tells us where the whole team was, including the players off screen.

The results are compared with StatsBomb's listed formations and its average
positions (from on-ball events) for the same period.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

import pitch_map as pm
from config import TEAM
from sb_data import load_events

OUTPUT_DIR = Path(__file__).parent / "outputs"
L, W = 105.0, 68.0                  # pitch size in metres (as in pitch_map.py)
MIN_PLAYERS = 6                     # a team's outfield players on screen for a frame to count
SAMPLES_PER_SECOND = 2              # frames used per second of play (more adds little)
POSSESSION_MEMORY = 3.0             # seconds a team keeps the ball after its last touch
LINE_PENALTY = 12.0                 # m^2 per extra line when naming a formation (see name_formation)
FORMATIONS = ["4-4-2", "4-3-3", "4-2-3-1", "4-1-4-1", "4-4-1-1", "4-3-1-2", "4-3-2-1",
              "4-2-4", "3-5-2", "3-4-3", "3-4-2-1", "3-4-1-2", "5-3-2", "5-4-1", "4-5-1"]
TEAM_COLOUR, OPP_COLOUR = "#3D7BFF", "#FF3B4E"
BG, LINE_C = "#22312b", "#c7d5cc"


# ---------------------------------------------------------------------------
# Reading the data
# ---------------------------------------------------------------------------
def load_tracks(paths):
    """One or more tracks files from script 08 --radar (frame numbers kept apart)."""
    parts = []
    for i, path in enumerate(paths):
        t = pd.read_csv(path)
        t["frame"] = t["frame"] + i * 10_000_000
        parts.append(t)
    t = pd.concat(parts, ignore_index=True).dropna(subset=["pitch_x", "pitch_y"])
    t = t[t["pitch_x"].between(-3, L + 3) & t["pitch_y"].between(-3, W + 3)]
    teams = [x for x in t["team"].value_counts().index if x not in ("other", "unknown")][:2]
    if len(teams) < 2:
        raise SystemExit("The tracks file needs players from two teams with pitch positions "
                         "(run script 08 with --radar).")
    teams.sort(key=lambda x: x != TEAM)                 # TEAM first
    return t, teams


def match_clock(video_s, clock_csv):
    """Video seconds -> (match minute, period) using script 09's TV-clock readings.
    TV clocks stop at 45:00 / 90:00 in added time, so count on from there."""
    c = pd.read_csv(clock_csv).sort_values("video_s")
    v, s = c["video_s"].to_numpy(float), c["clock_s"].to_numpy(float)
    vt = np.asarray(video_s, float)
    clock = np.interp(vt, v, s)
    half_time_end = np.inf
    for cap in (2700, 5400, 6300, 7200):
        at = np.where(s == cap)[0]
        if len(at) < 2:
            continue
        t0, t_last = v[at[0]], v[at[-1]]
        m = (vt >= t0) & (vt <= t_last + 10) & (clock >= cap - 1)
        clock[m] = cap + (vt[m] - t0)
        if cap == 2700:
            half_time_end = t_last + 10
    period = np.where(vt <= half_time_end, 1, 2)
    return clock / 60.0, period


# ---------------------------------------------------------------------------
# Which way is each team attacking?
# ---------------------------------------------------------------------------
def team_defending_left(df, teams):
    """The offside rule means the outfield player nearest a goal is almost always
    a defender of the team defending that goal. Count, over many frames, whose
    player is nearest each end (keepers are 'other' and already left out)."""
    votes = dict.fromkeys(teams, 0)
    g = df.groupby("frame")["pitch_x"]
    lo = df.loc[g.idxmin()]
    hi = df.loc[g.idxmax()]
    for tm, n in lo[lo["pitch_x"] < 35]["team"].value_counts().items():
        votes[tm] += n
    for tm, n in hi[hi["pitch_x"] > 70]["team"].value_counts().items():
        votes[teams[1] if tm == teams[0] else teams[0]] += n
    return max(votes, key=votes.get), votes


# ---------------------------------------------------------------------------
# Who has the ball?
# ---------------------------------------------------------------------------
def possession(frames_t, tracks):
    """For each frame time: the team whose player last had the ball (within 3 s)."""
    hold = tracks[tracks["has_ball"] == 1].sort_values("video_time_s")
    ht, hteam = hold["video_time_s"].to_numpy(), hold["team"].to_numpy()
    i = np.searchsorted(ht, frames_t, side="right") - 1
    out = np.full(len(frames_t), None, object)
    ok = (i >= 0)
    ok[ok] = frames_t[ok] - ht[i[ok]] <= POSSESSION_MEMORY
    out[ok] = hteam[i[ok]]
    return out


# ---------------------------------------------------------------------------
# The 10-player template
# ---------------------------------------------------------------------------
def align(P, R):
    """Slide template R (10 x 2, centred on 0) to fit the visible players P (k x 2).
    Returns (offset, which template spot each player took, mean squared error)."""
    best = None
    c = P.mean(axis=0)
    for dx in (-12, 0, 12):            # a few starting guesses: the visible players
        for dy in (-10, 0, 10):        # may be the front, back or one side of the team
            off = c + (dx, dy)
            for _ in range(4):
                r, a = linear_sum_assignment(cdist(P - off, R, "sqeuclidean"))
                off = (P[r] - R[a]).mean(axis=0)
            err = float(((P[r] - off - R[a]) ** 2).sum(axis=1).mean())
            if best is None or err < best[2]:
                best = (off, a[np.argsort(r)], err)
    return best


def fit_template(frames, iters=8):
    """Learn the team's average shape from many partial views."""
    full = [P - P.mean(axis=0) for P in frames if len(P) >= 9]
    if len(full) < 20:
        full = [P - P.mean(axis=0) for P in frames if len(P) >= 8]
    if len(full) < 5:
        full = [P - P.mean(axis=0) for P in frames]
    R = KMeans(10, n_init=10, random_state=0).fit(np.vstack(full)).cluster_centers_
    R -= R.mean(axis=0)
    for _ in range(iters):
        sums, cnt = np.zeros_like(R), np.zeros(len(R))
        offs = []
        for P in frames:
            off, a, _ = align(P, R)
            np.add.at(sums, a, P - off)
            np.add.at(cnt, a, 1)
            offs.append(off)
        keep = cnt > 0
        R[keep] = sums[keep] / cnt[keep, None]
        R -= R.mean(axis=0)
    return R, np.array(offs)


def name_formation(R):
    """Closest common formation: sort the 10 spots from back to front, split them
    into lines as each formation would (4-2-3-1 = 4, 2, 3, 1) and measure how far
    players stand from their line's average depth. More lines always fit a bit
    better, so each extra line has to earn its place (LINE_PENALTY)."""
    x = np.sort(R[:, 0])
    scores = {}
    for f in FORMATIONS:
        sizes = [int(n) for n in f.split("-")]
        groups = np.split(x, np.cumsum(sizes)[:-1])
        scores[f] = sum(((g - g.mean()) ** 2).sum() for g in groups) + LINE_PENALTY * len(sizes)
    best = min(scores, key=scores.get)
    return best, scores


def lines_of(R, formation):
    order = np.argsort(R[:, 0])
    sizes = [int(n) for n in formation.split("-")]
    return [order[a:b] for a, b in zip(np.r_[0, np.cumsum(sizes)[:-1]], np.cumsum(sizes))]


# ---------------------------------------------------------------------------
# StatsBomb, for comparison
# ---------------------------------------------------------------------------
def statsbomb_view(match_id, periods, minute_range):
    ev = load_events(match_id)
    listed = {}
    for _, r in ev[ev["type.name"].isin(["Starting XI", "Tactical Shift"])].iterrows():
        f = r.get("tactics.formation")
        if f == f:
            listed.setdefault(r["team.name"], []).append(
                (int(r["period"]), int(r["minute"]), "-".join(str(int(f)))))
    lo, hi = minute_range
    on = ev[ev["period"].isin(periods) & ev["minute"].between(lo - 1, hi)
            & ev["location"].notna() & ev["player.name"].notna()]
    avg = {}
    for team, g in on.groupby("team.name"):
        pos = g.groupby("player.name")["location"].apply(lambda s: np.mean(s.tolist(), axis=0))
        n = g.groupby("player.name").size()
        pos = pos[n >= 15]                                   # regulars only
        names = set(ev[(ev["team.name"] == team) & (ev["position.name"] == "Goalkeeper")]
                    ["player.name"].dropna())
        pos = pos[[p not in names for p in pos.index]]
        avg[team] = np.array([(x * L / 120, y * W / 80) for x, y in pos.to_numpy()])
    goals = ev[(ev["type.name"] == "Shot") & (ev["shot.outcome.name"] == "Goal")
               & ev["period"].isin(periods)]
    subs = ev[(ev["type.name"] == "Substitution") & ev["period"].isin(periods)]
    return listed, avg, goals, subs


def listed_at(listed, team, period, minute):
    cur = None
    for p, m, f in listed.get(team, []):
        if (p, m) <= (period, minute):
            cur = f
    return cur


def before_after_goal(match_id, fr_tab, teams):
    """How each team played before and after the first goal (StatsBomb + video)."""
    e = load_events(match_id)
    e = e[e["period"] <= 2].copy()
    e["t"] = e["minute"] + e["second"] / 60
    goals = e[(e["type.name"] == "Shot") & (e["shot.outcome.name"] == "Goal")]
    if goals.empty:
        return None, None
    g = float(goals["t"].iloc[0])
    e["phase"] = np.where(e["t"] < g, "before", "after")
    mins = {"before": g, "after": e["t"].max() - g}
    rows = []
    for ph in ("before", "after"):
        d_all = e[e["phase"] == ph]
        n_pass = (d_all["type.name"] == "Pass").sum()
        for tm in teams:
            d = d_all[d_all["team.name"] == tm]
            passes = d[d["type.name"] == "Pass"]
            cross = passes[passes["pass.cross"].fillna(False).astype(bool)] \
                if "pass.cross" in passes else passes.iloc[:0]
            shots = d[d["type.name"] == "Shot"]
            won = d[d["type.name"].isin(["Pressure", "Interception", "Ball Recovery", "Duel",
                                         "Block", "Clearance"])]["location"].dropna()
            v = fr_tab[(fr_tab["team"] == tm) & ((fr_tab["minute"] < g) == (ph == "before"))]
            rows.append({"phase": ph, "team": tm, "minutes": round(mins[ph], 1),
                         "share of passes %": round(100 * len(passes) / max(n_pass, 1)),
                         "pass accuracy %": round(100 * passes["pass.outcome.name"].isna().mean()),
                         "crosses": len(cross),
                         "crosses that found a teammate %":
                             round(100 * cross["pass.outcome.name"].isna().mean()) if len(cross) else 0,
                         "shots": len(shots), "xG": round(shots["shot.statsbomb_xg"].sum(), 2),
                         "counter-attacks": int(d_all[(d_all["play_pattern.name"] == "From Counter")
                                                      & (d_all["possession_team.name"] == tm)]["possession"].nunique()),
                         "defending: m from own goal (StatsBomb)":
                             round(float(np.median([l[0] for l in won])) * L / 120, 1) if len(won) else np.nan,
                         "back line: m from own goal (video)": round(float(v["line_m"].median()), 1)
                         if v["line_m"].notna().any() else np.nan})
    return pd.DataFrame(rows), (goals.iloc[0], g)


def plot_before_after(tab, goal, teams, out_file):
    metrics = ["share of passes %", "xG", "shots", "crosses", "crosses that found a teammate %",
               "counter-attacks", "defending: m from own goal (StatsBomb)",
               "back line: m from own goal (video)"]
    fig, axs = plt.subplots(2, 4, figsize=(17, 7.5), facecolor=BG)
    for ax, m in zip(axs.ravel(), metrics):
        ax.set_facecolor(BG)
        for k, tm in enumerate(teams):
            col = TEAM_COLOUR if tm == TEAM else OPP_COLOUR
            vals = [tab[(tab["team"] == tm) & (tab["phase"] == ph)][m].iloc[0]
                    for ph in ("before", "after")]
            xs = np.array([0, 1]) + (k - 0.5) * 0.36
            ax.bar(xs, vals, 0.34, color=col, alpha=0.9, label=tm)
            for x, val in zip(xs, vals):
                if val == val:
                    ax.text(x, val, f"{val:g}", ha="center", va="bottom", color="white", fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["before the goal", "after the goal"], color="white", fontsize=9)
        ax.set_title(m, color="white", fontsize=10.5)
        ax.tick_params(colors="white", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#5b6f66")
    axs[0, 0].legend(facecolor=BG, labelcolor="white", frameon=False, fontsize=9)
    shot, minute = goal
    fig.suptitle(f"How the match changed after {shot['player.name'].split()[-1] if isinstance(shot['player.name'], str) else ''}'s "
                 f"goal ({int(shot['minute']) + 1}')  ·  StatsBomb events + radar back line from the video\n"
                 "shots, crosses and counter-attacks are totals; before = first "
                 f"{minute:.0f} min, after = the rest", color="white", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_file, dpi=120, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------
def plot_shapes(shapes, teams, sb_listed, sb_avg, title, out_file):
    pitch = Pitch(pitch_type="custom", pitch_length=L, pitch_width=W,
                  pitch_color=BG, line_color=LINE_C)
    fig, axs = plt.subplots(2, 2, figsize=(14, 9.6), facecolor=BG)
    for i, tm in enumerate(teams):
        col = TEAM_COLOUR if tm == TEAM else OPP_COLOUR
        for j, phase in enumerate(("with the ball", "without the ball")):
            ax = axs[i, j]
            pitch.draw(ax=ax)
            s = shapes.get((tm, phase))
            if s is None:
                ax.set_title(f"{tm} {phase}: not enough frames", color="white")
                continue
            P = s["R"] + s["centre"]
            for grp in lines_of(s["R"], s["formation"]):
                g = P[grp][np.argsort(P[grp][:, 1])]
                ax.plot(g[:, 0], W - g[:, 1], color=col, lw=1.5, alpha=0.5, zorder=2)
            ax.scatter(P[:, 0], W - P[:, 1], s=260, color=col, edgecolors="white",
                       linewidths=1.5, zorder=3)
            if phase == "with the ball" and tm in sb_avg and len(sb_avg[tm]):
                q = sb_avg[tm] - sb_avg[tm].mean(axis=0) + P.mean(axis=0)
                ax.scatter(q[:, 0], W - q[:, 1], s=120, facecolors="none", edgecolors="white",
                           linewidths=1.2, alpha=0.7, zorder=4)
            ax.annotate("", xy=(98, 3), xytext=(80, 3),
                        arrowprops=dict(arrowstyle="->", color=LINE_C, lw=1.2))
            ax.text(78, 3, "attacking", color=LINE_C, fontsize=8, ha="right", va="center")
            ax.set_title(f"{tm} {phase}:  looks like {s['formation']}", color="white", fontsize=12)
            ax.text(0.5, -0.03, f"back line {s['line_m']:.0f} m from own goal  ·  "
                    f"width {s['width_m']:.0f} m  ·  length {s['length_m']:.0f} m  ·  "
                    f"{s['n']} frames", transform=ax.transAxes, ha="center", va="top",
                    color=LINE_C, fontsize=9)
    listed = "  ·  ".join(f"{tm}: {sb_listed[tm]}" for tm in teams if sb_listed.get(tm))
    fig.suptitle(f"{title}\nTeam shape from the TV pictures (dots)  ·  white rings = StatsBomb "
                 f"average positions on the ball\nStatsBomb's listed formations: {listed}\n"
                 f"Warning: the TV camera shows only ~20 m of the pitch at a time, so these shapes come "
                 f"out squashed front-to-back; treat the formation names as rough",
                 color="white", fontsize=13)
    fig.savefig(out_file, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_timeline(per_min, teams, goals, subs, title, out_file):
    fig, axs = plt.subplots(3, 1, figsize=(13, 10), facecolor=BG, sharex=True)
    rows = [("line_m", "Back line: metres from own goal\n(higher = defending further up)"),
            ("width_m", "Team width (m)\n(visible players)"),
            ("length_m", "Team length (m)\nback to front (visible players)")]
    for ax, (col, label) in zip(axs, rows):
        ax.set_facecolor(BG)
        for tm in teams:
            d = per_min[per_min["team"] == tm]
            ax.plot(d["minute"], d[col], color=TEAM_COLOUR if tm == TEAM else OPP_COLOUR,
                    lw=2, marker="o", ms=3, label=tm)
        for _, gl in goals.iterrows():
            ax.axvline(gl["minute"] + gl["second"] / 60, color="#FFD23F", lw=1.5, ls="--")
        for _, sb in subs.iterrows():
            ax.axvline(sb["minute"] + sb["second"] / 60, color="#8a9a92", lw=1, ls=":")
        ax.set_ylabel(label, color="white", fontsize=10)
        ax.tick_params(colors="white")
        ax.grid(alpha=0.15)
        for s in ax.spines.values():
            s.set_color("#5b6f66")
    top = axs[0]
    for _, gl in goals.iterrows():
        top.text(gl["minute"] + gl["second"] / 60 + 0.3, top.get_ylim()[1], " GOAL\n " +
                 str(gl["player.name"]).split()[-1], color="#FFD23F", fontsize=8, va="top")
    for _, sb in subs.iterrows():
        axs[-1].text(sb["minute"] + sb["second"] / 60 + 0.2, axs[-1].get_ylim()[0],
                     str(sb["substitution.replacement.name"]).split()[0] + " on",
                     color="#8a9a92", fontsize=7, rotation=90, va="bottom")
    axs[0].legend(facecolor=BG, labelcolor="white", frameon=False)
    axs[-1].set_xlabel("match minute", color="white")
    fig.suptitle(f"{title}: team shape minute by minute (from the TV pictures)\n"
                 "yellow dashes = goals  ·  grey dots = substitutions", color="white", fontsize=13)
    fig.savefig(out_file, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def in_box(x, y):
    """Inside the penalty box at the right-hand end (the end being attacked)."""
    return (x >= L - 16.5) & (np.abs(y - W / 2) <= 20.16)


def moment_shapes(moments, norm, templates, teams):
    """Both teams' shape at each key moment (the best mapped frame in the last
    4 seconds before the shot). Positions are turned so the attack goes left -> right."""
    out = []
    for m in moments.itertuples():
        att = m.team if m.team in teams else None
        if att is None:
            continue
        dfd = teams[1] if att == teams[0] else teams[0]
        win = norm[norm["video_time_s"].between(m.event_video_s - 4, m.event_video_s + 0.5)]
        res = dict(moment=f"{m.label} {m.caption}", label=m.label, caption=m.caption,
                   attacking=att, mapped=not win.empty)
        if win.empty:
            out.append(res)
            continue
        per = win.groupby("frame").agg(n=("team", "size"), t=("video_time_s", "first"))
        fr = (per["n"] - 0.5 * (per["t"] - m.event_video_s).abs()).idxmax()
        g = win[win["frame"] == fr]
        res["seconds_before_shot"] = round(float(m.event_video_s - per.loc[fr, "t"]), 1)
        for tm, phase in ((att, "with the ball"), (dfd, "without the ball")):
            P = g[g["team"] == tm][["pitch_x", "pitch_y"]].to_numpy()
            R = templates.get((tm, phase), templates[(tm, "all")])["R"]
            est = None
            if len(P) >= 3:
                off, a, _ = align(P[:10], R)
                est = np.delete(R + off, a, axis=0)          # template spots nobody filled
            if tm == dfd:                                     # defenders face the other way
                P = np.c_[L - P[:, 0], W - P[:, 1]] if len(P) else P
                est = None if est is None else np.c_[L - est[:, 0], W - est[:, 1]]
            res[tm] = dict(seen=P, guessed=est)
        A, D = res[att]["seen"], res[dfd]["seen"]
        res["attackers_in_box"] = int(in_box(A[:, 0], A[:, 1]).sum()) if len(A) else 0
        res["defenders_in_box"] = int(in_box(D[:, 0], D[:, 1]).sum()) if len(D) else 0
        # back line: the second-deepest defender actually on screen (the deepest is
        # often covering on the goal line); not taken from the rough guesses
        res["back_line_m"] = round(float(L - np.sort(D[:, 0])[-2]), 1) if len(D) >= 2 else np.nan
        res["players_seen"] = len(A) + len(D)
        out.append(res)
    return out


def plot_moments(results, teams, out_file):
    shown = [r for r in results if r.get("mapped") and "players_seen" in r]
    if not shown:
        return
    cols = 3 if len(shown) > 4 else 2
    rows = int(np.ceil(len(shown) / cols))
    pitch = Pitch(pitch_type="custom", pitch_length=L, pitch_width=W,
                  pitch_color=BG, line_color=LINE_C)
    fig, axs = plt.subplots(rows, cols, figsize=(6.3 * cols, 4.7 * rows), facecolor=BG)
    axs = np.atleast_1d(axs).ravel()
    for ax, r in zip(axs, shown):
        pitch.draw(ax=ax)
        att = r["attacking"]
        for tm in teams:
            col = TEAM_COLOUR if tm == TEAM else OPP_COLOUR
            seen, guess = r[tm]["seen"], r[tm]["guessed"]
            if guess is not None and len(guess):
                ax.scatter(guess[:, 0], W - guess[:, 1], s=90, facecolors="none",
                           edgecolors=col, linewidths=1.3, alpha=0.55, zorder=2)
            if len(seen):
                ax.scatter(seen[:, 0], W - seen[:, 1], s=110, color=col, edgecolors="white",
                           linewidths=1, zorder=3)
        if r["back_line_m"] == r["back_line_m"]:
            x = L - r["back_line_m"]
            ax.plot([x, x], [2, W - 2], color=OPP_COLOUR if att == TEAM else TEAM_COLOUR,
                    ls="--", lw=1.2, alpha=0.8, zorder=1)
        ax.annotate("", xy=(103, 66), xytext=(88, 66),
                    arrowprops=dict(arrowstyle="->", color=LINE_C, lw=1.2))
        ax.set_title(f"{r['label']}  {r['caption']}", color="white", fontsize=9.5)
        dfd = teams[1] if att == teams[0] else teams[0]
        ax.text(0.5, -0.03, f"box: {r['attackers_in_box']} {att[:3].upper()} v "
                f"{r['defenders_in_box']} {dfd[:3].upper()}  ·  {dfd} back line "
                f"{r['back_line_m']:.0f} m from goal  ·  {r['seconds_before_shot']:.1f} s before",
                transform=ax.transAxes, ha="center", va="top", color=LINE_C, fontsize=8.5)
    for ax in axs[len(shown):]:
        ax.remove()
    fig.suptitle("Both teams' shape at each key moment, from the TV pictures\n"
                 "dots = players on screen  ·  rings = rough guess of where off-screen players were "
                 "(team template)  ·  dashed line = defending back line (players on screen)  ·  "
                 "attack goes left to right", color="white", fontsize=13)
    fig.savefig(out_file, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks", nargs="+",
                    help="broadcast_<name>_tracks.csv file(s) from script 08 run with --radar")
    ap.add_argument("--moments", default=None,
                    help="key_moments_<name>.csv from script 09: shape at each key moment")
    ap.add_argument("--clock", default=None,
                    help="key_moments_<name>_clock.csv from script 09 (for match minutes)")
    ap.add_argument("--match-id", type=int, default=8655,
                    help="StatsBomb match, for the comparison (8655 = France v Belgium)")
    ap.add_argument("--name", default=None, help="used in the output file names")
    args = ap.parse_args()

    tracks, teams = load_tracks(args.tracks)
    name = args.name or Path(args.tracks[0]).stem.replace("broadcast_", "").replace("_tracks", "")
    if args.clock:
        tracks["minute"], tracks["period"] = match_clock(tracks["video_time_s"], args.clock)
    else:
        print("No --clock file: using minutes of video and assuming one half.")
        tracks["minute"], tracks["period"] = tracks["video_time_s"] / 60.0, 1
    out = tracks[tracks["team"].isin(teams)].copy()

    # each team attacking left -> right, per half (teams swap ends at half-time)
    for p, g in out.groupby("period"):
        left, votes = team_defending_left(g, teams)
        flip = (g["team"] != left).to_numpy()
        idx = g.index[flip]
        out.loc[idx, "pitch_x"] = L - out.loc[idx, "pitch_x"]
        out.loc[idx, "pitch_y"] = W - out.loc[idx, "pitch_y"]
        print(f"Half {p}: {left} defending the left-hand goal (votes {votes})")

    norm = out.copy()                                   # every frame, for the key moments
    # one sample frame every 1/SAMPLES_PER_SECOND s
    ft = out.groupby("frame")["video_time_s"].first()
    keep = ft.groupby((ft * SAMPLES_PER_SECOND).astype(int)).head(1).index
    out = out[out["frame"].isin(keep)]
    ft = ft.loc[keep]
    poss = pd.Series(possession(ft.to_numpy(), tracks), index=ft.index)

    rows, frames = [], {}
    for (fr, tm), g in out.groupby(["frame", "team"]):
        if len(g) < MIN_PLAYERS:
            continue
        P = g[["pitch_x", "pitch_y"]].to_numpy()[:10]
        owner = poss.get(fr)
        phase = None if owner is None else ("with the ball" if owner == tm else "without the ball")
        frames.setdefault(tm, []).append((fr, P, phase))
        xs, ys = np.sort(P[:, 0]), np.sort(P[:, 1])
        rows.append(dict(frame=fr, team=tm, minute=float(g["minute"].iloc[0]),
                         period=int(g["period"].iloc[0]), phase=phase, n=len(P),
                         width_m=ys[-2] - ys[1], length_m=xs[-2] - xs[1]))
    if not rows:
        raise SystemExit(f"No frames with {MIN_PLAYERS}+ players of a team on the pitch map.")
    fr_tab = pd.DataFrame(rows)

    shapes, line_of_frame, templates_all = {}, {}, {}
    # back-line height: the second-deepest defender on screen, and only when the camera
    # can see the grass behind the deepest one (else a deeper defender may be out of shot)
    shape = (int(tracks["y2"].max()) + 1, int(tracks["x2"].max()) + 1)
    raw = {fr: g for fr, g in tracks[tracks["frame"].isin(set(fr_tab["frame"]))].groupby("frame")}
    for fr, tm in zip(fr_tab["frame"], fr_tab["team"]):
        g, p = raw[fr], out.loc[(out["frame"] == fr) & (out["team"] == tm), "pitch_x"]
        rx = g.loc[g["team"] == tm, "pitch_x"]
        own = 0.0 if abs(rx.min() - p.min()) < 1e-6 else L     # not turned round = own goal on the left
        deepest = rx.min() if own == 0 else rx.max()
        if pm.line_in_shot(pm.view_homography(g), shape, deepest, own):
            line_of_frame[(fr, tm)] = float(np.sort(p.to_numpy())[1])
    for tm in teams:
        items = frames.get(tm, [])
        R_all, _ = fit_template([P for _, P, _ in items])
        shapes_all = {"R": R_all}
        templates_all[(tm, "all")] = shapes_all
        for phase in ("with the ball", "without the ball"):
            sub = [P for _, P, ph in items if ph == phase]
            if len(sub) < 30:
                continue
            R, o = fit_template(sub)
            form, scores = name_formation(R)
            ln = lines_of(R, form)
            shapes[(tm, phase)] = dict(
                R=R, centre=o.mean(axis=0), formation=form, n=len(sub),
                line_m=float(np.median(o[:, 0]) + R[ln[0], 0].mean()),
                width_m=float(R[:, 1].max() - R[:, 1].min()),
                length_m=float(R[:, 0].max() - R[:, 0].min()),
                runner_up=sorted(scores, key=scores.get)[1])
    fr_tab["line_m"] = [line_of_frame.get((f, t), np.nan) for f, t in zip(fr_tab["frame"], fr_tab["team"])]
    fr_tab["minute_bin"] = np.floor(fr_tab["minute"]).astype(int)

    per_min = (fr_tab.groupby(["team", "minute_bin"])
               .agg(line_m=("line_m", "median"), width_m=("width_m", "median"),
                    length_m=("length_m", "median"), frames=("frame", "size"))
               .reset_index().rename(columns={"minute_bin": "minute"}))
    per_min = per_min[per_min["frames"] >= 10]

    periods = sorted(fr_tab["period"].unique())
    mrange = (int(fr_tab["minute"].min()), int(np.ceil(fr_tab["minute"].max())))
    listed, sb_avg, goals, subs = statsbomb_view(args.match_id, periods, mrange)
    sb_listed = {tm: listed_at(listed, tm, periods[0], mrange[0]) for tm in teams}
    title = f"{teams[0]} v {teams[1]}, minutes {mrange[0]}-{mrange[1]}"

    OUTPUT_DIR.mkdir(exist_ok=True)
    f_shape = OUTPUT_DIR / f"video_formations_{name}.png"
    f_time = OUTPUT_DIR / f"video_shape_timeline_{name}.png"
    f_csv = OUTPUT_DIR / f"video_shape_by_minute_{name}.csv"
    plot_shapes(shapes, teams, sb_listed, sb_avg, title, f_shape)
    plot_timeline(per_min, teams, goals, subs, title, f_time)
    per_min.round(2).to_csv(f_csv, index=False)

    print(f"\n{len(fr_tab)} team-frames used ({MIN_PLAYERS}+ players on screen), "
          f"minutes {mrange[0]}-{mrange[1]}")
    for (tm, phase), s in shapes.items():
        print(f"  {tm:8s} {phase:17s} looks like {s['formation']:8s} (next best {s['runner_up']}):"
              f"  back line {s['line_m']:4.1f} m from goal, width {s['width_m']:4.1f} m,"
              f" length {s['length_m']:4.1f} m  [{s['n']} frames]")
    print("StatsBomb lists:", ", ".join(f"{t} {f}" for t, f in sb_listed.items() if f))
    for _, gl in goals.iterrows():
        gm = gl["minute"] + gl["second"] / 60
        print(f"\nBack line before / after {gl['player.name']}'s goal ({int(gl['minute']) + 1}'):")
        for tm in teams:
            d = fr_tab[fr_tab["team"] == tm]
            print(f"  {tm:8s} {d[d['minute'] < gm]['line_m'].median():5.1f} m  ->  "
                  f"{d[d['minute'] >= gm]['line_m'].median():5.1f} m")
    print(f"\nSaved: {f_shape.name}, {f_time.name}, {f_csv.name}")

    tab, goal = before_after_goal(args.match_id, fr_tab, teams)
    if tab is not None:
        f_ba = OUTPUT_DIR / f"before_after_goal_{name}.png"
        plot_before_after(tab, goal, teams, f_ba)
        tab.to_csv(OUTPUT_DIR / f"before_after_goal_{name}.csv", index=False)
        print("\nBefore v after the first goal:")
        print(tab.set_index(["team", "phase"]).T.to_string())
        print(f"Saved: {f_ba.name}")

    if args.moments:
        moments = pd.read_csv(args.moments, encoding="utf-8-sig")
        res = moment_shapes(moments, norm, {**templates_all, **shapes}, teams)
        f_mom = OUTPUT_DIR / f"video_formations_key_moments_{name}.png"
        plot_moments(res, teams, f_mom)
        tab = pd.DataFrame([{k: v for k, v in r.items() if k not in teams + ["label", "caption"]}
                            for r in res])
        tab.to_csv(OUTPUT_DIR / f"video_formations_key_moments_{name}.csv", index=False)
        print("\nKey moments (from the TV pictures):")
        print(tab.drop(columns=["mapped"]).to_string(index=False))
        print(f"Saved: {f_mom.name}")


if __name__ == "__main__":
    main()
