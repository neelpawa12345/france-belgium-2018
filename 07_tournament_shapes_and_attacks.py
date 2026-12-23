"""
Step 7 - Formation and attacking styles across a whole tournament.

Run:  python 07_tournament_shapes_and_attacks.py

Scripts 02 and 03 looked at ONE match. This runs the same ideas over every
match the team played (France, World Cup 2018 by default):

  1. Average-position pitch for each match, side by side, so you can see how
     the shape changed from game to game.
  2. Every attacking sequence from the whole tournament clustered together.
     More data (hundreds of moves instead of ~50) gives steadier groups.
     Then a table shows which kinds of attack France used in which match.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from config import COMPETITION_ID, N_CLUSTERS, SEASON_ID, TEAM
from sb_data import load_events, load_lineups, load_matches

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
slug = TEAM.lower().replace(" ", "_")

matches = load_matches(COMPETITION_ID, SEASON_ID)
matches = matches[(matches["home_team"] == TEAM) | (matches["away_team"] == TEAM)].reset_index(drop=True)


def average_positions(events, lineups):
    """Average x/y of each starter's on-ball actions, up to the team's first substitution."""
    team_events = events[events["team.name"] == TEAM]
    starters = lineups[(lineups["team"] == TEAM) & lineups["started"]].set_index("player_id")
    subs = team_events[team_events["type.name"] == "Substitution"]
    cutoff = subs["minute"].min() if len(subs) else 999
    on_ball = team_events[(team_events["minute"] < cutoff) & team_events["x"].notna()
                          & team_events["player.id"].isin(starters.index)]
    avg = on_ball.groupby("player.id").agg(x=("x", "mean"), y=("y", "mean"), touches=("x", "size"))
    avg["name"] = starters.loc[avg.index, "player"].str.split().str[-1]   # surname
    avg["number"] = starters.loc[avg.index, "jersey_number"].astype(int)
    return avg, cutoff


def attacking_sequences(events, match_label):
    """One row per possession where the team made 3+ passes/carries/shots."""
    actions = events[(events["possession_team.name"] == TEAM) & (events["team.name"] == TEAM)
                     & events["type.name"].isin(["Pass", "Carry", "Shot"])].copy()
    actions["end_x"] = actions["pass_end_x"].fillna(actions["carry_end_x"]).fillna(actions["x"])
    actions["end_y"] = actions["pass_end_y"].fillna(actions["carry_end_y"]).fillna(actions["y"])
    actions["seconds"] = actions["minute"] * 60 + actions["second"]
    rows, paths = [], {}
    for pid, seq in actions.groupby("possession"):
        if len(seq) < 3:
            continue
        seq = seq.sort_values("index")
        key = f"{match_label}_{pid}"
        rows.append({
            "sequence": key, "match": match_label,
            "start_x": seq["x"].iloc[0], "start_y": seq["y"].iloc[0],
            "end_x": seq["end_x"].iloc[-1], "end_y": seq["end_y"].iloc[-1],
            "n_actions": len(seq), "duration_s": seq["seconds"].iloc[-1] - seq["seconds"].iloc[0],
            "forward_m": seq["end_x"].iloc[-1] - seq["x"].iloc[0],
            "width_used": max(seq["y"].max(), seq["end_y"].max()) - min(seq["y"].min(), seq["end_y"].min()),
            "ended_in_shot": int((seq["type.name"] == "Shot").any()),
        })
        paths[key] = (list(seq["x"]) + [seq["end_x"].iloc[-1]], list(seq["y"]) + [seq["end_y"].iloc[-1]])
    return rows, paths


# ---- Load every match once ----
pitch = Pitch(pitch_type="statsbomb", pitch_color="#22312b", line_color="#c7d5cc")
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
all_rows, all_paths, match_order = [], {}, []

for i, m in matches.iterrows():
    events, lineups = load_events(m["match_id"]), load_lineups(m["match_id"])
    opponent = m["away_team"] if m["home_team"] == TEAM else m["home_team"]
    match_order.append(opponent)
    home_goals, away_goals = m["score"].split("-")
    score = f"{home_goals}-{away_goals}" if m["home_team"] == TEAM else f"{away_goals}-{home_goals}"
    starting = events[(events["type.name"] == "Starting XI") & (events["team.name"] == TEAM)].iloc[0]
    formation = "-".join(str(int(starting["tactics.formation"])))

    # Formation pitch for this match
    avg, cutoff = average_positions(events, lineups)
    ax = axes.flat[i]
    pitch.draw(ax=ax)
    pitch.scatter(avg["x"], avg["y"], s=avg["touches"] * 6, color="#4c9be8",
                  edgecolors="white", linewidth=1.2, zorder=2, ax=ax)
    for _, r in avg.iterrows():
        pitch.annotate(str(r["number"]), (r["x"], r["y"]), ax=ax, color="white", ha="center",
                       va="center", fontsize=9, fontweight="bold", zorder=3)
        pitch.annotate(r["name"], (r["x"], r["y"] - 5), ax=ax, color="white", ha="center",
                       va="center", fontsize=7, zorder=3)
    ax.set_title(f"vs {opponent} ({m['stage']}): {score}\nlisted as {formation}, to {cutoff}'",
                 fontsize=11)

    rows, paths = attacking_sequences(events, opponent)
    all_rows += rows
    all_paths.update(paths)

axes.flat[-1].axis("off")
axes.flat[-1].text(0.5, 0.5, "Dots = average position of\neach starter's on-ball actions,\n"
                   "until the first substitution.\nBigger dot = more touches.\n\n"
                   "Attacking left to right.", ha="center", va="center", fontsize=12)
fig.suptitle(f"{TEAM}: average shape in every match", fontsize=16)
formations_file = OUTPUT_DIR / f"{slug}_formations_all_matches.png"
fig.savefig(formations_file, dpi=130, bbox_inches="tight")
print(f"Saved formation grid to {formations_file}")

# ---- Cluster every attacking sequence from the tournament ----
seqs = pd.DataFrame(all_rows).set_index("sequence")
features = ["start_x", "start_y", "end_x", "end_y", "n_actions", "duration_s", "forward_m", "width_used"]
X = StandardScaler().fit_transform(seqs[features])
seqs["cluster"] = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=42).fit_predict(X)
print(f"\n{len(seqs)} attacking sequences across {len(matches)} matches")

profile = seqs.groupby("cluster").agg(
    sequences=("n_actions", "size"), start_x=("start_x", "mean"), end_x=("end_x", "mean"),
    actions=("n_actions", "mean"), duration_s=("duration_s", "mean"),
    forward_m=("forward_m", "mean"), width_used=("width_used", "mean"),
    shot_rate=("ended_in_shot", "mean"),
).round(2)
print("\nCluster profiles (averages):")
print(profile.to_string())

# Which kinds of attack did they use against whom? (% of that match's sequences)
mix = pd.crosstab(seqs["match"], seqs["cluster"], normalize="index").loc[match_order]
print("\nShare of each match's attacks in each cluster:")
print((mix * 100).round(0).astype(int).astype(str).add("%").to_string())

# Plot each cluster on its own pitch
colours = plt.cm.Set2.colors
fig2, axes2 = plt.subplots(1, N_CLUSTERS, figsize=(5 * N_CLUSTERS, 4.6))
for c, ax in enumerate(axes2):
    pitch.draw(ax=ax)
    for key in seqs.index[seqs["cluster"] == c]:
        xs, ys = all_paths[key]
        pitch.plot(xs, ys, ax=ax, color=colours[c % len(colours)], alpha=0.35, lw=1)
        pitch.scatter(xs[-1], ys[-1], ax=ax, s=10, color="white", zorder=3)
    p = profile.loc[c]
    ax.set_title(f"Cluster {c}: {int(p['sequences'])} moves\n{p['actions']:.0f} actions, "
                 f"{p['forward_m']:.0f}m forward, {p['shot_rate']:.0%} shots", fontsize=11)
fig2.suptitle(f"{TEAM}: types of attack across the whole tournament "
              f"(white dot = where the move ended, attacking left to right)", fontsize=14)
fig2.tight_layout()
clusters_file = OUTPUT_DIR / f"{slug}_attack_clusters_tournament.png"
fig2.savefig(clusters_file, dpi=130, bbox_inches="tight")
seqs.to_csv(OUTPUT_DIR / f"{slug}_attack_sequences_tournament.csv")
mix.round(3).to_csv(OUTPUT_DIR / f"{slug}_attack_mix_by_match.csv")
print(f"\nSaved cluster chart to {clusters_file}")
print("Saved the sequence table and attack mix table as CSVs too.")
plt.show()
