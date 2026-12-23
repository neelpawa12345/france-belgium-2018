"""
Step 3 - Group a team's attacking moves into types using clustering.

Run:  python 03_cluster_attacks.py

1. StatsBomb numbers every spell of possession. We take each spell where our
   team had the ball and made at least 3 passes / carries / shots.
   That is one "attacking sequence".
2. We describe each sequence with a few numbers ("features"): where it started,
   where it ended, how many actions, how long it took, how far forward it went.
3. K-means clustering puts similar sequences in the same group, the same idea
   as cluster analysis in SPSS (Analyze > Classify > K-Means Cluster).
4. We draw every group on its own pitch so you can see the attacking patterns.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import MATCH_ID, N_CLUSTERS, TEAM
from sb_data import load_events

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

events = load_events(MATCH_ID)

# ---- 1. Keep only our team's on-ball actions while they had possession ----
actions = events[
    (events["possession_team.name"] == TEAM)
    & (events["team.name"] == TEAM)
    & (events["type.name"].isin(["Pass", "Carry", "Shot"]))
].copy()

# Where did each action finish? A pass ends where it was received, a carry
# where the dribble stopped, and for a shot we use where it was struck.
actions["end_x"] = actions["pass_end_x"].fillna(actions["carry_end_x"]).fillna(actions["x"])
actions["end_y"] = actions["pass_end_y"].fillna(actions["carry_end_y"]).fillna(actions["y"])
actions["seconds"] = actions["minute"] * 60 + actions["second"]

# ---- 2. Turn each possession into one row of features ----
rows = []
for possession_id, seq in actions.groupby("possession"):
    if len(seq) < 3:
        continue  # too short to call an attack
    seq = seq.sort_values("index")
    rows.append({
        "possession": possession_id,
        "start_x": seq["x"].iloc[0],
        "start_y": seq["y"].iloc[0],
        "end_x": seq["end_x"].iloc[-1],
        "end_y": seq["end_y"].iloc[-1],
        "n_actions": len(seq),
        "duration_s": seq["seconds"].iloc[-1] - seq["seconds"].iloc[0],
        "forward_m": seq["end_x"].iloc[-1] - seq["x"].iloc[0],
        "width_used": max(seq["y"].max(), seq["end_y"].max()) - min(seq["y"].min(), seq["end_y"].min()),
        "ended_in_shot": int((seq["type.name"] == "Shot").any()),
    })
sequences = pd.DataFrame(rows).set_index("possession")
print(f"{TEAM}: {len(sequences)} attacking sequences with 3+ actions in match {MATCH_ID}")

# ---- 3. Cluster ----
feature_cols = ["start_x", "start_y", "end_x", "end_y", "n_actions", "duration_s", "forward_m", "width_used"]
# StandardScaler puts every feature on the same scale (mean 0, sd 1), so
# "duration in seconds" doesn't outweigh "position in metres". Same as z-scores.
X = StandardScaler().fit_transform(sequences[feature_cols])

# Silhouette score: how well separated the groups are (closer to 1 = better).
# Use it as a guide when choosing N_CLUSTERS in config.py.
print("\nSilhouette score for different numbers of clusters:")
for k in range(2, 7):
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    print(f"  k={k}: {silhouette_score(X, labels):.3f}")

kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=42)
sequences["cluster"] = kmeans.fit_predict(X)

# Profile each cluster: the average of each feature (like SPSS "final cluster centres").
profile = sequences.groupby("cluster").agg(
    sequences=("n_actions", "size"),
    start_x=("start_x", "mean"),
    end_x=("end_x", "mean"),
    actions=("n_actions", "mean"),
    duration_s=("duration_s", "mean"),
    forward_m=("forward_m", "mean"),
    width_used=("width_used", "mean"),
    shot_rate=("ended_in_shot", "mean"),
).round(1)
print(f"\nCluster profiles (k={N_CLUSTERS}):")
print(profile.to_string())

# ---- 4. Draw each cluster on its own pitch ----
pitch = Pitch(pitch_type="statsbomb", pitch_color="#22312b", line_color="#c7d5cc")
fig, axes = pitch.grid(nrows=1, ncols=N_CLUSTERS, figheight=5, title_height=0.08,
                       endnote_height=0, axis=False, grid_height=0.8)
colours = plt.cm.Set2.colors

for c, ax in enumerate(axes["pitch"]):
    for possession_id in sequences.index[sequences["cluster"] == c]:
        seq = actions[actions["possession"] == possession_id].sort_values("index")
        xs = list(seq["x"]) + [seq["end_x"].iloc[-1]]
        ys = list(seq["y"]) + [seq["end_y"].iloc[-1]]
        pitch.plot(xs, ys, ax=ax, color=colours[c % len(colours)], alpha=0.5, lw=1.5)
        pitch.scatter(xs[-1], ys[-1], ax=ax, s=25, color="white", zorder=3)
    p = profile.loc[c]
    ax.set_title(f"Cluster {c}: {int(p['sequences'])} moves\n"
                 f"{p['actions']:.0f} actions, {p['forward_m']:.0f}m forward, "
                 f"{p['shot_rate']:.0%} shots", fontsize=10)

axes["title"].text(0.5, 0.5, f"{TEAM} attacking sequences, match {MATCH_ID} "
                   f"(white dot = where the move ended, attacking left to right)",
                   ha="center", va="center", fontsize=13)

out_file = OUTPUT_DIR / f"attack_clusters_{TEAM.lower().replace(' ', '_')}_{MATCH_ID}.png"
fig.savefig(out_file, dpi=150, bbox_inches="tight")
sequences.to_csv(OUTPUT_DIR / f"attack_sequences_{TEAM.lower().replace(' ', '_')}_{MATCH_ID}.csv")
print(f"\nSaved chart to {out_file}")
print("Saved the sequence table as a CSV too (opens in Excel or SPSS).")
plt.show()
