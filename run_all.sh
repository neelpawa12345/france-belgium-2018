#!/usr/bin/env bash
# run_all.sh - run the whole Soccer Playbook pipeline in order.
#
#   bash run_all.sh                         data only: StatsBomb analysis + charts (a few minutes)
#   bash run_all.sh videos/fra_bel.mov      also the video pipeline on your recording (~30-40 min)
#
# Settings (optional, as environment variables):
#   MATCH_ID=8655   the StatsBomb match the video shows (8655 = France v Belgium)
#   NAME=fra_bel    short name used in the output file names
#   LONG=1          also track a whole second half for script 11 (about an hour more)
#
# Scripts 04 and 06 need their own stock clips, so they are not run here.
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
export MPLBACKEND=Agg          # save charts without opening windows (they would pause the run)
MATCH_ID="${MATCH_ID:-8655}"
NAME="${NAME:-fra_bel}"
VIDEO="${1:-}"

step() { printf '\n==== %s ====\n' "$*"; }

if [ ! -x "$PY" ]; then
  step "Setting up the Python environment (first run only)"
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi

step "1. StatsBomb analysis (scripts 01, 02, 03, 05, 07)"
for s in 01_explore_match 02_average_formation 03_cluster_attacks 05_team_tournament 07_tournament_shapes_and_attacks; do
  echo "-- $s"
  "$PY" "$s.py"
done

step "2. Attack shapes (10), match momentum (15) and formations (18)"
"$PY" 10_attack_shapes.py --match-id "$MATCH_ID"
"$PY" 15_momentum.py --match-id "$MATCH_ID"
"$PY" 18_formation_conclusions.py --match-id "$MATCH_ID"
"$PY" 20_leading_teams.py --match-id "$MATCH_ID"      # all 64 matches: the first run downloads about 180 MB
"$PY" 21_getting_into_the_box.py --match-id "$MATCH_ID"

if [ -z "$VIDEO" ]; then
  step "Done (data only). Add a video path to run the video pipeline too."
  exit 0
fi
if [ ! -f "models/football-pitch-detection.pt" ]; then
  echo "The radar needs models/football-pitch-detection.pt - see step 4 of 'Setting it up' in the README."
  exit 1
fi

step "3. Key moments: read the TV clock (script 09)"
"$PY" 09_find_key_moments.py "$VIDEO" --match-id "$MATCH_ID" --name "$NAME"

step "4. Radar highlights reel (script 08 --radar)"
"$PY" 08_broadcast_yolo.py "$VIDEO" --moments "outputs/key_moments_${NAME}.csv" --radar --name "${NAME}_radar"
"$PY" 10_attack_shapes.py --match-id "$MATCH_ID" --moments "outputs/key_moments_${NAME}.csv" \
      --video-tracks "outputs/broadcast_${NAME}_radar_tracks.csv"

RADAR_TRACKS="outputs/broadcast_${NAME}_radar_tracks.csv"
HALF_TRACKS=""
if [ "${LONG:-0}" = "1" ]; then
  step "4b. A whole second half at 5 frames a second (LONG=1)"
  # where the second half starts in the video, from script 09's clock readings
  HALF=$("$PY" - "outputs/key_moments_${NAME}_clock.csv" <<'PYEOF'
import importlib.util, sys
import pandas as pd
spec = importlib.util.spec_from_file_location("km", "09_find_key_moments.py")
km = importlib.util.module_from_spec(spec); spec.loader.exec_module(km)
c = pd.read_csv(sys.argv[1])
r = [x for x in km.split_halves(list(zip(c.video_s, c.clock_s))) if x[2] == 2]
print(int(r[0][0] - (r[0][1] - 2700)) if r else 0)
PYEOF
)
  "$PY" 08_broadcast_yolo.py "$VIDEO" --start "$HALF" --fps 5 --no-cards --radar --name "${NAME}_2nd_half"
  HALF_TRACKS="outputs/broadcast_${NAME}_2nd_half_tracks.csv"
fi

step "5. Team shape and before/after the goal (script 11)"
"$PY" 11_video_formations.py $HALF_TRACKS "$RADAR_TRACKS" --clock "outputs/key_moments_${NAME}_clock.csv" \
      --moments "outputs/key_moments_${NAME}.csv" --match-id "$MATCH_ID" --name "$NAME"

step "6. Tactics drawn on the highlights (script 12)"
"$PY" 12_tactical_video.py "$VIDEO" --radar-summary "outputs/broadcast_${NAME}_radar_summary.json" \
      --tracks "$RADAR_TRACKS" --extra-tracks $HALF_TRACKS \
      --moments "outputs/key_moments_${NAME}.csv" --clock "outputs/key_moments_${NAME}_clock.csv" \
      --story "outputs/before_after_goal_${NAME}.csv" --name "${NAME}_tactical"

step "7. Tactical moments: pick, track and analyse (scripts 14, 08, 13)"
"$PY" 14_tactical_moments.py --match-id "$MATCH_ID" --clock "outputs/key_moments_${NAME}_clock.csv" --name "$NAME"
"$PY" 08_broadcast_yolo.py "$VIDEO" --moments "outputs/tactical_moments_${NAME}.csv" --radar --no-cards --name "${NAME}_tactics"
"$PY" 13_space_control_video.py "$VIDEO" --radar-summary "outputs/broadcast_${NAME}_tactics_summary.json" \
      --tracks "outputs/broadcast_${NAME}_tactics_tracks.csv" --moments "outputs/tactical_moments_${NAME}.csv" \
      --clock "outputs/key_moments_${NAME}_clock.csv" --match-id "$MATCH_ID" --name "${NAME}_space"

step "8. Ball speed (17), the interactive web page (16) and the shareable video (19)"
BALLS=("outputs/broadcast_${NAME}_tactics_ball.csv" "outputs/broadcast_${NAME}_radar_ball.csv")
if [ -n "$HALF_TRACKS" ]; then BALLS+=("outputs/broadcast_${NAME}_2nd_half_ball.csv"); fi
"$PY" 17_ball_speed.py "${BALLS[@]}" --clock "outputs/key_moments_${NAME}_clock.csv" --match-id "$MATCH_ID" --name "$NAME"
[ -f "outputs/player_names_${NAME}.csv" ] && "$PY" 22_player_speeds.py --match-id "$MATCH_ID" --name "$NAME"
"$PY" 16_web_page.py --tracks "outputs/broadcast_${NAME}_tactics_tracks.csv" \
      --summary "outputs/broadcast_${NAME}_tactics_summary.json" --moments "outputs/tactical_moments_${NAME}.csv" \
      --clock "outputs/key_moments_${NAME}_clock.csv" --match-id "$MATCH_ID" --name "$NAME" --video "$VIDEO"
"$PY" 19_linkedin_video.py --name "$NAME" --match-id "$MATCH_ID"
echo "Open web/index.html by double-clicking it."

step "All done. Videos and charts are in outputs/"
ls -1 outputs/broadcast_"${NAME}"_*.mp4 2>/dev/null || true
