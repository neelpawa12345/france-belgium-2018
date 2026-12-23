"""
Step 6 - Find players in top-down drone footage, using their shadows.

Run:  python 06_detect_players_aerial.py videos/aerial_match.mp4

Why not YOLO here?
  YOLO learned what people look like from the side (photos). From straight
  above, a player is a tiny dot, so YOLO finds almost nobody. But on a sunny
  day every player casts a long, thin, dark shadow, and grass is bright green.
  So we can find players with plain image processing, no AI needed:

  1. Keep only the dark pixels in each frame (shadows, plus dark kit).
  2. Group touching dark pixels into "blobs".
  3. Keep blobs that are shadow-shaped: long and thin, not too big or small.
     That throws away specks, dirt patches and big merged crowds.
  4. Track blobs from frame to frame (supervision's ByteTrack) so each player
     keeps the same ID number.

Bonus: because the camera looks straight down, a position in the picture is
roughly a position on the pitch - but only while the camera stays still.
In the Mixkit clips the drone drifts, so the heatmap trails mix player movement
with camera movement. Fixing that (pinning pitch lines each frame) is a later step.

Saves: a video with boxes + IDs, a CSV of every detection, and a heatmap.
Works best on sunny clips filmed from directly above.
"""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import supervision as sv

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ---- Settings you can tweak ----
DARKNESS = 80            # pixels darker than this (0-255) count as shadow
MIN_LENGTH = 20          # shadow must be at least this many pixels long
MAX_LENGTH = 90          # ...and no longer than this (bigger = a merged crowd)
MIN_STRETCH = 1.8        # length / width: shadows are long and thin

if len(sys.argv) < 2:
    sys.exit("Please give a video file, e.g.  python 06_detect_players_aerial.py videos/aerial_match.mp4")
video_path = Path(sys.argv[1])


def find_shadows(frame):
    """Return the boxes [x1, y1, x2, y2] of every shadow-shaped dark blob."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, DARKNESS))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # fill small gaps
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    boxes = []
    for x, y, w, h, _area in stats[1:]:            # stats[0] is the background
        length, width = max(w, h), max(min(w, h), 1)
        if MIN_LENGTH <= length <= MAX_LENGTH and length / width >= MIN_STRETCH:
            boxes.append([x, y, x + w, y + h])
    return np.array(boxes, dtype=float).reshape(-1, 4)


video_info = sv.VideoInfo.from_video_path(str(video_path))
tracker = sv.ByteTrack(frame_rate=video_info.fps)
box_drawer = sv.BoxAnnotator(thickness=2)
label_drawer = sv.LabelAnnotator(text_scale=0.4, text_padding=2)
out_video = OUTPUT_DIR / f"aerial_{video_path.stem}.mp4"

rows = []
with sv.VideoSink(str(out_video), video_info) as sink:
    for frame_number, frame in enumerate(sv.get_video_frames_generator(str(video_path))):
        boxes = find_shadows(frame)
        detections = sv.Detections(xyxy=boxes, confidence=np.ones(len(boxes)),
                                   class_id=np.zeros(len(boxes), dtype=int))
        detections = tracker.update_with_detections(detections)

        for (x1, y1, x2, y2), track_id in zip(detections.xyxy, detections.tracker_id):
            rows.append({"frame": frame_number, "track_id": int(track_id),
                         "x_pixel": round((x1 + x2) / 2, 1), "y_pixel": round((y1 + y2) / 2, 1)})

        labels = [f"#{t}" for t in detections.tracker_id]
        annotated = box_drawer.annotate(frame.copy(), detections)
        annotated = label_drawer.annotate(annotated, detections, labels)
        sink.write_frame(annotated)

positions = pd.DataFrame(rows)
positions.to_csv(OUTPUT_DIR / f"aerial_positions_{video_path.stem}.csv", index=False)

per_frame = positions.groupby("frame").size()
seen_long = positions.groupby("track_id").size()
print(f"Frames: {video_info.total_frames} ({video_info.total_frames / video_info.fps:.0f} s)")
print(f"Players per frame: average {per_frame.mean():.1f}, max {per_frame.max()}")
print(f"Track IDs: {len(seen_long)} in total, {int((seen_long >= video_info.fps).sum())} followed for 1+ second")

# ---- Heatmap: where were players most of the time? ----
fig, ax = plt.subplots(figsize=(10, 6))
first_frame = next(sv.get_video_frames_generator(str(video_path)))
ax.imshow(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB), alpha=0.5)
ax.hexbin(positions["x_pixel"], positions["y_pixel"], gridsize=40, cmap="Reds", mincnt=1, alpha=0.8)
ax.set_title(f"Where players spent their time: {video_path.name}")
ax.axis("off")
heatmap_file = OUTPUT_DIR / f"aerial_heatmap_{video_path.stem}.png"
fig.savefig(heatmap_file, dpi=130, bbox_inches="tight")

print(f"\nSaved video with boxes to {out_video}")
print(f"Saved positions table and heatmap to {OUTPUT_DIR}")
