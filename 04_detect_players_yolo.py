"""
Step 4 - Find players and the ball in match video with YOLO.

Run:  python 04_detect_players_yolo.py path/to/clip.mp4

What is YOLO?
  "You Only Look Once" is a computer-vision model. You give it an image and it
  draws boxes around the things it recognises, with a label and a confidence
  score (0-1). A video is just many images (frames) in a row.

What this script does:
  1. Loads a small, ready-trained YOLO model (yolo11n = "nano", the fastest).
     It was trained on everyday photos, so it already knows "person" and
     "sports ball". We don't have to train anything.
  2. Runs it on every frame and *tracks* each person, so the same player keeps
     the same ID number from frame to frame.
  3. Saves a copy of the video with boxes drawn on it, plus a CSV table of every
     detection (frame, ID, label, position) that you can open in Excel or SPSS.

Things to know (limitations):
  - "person" includes referees, coaches and fans near the pitch.
  - It doesn't know which team a player is on.
  - The ball is small and often missed, especially in wide TV shots.
  - Positions are in pixels on the screen, not metres on the pitch, and the
    camera moves. Turning pixels into pitch positions is a later step.
  - Use short clips (10-30 seconds) to start: it's slow on a laptop.
"""

import sys
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

PERSON, BALL = 0, 32          # YOLO's class numbers for "person" and "sports ball"
MIN_CONFIDENCE = 0.3          # ignore boxes YOLO is less than 30% sure about

if len(sys.argv) < 2:
    sys.exit("Please give a video file, e.g.  python 04_detect_players_yolo.py videos/clip.mp4")
video_path = Path(sys.argv[1])
if not video_path.exists():
    sys.exit(f"Can't find the video file: {video_path}")

# 1. Load the model. The first time, ultralytics downloads the weights file
#    (yolo11n.pt, about 5 MB) and keeps it in this folder for next time.
model = YOLO("yolo11n.pt")

# 2. Detect + track, frame by frame. stream=True hands us one frame at a time,
#    so a long video doesn't fill up the computer's memory.
results = model.track(
    source=str(video_path),
    classes=[PERSON, BALL],
    conf=MIN_CONFIDENCE,
    persist=True,                 # remember IDs between frames
    stream=True,
    save=True,                    # save the video with boxes drawn on
    project=str(OUTPUT_DIR),
    name="yolo_" + video_path.stem,
    exist_ok=True,
    verbose=False,
)

rows = []
for frame_number, result in enumerate(results):
    boxes = result.boxes
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        rows.append({
            "frame": frame_number,
            "track_id": int(boxes.id[i]) if boxes.id is not None else None,
            "label": model.names[int(boxes.cls[i])],
            "confidence": round(float(boxes.conf[i]), 3),
            # For a person we use the middle of the bottom of the box = their feet.
            "x_pixel": round((x1 + x2) / 2, 1),
            "y_pixel": round(y2, 1),
        })
    if frame_number % 50 == 0:
        print(f"  processed frame {frame_number}")

detections = pd.DataFrame(rows)
csv_file = OUTPUT_DIR / f"yolo_detections_{video_path.stem}.csv"
detections.to_csv(csv_file, index=False)

# 3. A quick summary.
if detections.empty:
    print("YOLO found nothing. Try a clearer clip or lower MIN_CONFIDENCE.")
else:
    per_frame = detections[detections["label"] == "person"].groupby("frame").size()
    ball_frames = detections.loc[detections["label"] == "sports ball", "frame"].nunique()
    n_frames = detections["frame"].max() + 1
    print(f"\nFrames processed: {n_frames}")
    print(f"People per frame: average {per_frame.mean():.1f}, max {per_frame.max()}")
    print(f"Different people tracked (IDs): {detections.loc[detections['label'] == 'person', 'track_id'].nunique()}")
    print(f"Ball spotted in {ball_frames} of {n_frames} frames ({ball_frames / n_frames:.0%})")

print(f"\nSaved detections table to {csv_file}")
print(f"Saved video with boxes to {OUTPUT_DIR / ('yolo_' + video_path.stem)}")
