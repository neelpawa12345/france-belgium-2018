"""
pitch_map.py - turn TV pictures into a top-down pitch (helper for scripts 08 and 10)
====================================================================================

The idea in plain English
-------------------------
A TV camera sees the pitch at an angle. A "homography" is a 3x3 matrix that
undoes that angle: it maps every pixel on the grass to a spot on a flat,
top-down pitch measured in metres (105 x 68 m here, origin at the corner
flag on the camera's left, far side).

To find it for every frame:

  1. LANDMARKS   A ready-trained YOLO model (Roboflow's football pitch model)
                 marks up to 32 pitch landmarks - box corners, penalty spots,
                 the halfway line... That gives a rough first homography.
  2. WHITE LINES The painted lines are found in the picture, and the homography
                 is nudged until a drawing of a real pitch sits exactly on them.
                 A fit is only trusted if the lines match AND all visible grass
                 lands on the pitch (stops the fit "cheating").
  3. KEYFRAMES   The main TV camera stands still and only pans/zooms, so the
                 stadium background looks the same in every frame. A few
                 perfectly fitted wide shots are kept as "keyframes"; any other
                 frame is matched to them by the background (SIFT features).
  4. TRACKING    Between frames the camera moves a little; that small move is
                 measured from the background (optical flow) and the previous
                 frame's homography is carried forward, then re-fitted.

Close-ups, crowd shots and other cameras simply get no homography (None), and
the scripts skip them.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
PITCH_MODEL = ROOT / "models" / "football-pitch-detection.pt"

# ---------------------------------------------------------------------------
# The pitch (metres). Krestovsky Stadium (Saint Petersburg) is 105 x 68 m.
# ---------------------------------------------------------------------------
L, W = 105.0, 68.0
PBW, PBL = 40.32, 16.5          # penalty box width / depth
GBW, GBL = 18.32, 5.5           # goal area width / depth
CCR, PS = 9.15, 11.0            # centre circle radius, penalty spot distance

# The 32 landmarks in the order the pitch model outputs them
# (same layout as Roboflow's SoccerPitchConfiguration, but true dimensions)
LANDMARKS = np.array([
    (0, 0), (0, (W - PBW) / 2), (0, (W - GBW) / 2), (0, (W + GBW) / 2), (0, (W + PBW) / 2), (0, W),
    (GBL, (W - GBW) / 2), (GBL, (W + GBW) / 2), (PS, W / 2),
    (PBL, (W - PBW) / 2), (PBL, (W - GBW) / 2), (PBL, (W + GBW) / 2), (PBL, (W + PBW) / 2),
    (L / 2, 0), (L / 2, W / 2 - CCR), (L / 2, W / 2 + CCR), (L / 2, W),
    (L - PBL, (W - PBW) / 2), (L - PBL, (W - GBW) / 2), (L - PBL, (W + GBW) / 2), (L - PBL, (W + PBW) / 2),
    (L - PS, W / 2), (L - GBL, (W - GBW) / 2), (L - GBL, (W + GBW) / 2),
    (L, 0), (L, (W - PBW) / 2), (L, (W - GBW) / 2), (L, (W + GBW) / 2), (L, (W + PBW) / 2), (L, W),
    (L / 2 - CCR, W / 2), (L / 2 + CCR, W / 2)], np.float32)


def pitch_segments():
    """Every painted line as short straight pieces (metres)."""
    segs = [((0, 0), (L, 0)), ((L, 0), (L, W)), ((L, W), (0, W)), ((0, W), (0, 0)),
            ((L / 2, 0), (L / 2, W))]
    for x0, s in ((0.0, 1), (L, -1)):
        for depth, width in ((PBL, PBW), (GBL, GBW)):
            a, b = (W - width) / 2, (W + width) / 2
            segs += [((x0, a), (x0 + s * depth, a)), ((x0 + s * depth, a), (x0 + s * depth, b)),
                     ((x0 + s * depth, b), (x0, b))]
    ang = np.linspace(0, 2 * np.pi, 73)
    circle = np.c_[L / 2 + CCR * np.cos(ang), W / 2 + CCR * np.sin(ang)]
    segs += [(tuple(circle[i]), tuple(circle[i + 1])) for i in range(72)]
    for cx, outside in ((PS, lambda x: x > PBL), (L - PS, lambda x: x < L - PBL)):   # the "D"s
        arc = np.c_[cx + CCR * np.cos(ang), W / 2 + CCR * np.sin(ang)]
        segs += [(tuple(arc[i]), tuple(arc[i + 1])) for i in range(72)
                 if outside(arc[i][0]) and outside(arc[i + 1][0])]
    return segs


def _sample_lines(step):
    pts = []
    for p, q in pitch_segments():
        p, q = np.array(p), np.array(q)
        n = max(2, int(np.linalg.norm(q - p) / step))
        pts.append(p + (q - p) * np.linspace(0, 1, n)[:, None])
    return np.vstack(pts).astype(np.float32)


LINE_POINTS = _sample_lines(0.6)


# ---------------------------------------------------------------------------
# Seeing the grass and the white lines
# ---------------------------------------------------------------------------
def field_mask(frame):
    """The playing surface: the biggest green area, with lines/players filled in."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 40, 35), (90, 255, 255))
    fld = cv2.morphologyEx(green, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fld)
    return (lab == 1 + np.argmax(st[1:, 4])) if n > 1 else fld > 0


def line_mask(frame, field, people_boxes):
    """Thin, bright, unsaturated strokes on the grass = painted lines."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    inner = cv2.erode(field.astype(np.uint8), np.ones((9, 9), np.uint8))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    m = ((tophat > 18) & (hsv[..., 1] < 110) & (inner > 0)).astype(np.uint8)
    for x1, y1, x2, y2 in np.asarray(people_boxes).astype(int):
        m[max(0, y1 - 6):y2 + 6, max(0, x1 - 6):x2 + 6] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ext = np.maximum(st[:, 2], st[:, 3])
    fill = st[:, 4] / np.maximum(1, st[:, 2] * st[:, 3])
    keep = ((ext >= 25) & (fill < 0.5)) | (ext >= 60)       # long, thin pieces only
    keep[0] = False
    return keep[lab].astype(np.uint8)


class FrameView:
    """Everything the fitting needs about one frame."""

    def __init__(self, frame, people_boxes):
        self.shape = frame.shape[:2]
        self.field = field_mask(frame)
        self.lines = line_mask(frame, self.field, people_boxes)
        self.dist = cv2.distanceTransform((1 - self.lines).astype(np.uint8),
                                          cv2.DIST_L2, 5).astype(np.float32)
        core = cv2.erode(self.field.astype(np.uint8), np.ones((41, 41), np.uint8))
        ys, xs = np.nonzero(core)
        pick = np.random.default_rng(0).choice(len(xs), min(300, len(xs)), replace=False) \
            if len(xs) else np.array([], int)
        self.grass = np.c_[xs[pick], ys[pick]].astype(np.float32)
        self.grass_ratio = float(self.field.mean())


# ---------------------------------------------------------------------------
# Fitting a homography H (pitch metres -> image pixels)
# ---------------------------------------------------------------------------
def _residuals(H, view, tau):
    p = cv2.perspectiveTransform(LINE_POINTS.reshape(-1, 1, 2), H).reshape(-1, 2)
    h, w = view.shape
    inside = (p[:, 0] >= 0) & (p[:, 0] <= w - 1) & (p[:, 1] >= 0) & (p[:, 1] <= h - 1)
    r = np.zeros(len(p))
    pi = p[inside]
    d = map_coordinates(view.dist, [pi[:, 1], pi[:, 0]], order=1)
    on_grass = map_coordinates(view.field.astype(np.float32), [pi[:, 1], pi[:, 0]], order=0) > 0
    r[inside] = np.where(on_grass, tau * np.tanh(d / tau), 0.5 * tau)
    try:   # all visible grass must land on (or just beside) the pitch
        g = cv2.perspectiveTransform(view.grass.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
        off = np.maximum.reduce([-g[:, 0] - 4, g[:, 0] - L - 4, -g[:, 1] - 4, g[:, 1] - W - 4,
                                 np.zeros(len(g))])
        rg = np.minimum(off * 3.0, 3 * tau)
        rg[~np.isfinite(rg)] = 3 * tau
    except (np.linalg.LinAlgError, cv2.error):
        rg = np.full(len(view.grass), 3 * tau)
    return np.r_[r, rg]


def refine(H0, view, stages=((80.0, 4.0), (30.0, 2.0), (12.0, 0.8), (6.0, 0.3))):
    """Nudge H0 until the projected pitch lines sit on the painted lines."""
    h, w = view.shape
    img4 = np.float32([[w * 0.15, h * 0.35], [w * 0.85, h * 0.35],
                       [w * 0.85, h * 0.95], [w * 0.15, h * 0.95]])
    try:
        tpl4 = cv2.perspectiveTransform(img4.reshape(-1, 1, 2),
                                        np.linalg.inv(H0)).reshape(-1, 2).astype(np.float32)
    except (np.linalg.LinAlgError, cv2.error):
        return H0

    def h_of(x):
        return cv2.getPerspectiveTransform(tpl4, (img4 + 10 * x.reshape(4, 2)).astype(np.float32))

    x = np.zeros(8)
    for tau, step in stages:
        def cost(x, tau=tau):
            return float(np.sum(_residuals(h_of(x), view, tau) ** 2))
        x = minimize(cost, x, method="Powell",
                     options=dict(direc=np.eye(8) * step, xtol=0.02, ftol=1e-4, maxfev=1500)).x
    return h_of(x)


def _explained(H, view):
    """Share of the painted-line pixels that lie on the projected pitch drawing.
    A real fit explains most of the lines the camera sees; a 'cheat' explains few."""
    total = int(view.lines.sum())
    if total < 50:
        return 0.0
    drawn = np.zeros(view.shape, np.uint8)
    for p, q in pitch_segments():
        try:
            a = to_image(H, [p, q])
        except cv2.error:
            continue
        if np.all(np.isfinite(a)) and np.all(np.abs(a) < 20000):
            cv2.line(drawn, tuple(a[0].astype(int)), tuple(a[1].astype(int)), 1, 11)
    return float((drawn & view.lines).sum()) / total


def fit_quality(H, view):
    """(median px from projected lines to painted lines, share within 4 px,
    number of projected line points on the grass, share of grass on the pitch,
    share of painted lines explained by the fit)"""
    p = cv2.perspectiveTransform(LINE_POINTS.reshape(-1, 1, 2), H).reshape(-1, 2)
    h, w = view.shape
    ok = (p[:, 0] >= 0) & (p[:, 0] <= w - 1) & (p[:, 1] >= 0) & (p[:, 1] <= h - 1)
    pi = p[ok]
    d = map_coordinates(view.dist, [pi[:, 1], pi[:, 0]], order=1)
    on = map_coordinates(view.field.astype(np.float32), [pi[:, 1], pi[:, 0]], order=0) > 0
    d = d[on]
    try:
        g = cv2.perspectiveTransform(view.grass.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
        on_pitch = float(np.mean((g[:, 0] > -5) & (g[:, 0] < L + 5) & (g[:, 1] > -5)
                                 & (g[:, 1] < W + 5))) if len(g) else 0.0
    except (np.linalg.LinAlgError, cv2.error):
        on_pitch = 0.0
    if not len(d):
        return 99.0, 0.0, 0, on_pitch, 0.0
    return float(np.median(d)), float(np.mean(d < 4)), int(len(d)), on_pitch, _explained(H, view)


def is_good(q, strict=False):
    med, within, n, on_pitch, explained = q
    if strict:
        return med < 3.0 and within > 0.55 and n > 250 and on_pitch > 0.99 and explained > 0.6
    return med < 4.0 and within > 0.40 and n > 120 and on_pitch > 0.97 and explained > 0.45


def to_pitch(H, pixels):
    """Image pixels (N x 2) -> pitch metres (N x 2)."""
    pts = np.asarray(pixels, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.linalg.inv(H)).reshape(-1, 2)


def to_image(H, metres):
    pts = np.asarray(metres, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


# ---------------------------------------------------------------------------
# Following the camera through a clip
# ---------------------------------------------------------------------------
class Calibrator:
    """Gives a homography per frame (or None), using landmarks, keyframes,
    camera-motion tracking and white-line fitting."""

    def __init__(self, landmark_model=None, refit_every=5):
        from ultralytics import YOLO
        self.kp_model = landmark_model or YOLO(str(PITCH_MODEL))
        self.sift = cv2.SIFT_create(2000)
        self.matcher = cv2.BFMatcher()
        self.keyframes = []           # dicts: t, H, kp, des
        self.refit_every = refit_every
        self.reset()

    def reset(self):
        self.H, self.prev_gray, self.since_fit, self.wait = None, None, 0, 0

    # -- building blocks ----------------------------------------------------
    def _bg_mask(self, shape, boxes, scorebug=None):
        m = np.full(shape, 255, np.uint8)
        if scorebug is not None:
            x, y, w, h = scorebug
            m[max(0, y - 10):y + h + 10, max(0, x - 10):x + w + 10] = 0
        for x1, y1, x2, y2 in np.asarray(boxes).astype(int):
            m[max(0, y1 - 6):y2 + 6, max(0, x1 - 6):x2 + 6] = 0
        return m

    def landmark_guess(self, frame):
        r = self.kp_model.predict(frame, imgsz=640, verbose=False, conf=0.3)[0]
        if r.keypoints is None or len(r.keypoints) == 0:
            return None
        xy = r.keypoints.xy[0].cpu().numpy()
        cf = r.keypoints.conf[0].cpu().numpy()
        ok = cf > 0.5
        if ok.sum() < 4:
            return None
        H, _ = cv2.findHomography(LANDMARKS[ok], xy[ok], cv2.RANSAC, 15.0)
        return H

    def features(self, frame, boxes, scorebug=None):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self.sift.detectAndCompute(g, self._bg_mask(g.shape, boxes, scorebug))

    def _match(self, kd_a, kd_b):
        (ka, da), (kb, db) = kd_a, kd_b
        if da is None or db is None or len(da) < 20 or len(db) < 20:
            return None, 0
        pairs = self.matcher.knnMatch(da, db, k=2)
        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 20:
            return None, len(good)
        pa = np.float32([ka[m.queryIdx].pt for m in good])
        pb = np.float32([kb[m.trainIdx].pt for m in good])
        M, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
        return M, int(inl.sum()) if inl is not None else 0

    def add_keyframe(self, t, H, frame, boxes, scorebug=None):
        kp, des = self.features(frame, boxes, scorebug)
        self.keyframes.append(dict(t=t, H=H, kp=kp, des=des))

    def from_keyframes(self, frame, boxes, view, scorebug=None, t=None):
        """Match the stadium background against every keyframe; refit from the best three.
        (Not just the nearest in time: the camera sees each goal from the same spot
        in both halves, so a first-half keyframe can be the best match late on.)"""
        if not self.keyframes:
            return None, None
        kd = self.features(frame, boxes, scorebug)
        cands = []
        for k in self.keyframes:
            M, n_in = self._match((k["kp"], k["des"]), kd)
            if M is not None and n_in >= 15:
                cands.append((n_in, M, k))
        best = None
        for n_in, M, k in sorted(cands, key=lambda c: -c[0])[:3]:   # best background matches
            H = refine(M @ k["H"], view)
            q = fit_quality(H, view)
            if is_good(q) and (best is None or q[0] < best[1][0]):
                best = (H, q)
        return best if best else (None, None)

    def camera_move(self, gray, boxes, scorebug=None):
        """How the picture moved since the previous frame (homography), from the background."""
        if self.prev_gray is None:
            return None
        small_prev = cv2.resize(self.prev_gray, None, fx=0.5, fy=0.5)
        small = cv2.resize(gray, None, fx=0.5, fy=0.5)
        mask = self._bg_mask(small.shape, np.asarray(boxes) / 2,
                             None if scorebug is None else tuple(int(v / 2) for v in scorebug))
        p0 = cv2.goodFeaturesToTrack(small_prev, 800, 0.01, 7, mask=mask)
        if p0 is None or len(p0) < 20:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(small_prev, small, p0, None, winSize=(21, 21), maxLevel=3)
        ok = st.ravel() == 1
        if ok.sum() < 15:
            return None
        M, _ = cv2.findHomography(p0[ok] * 2, p1[ok] * 2, cv2.RANSAC, 2.0)
        return M

    # -- the per-frame entry point --------------------------------------------
    def update(self, frame, boxes, t=None, cut=False, scorebug=None):
        """Returns (H or None, quality tuple or None, how it was found)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if cut:
            self.reset()
        view = FrameView(frame, boxes)
        if view.grass_ratio < 0.25:                 # close-up / crowd: nothing to map
            self.H, self.prev_gray = None, gray
            return None, None, "no pitch"
        found, how = None, ""
        if self.H is not None:                      # 1. follow the camera
            M = self.camera_move(gray, boxes, scorebug)
            if M is not None:
                H = M @ self.H
                self.since_fit += 1
                if self.since_fit >= self.refit_every:
                    H = refine(H, view, stages=((12.0, 0.8), (6.0, 0.3)))
                    self.since_fit = 0
                q = fit_quality(H, view)
                if is_good(q):
                    found, how = (H, q), "tracked"
        if found is None and self.H is not None:    # 1b. camera moved fast: re-fit from last frame
            H = refine(self.H, view)
            q = fit_quality(H, view)
            if is_good(q):
                found, how = (H, q), "re-fitted"
                self.since_fit = 0
        relock = found is None and self.wait <= 0   # expensive: not on every frame
        if relock:                                  # 2. keyframes (stadium background)
            H, q = self.from_keyframes(frame, boxes, view, scorebug, t)
            if H is not None:
                found, how = (H, q), "keyframe"
                self.since_fit = 0
        if found is None and relock:                # 3. pitch-landmark model
            H0 = self.landmark_guess(frame)
            if H0 is not None:
                H = refine(H0, view)
                q = fit_quality(H, view)
                if is_good(q):
                    found, how = (H, q), "landmarks"
                    self.since_fit = 0
        self.prev_gray = gray
        if found is None:
            self.H = None
            self.wait = 12 if relock else self.wait - 1   # try again in ~half a second
            return None, None, "no fit"
        self.wait = 0
        self.H = found[0]
        return found[0], found[1], how


# ---------------------------------------------------------------------------
# Keyframe library: perfectly fitted wide shots from the whole video (cached)
# ---------------------------------------------------------------------------
def build_keyframes(calib, grab, detect_people, duration, cache, every=30.0, scorebug=None,
                    log=print):
    """Scan the video for wide shots that fit perfectly; cache (time, H) as JSON.
    grab(t) -> cropped frame; detect_people(frame) -> boxes."""
    cache = Path(cache)
    if cache.exists():
        saved = json.loads(cache.read_text())
        for k in saved:
            f = grab(k["t"])
            if f is not None:
                calib.add_keyframe(k["t"], np.array(k["H"]), f, detect_people(f), scorebug)
        log(f"  pitch keyframes: {len(calib.keyframes)} loaded from {cache.name}")
        return
    saved = []
    times = np.arange(5.0, duration - 5, every)
    log(f"  looking for pitch keyframes in {len(times)} frames (one-off, a few minutes)...")
    for t in times:
        f = grab(t)
        if f is None:
            continue
        boxes = detect_people(f)
        view = FrameView(f, boxes)
        if view.grass_ratio < 0.45:
            continue
        H0 = calib.landmark_guess(f)
        if H0 is None:
            continue
        H = refine(H0, view)
        q = fit_quality(H, view)
        if is_good(q, strict=True):
            calib.add_keyframe(float(t), H, f, boxes, scorebug)
            saved.append(dict(t=float(t), H=H.tolist(), q=[round(v, 3) for v in q]))
    cache.write_text(json.dumps(saved))
    log(f"  pitch keyframes: {len(saved)} found and saved to {cache.name}")


# ---------------------------------------------------------------------------
# Drawing a top-down mini-map ("radar")
# ---------------------------------------------------------------------------
def radar(points, colours, size=(420, 272), view_poly=None, ball=None, highlight=None):
    """points: N x 2 metres; colours: N BGR tuples. Returns a BGRA image."""
    w, h = size
    pad = 10
    sx, sy = (w - 2 * pad) / L, (h - 2 * pad) / W

    def px(p):
        return int(pad + p[0] * sx), int(pad + p[1] * sy)

    img = np.zeros((h, w, 4), np.uint8)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (36, 96, 44, 225), -1)
    for p, q in pitch_segments():
        cv2.line(img, px(p), px(q), (230, 240, 230, 255), 1, cv2.LINE_AA)
    if view_poly is not None and len(view_poly) >= 3:
        poly = np.array([px(p) for p in view_poly], np.int32)
        overlay = img.copy()
        cv2.fillPoly(overlay, [poly], (255, 255, 255, 255))
        img = cv2.addWeighted(overlay, 0.12, img, 0.88, 0)
        cv2.polylines(img, [poly], True, (255, 255, 255, 200), 1, cv2.LINE_AA)
    for i, (p, c) in enumerate(zip(points, colours)):
        if not (-3 < p[0] < L + 3 and -3 < p[1] < W + 3):
            continue
        r = 6 if highlight is not None and i == highlight else 5
        cv2.circle(img, px(p), r + 1, (20, 20, 20, 255), -1, cv2.LINE_AA)
        cv2.circle(img, px(p), r, (*c, 255), -1, cv2.LINE_AA)
    if ball is not None and -3 < ball[0] < L + 3 and -3 < ball[1] < W + 3:
        cv2.circle(img, px(ball), 4, (20, 20, 20, 255), -1, cv2.LINE_AA)
        cv2.circle(img, px(ball), 3, (77, 225, 255, 255), -1, cv2.LINE_AA)
    return img


def camera_view_polygon(H, shape):
    """The part of the pitch the camera can see (metres), for the radar."""
    h, w = shape
    corners = np.float32([[0, h * 0.12], [w - 1, h * 0.12], [w - 1, h - 1], [0, h - 1]])
    try:
        poly = to_pitch(H, corners)
    except (np.linalg.LinAlgError, cv2.error):
        return None
    if not np.all(np.isfinite(poly)):
        return None
    return np.clip(poly, [-5, -5], [L + 5, W + 5])


def view_homography(rows):
    """pitch metres -> image pixels for one frame, rebuilt from the players' (feet pixel,
    pitch metre) pairs. None if there are too few players or they stand almost in a line."""
    m = rows.dropna(subset=["pitch_x", "pitch_y"])
    if len(m) < 5:
        return None
    src = m[["pitch_x", "pitch_y"]].to_numpy(np.float32)
    dst = np.c_[(m["x1"] + m["x2"]) / 2, m["y2"]].astype(np.float32)   # feet
    if cv2.contourArea(cv2.convexHull(src)) < 60:
        return None
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        return None
    err = np.linalg.norm(cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2) - dst, axis=1)
    return H if np.median(err) < 3.0 else None


def line_in_shot(H, shape, x_deepest, own_goal_x, margin=8.0):
    """Is the grass behind the deepest defender on screen (towards his own goal)?
    If not, a deeper defender may be out of shot, so the back line is unknown."""
    if H is None:
        return False
    poly = camera_view_polygon(H, shape)
    if poly is None:
        return False
    if own_goal_x == 0:
        return poly[:, 0].min() <= max(0.0, x_deepest - margin) + 0.5
    return poly[:, 0].max() >= min(L, x_deepest + margin) - 0.5
