"""Single signer. Full-frame pose + YOLO hand crops, in original image coordinates."""

import os
import time
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import cv2
import numpy as np

ASSETS = ("hand.onnx", "hand_landmarker.task", "pose_landmarker_lite.task")


def crop_box(box, width, height):
    x, y, r, b = box
    side = max(r - x, b - y) * 0.75
    cx, cy = (x + r) / 2, (y + b) / 2
    a, t = max(0, int(cx - side)), max(0, int(cy - side))
    c, d = min(width, int(np.ceil(cx + side))), min(height, int(np.ceil(cy + side)))
    if min(c - a, d - t) >= 12:
        return a, t, c, d


def restore(points, box, size):
    x, y, r, b = box
    return (points * (r - x, b - y) + (x, y)) / size


def detect(net, rgb):
    h, w = rgb.shape[:2]
    scale = 640 / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (640 - nw) // 2, (640 - nh) // 2
    padded = np.full((640, 640, 3), 114, np.uint8)
    padded[y : y + nh, x : x + nw] = cv2.resize(rgb, (nw, nh))
    net.setInput(cv2.dnn.blobFromImage(padded, 1 / 255.0))
    out = net.forward()
    if out.ndim != 3 or out.shape[:2] != (1, 5):
        raise ValueError(f"需要单类别手部 ONNX [1,5,N]，实际 {out.shape}")
    rows = out[0].T
    rows = rows[
        (rows[:, 4] > 0.35) & np.isfinite(rows).all(1) & (rows[:, 2:4] > 0).all(1)
    ]
    if not len(rows):
        return []
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), 0.35, 0.5)
    result = []
    for i in np.asarray(keep).reshape(-1)[:4]:
        l, t, dw, dh = boxes[i]
        result.append(
            (
                (l - x) * w / nw,
                (t - y) * h / nh,
                (l + dw - x) * w / nw,
                (t + dh - y) * h / nh,
            )
        )
    return result


def pair(pose, hands, size):
    """Minimum total wrist distance with a rejection cost for each unmatched side."""
    if not hands:
        return {}
    wrists = pose[[15, 16]] * size
    shoulder = np.linalg.norm((pose[11] - pose[12]) * size)
    if not np.isfinite(shoulder) or shoulder < 5:
        return {}
    limit = max(20.0, shoulder * 0.65)
    dist = np.linalg.norm(
        wrists[:, None] - np.array([p[0] for p in hands]) * size, axis=2
    )
    dist[~np.isfinite(dist) | (dist >= limit)] = np.inf
    options = range(-1, len(hands))
    best = min(
        ((a, b) for a, b in product(options, repeat=2) if a != b or a == -1),
        key=lambda ab: sum(limit if j < 0 else dist[i, j] for i, j in enumerate(ab)),
    )
    return {i: hands[j] for i, j in enumerate(best) if j >= 0}


class Tracker:
    def __init__(self, net, hand_fn, stride):
        self.net, self.hand_fn, self.stride = net, hand_fn, stride
        self.next_boxes = []
        self.calls = 0

    def step(self, rgb, pose, index):
        h, w = rgb.shape[:2]
        size = np.array([w, h])
        boxes = self.next_boxes
        if not boxes or index % self.stride == 0:
            boxes = detect(self.net, rgb)
            self.calls += 1
        candidates = []
        for raw in boxes:
            box = crop_box(raw, w, h)
            if box is None:
                continue
            l, t, r, b = box
            local = self.hand_fn(np.ascontiguousarray(rgb[t:b, l:r]))
            if local is None:
                continue
            pts = restore(local, box, size)
            if np.isfinite(pts).all() and not any(
                np.linalg.norm((p[0] - pts[0]) * size) < 8 for p in candidates
            ):
                candidates.append(pts)
        matched = pair(pose, candidates, size)
        self.next_boxes = []
        if len(matched) == len(boxes):
            for points in matched.values():
                px = points * size
                self.next_boxes.append((*px.min(0), *px.max(0)))
        row = np.full((543, 2), np.nan, np.float32)
        row[:33] = pose
        for side, pts in matched.items():
            start = 501 + 21 * side
            row[start : start + 21] = pts
        return row


def extract_roi(video, root, stride):
    from .extract_mediapipe import _mediapipe_modules, _normalized_points

    mp, v, Base = _mediapipe_modules()
    model, hand, pose = [root / name for name in ASSETS]
    net = cv2.dnn.readNetFromONNX(np.frombuffer(model.read_bytes(), np.uint8))

    def image(rgb):
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    rows, timings = [], []
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(video))
        stack.callback(cap.release)
        if not cap.isOpened():
            raise RuntimeError(f"视频打不开 {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30
        body = stack.enter_context(
            v.PoseLandmarker.create_from_options(
                v.PoseLandmarkerOptions(
                    base_options=Base(model_asset_buffer=pose.read_bytes()),
                    running_mode=v.RunningMode.VIDEO,
                )
            )
        )
        hands = stack.enter_context(
            v.HandLandmarker.create_from_options(
                v.HandLandmarkerOptions(
                    base_options=Base(model_asset_buffer=hand.read_bytes()), num_hands=1
                )
            )
        )

        def landmarks(crop):
            found = hands.detect(image(crop)).hand_landmarks
            if found:
                return _normalized_points(found[0], 21)

        tracker = Tracker(net, landmarks, stride)
        while True:
            start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = body.detect_for_video(
                image(rgb), round(len(rows) * max(1, 1000 / fps))
            )
            pts = result.pose_landmarks[0] if result.pose_landmarks else []
            skeleton = _normalized_points(pts, 33)
            for j in (15, 16):
                if pts and (pts[j].visibility or 0) < 0.35:
                    skeleton[j] = np.nan
            rows.append(tracker.step(rgb, skeleton, len(rows)))
            timings.append((time.perf_counter() - start) * 1000)
    if not rows:
        raise ValueError("视频为空")
    return np.stack(rows), {
        "decoded_frames": len(rows),
        "backend": "roi",
        "stride": stride,
        "yolo_calls": tracker.calls,
        "p95_ms": round(float(np.percentile(timings, 95)), 2),
    }


def extract(video, baseline, **kwargs):
    mode = os.environ.get("HAND_MODE", "auto")
    if mode not in ("auto", "roi", "base"):
        raise ValueError("HAND_MODE 应为 auto、roi 或 base")
    root = Path(kwargs["model_path"]).parent
    missing = [n for n in ASSETS if not (root / n).is_file()]
    if mode == "roi" and missing:
        raise FileNotFoundError("缺少 " + ", ".join(missing))
    if mode == "base" or missing:
        kp, meta = baseline(video, **kwargs)
        return kp, dict(meta, backend="base", missing=missing if mode == "auto" else [])
    stride = int(os.environ.get("HAND_STRIDE", "3"))
    if not 1 <= stride <= 10:
        raise ValueError("HAND_STRIDE 应在 1 到 10 之间")
    return extract_roi(video, root, stride)
