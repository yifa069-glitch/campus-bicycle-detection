"""用 MediaPipe Holistic 从 mp4 提取 543 点，顺序固定为：

    pose 33 -> face 468 -> left_hand 21 -> right_hand 21

MediaPipe 1.3 的 Tasks HolisticLandmarker 会输出 478 个 face landmarks（含虹膜），
本项目只取前 468 个，以对齐数据集的 543 点布局。缺失 landmark 填 NaN。

由 Python 读取模型字节，避免原生库解析包含中文的模型或临时目录路径。
"""
from __future__ import annotations

import argparse
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import load_config
from .keypoints import save_npy_keypoints
from .utils import ensure_dir, log, save_json

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/1/holistic_landmarker.task"
)
FACE_OUT = 468
POSE_OUT = 33
HAND_OUT = 21


def ensure_model(path: str | Path, *, download: bool = False) -> Path:
    p = Path(path)
    if p.is_file() and p.stat().st_size > 1_000_000:
        return p
    if not download:
        raise FileNotFoundError(
            f"MediaPipe Holistic 模型不存在：{p}\n"
            "请把 holistic_landmarker.task 放到该路径，或加 --download-model。\n"
            f"官方地址：{MODEL_URL}"
        )
    ensure_dir(p.parent)
    log(f"下载 Holistic 模型 -> {p}")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as r, p.open("wb") as f:
        shutil.copyfileobj(r, f)
    if p.stat().st_size < 1_000_000:
        raise RuntimeError(f"模型下载不完整：{p} ({p.stat().st_size} bytes)")
    return p


def _normalized_points(landmarks: Any, n: int) -> np.ndarray:
    if not landmarks:
        return np.full((n, 2), np.nan, dtype=np.float32)
    out = np.full((n, 2), np.nan, dtype=np.float32)
    for i, pt in enumerate(list(landmarks)[:n]):
        out[i, 0] = float(pt.x)
        out[i, 1] = float(pt.y)
    return out


def _mediapipe_modules() -> tuple[Any, Any, Any]:
    # 尽量降低 MediaPipe/LiteRT 的 C++ INFO 日志；不影响推理。
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
    except Exception as exc:
        raise RuntimeError(
            "无法导入 mediapipe 1.3 Tasks API。请执行：pip install mediapipe==1.3.0\n"
            f"原始错误：{type(exc).__name__}: {exc}"
        ) from exc
    return mp, vision, BaseOptions


def extract_video(
    video_path: str | Path,
    *,
    model_path: str | Path,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    fps_fallback: float = 30.0,
    max_frames: int = 0,
    verbose: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """返回 (T,543,2) 关键点和元数据；缺失值为 NaN。"""
    import cv2

    vp = Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"视频不存在：{vp}")
    model = ensure_model(model_path)
    mp, vision, BaseOptions = _mediapipe_modules()

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(
            f"OpenCV 无法打开视频：{vp}\n"
            "请确认文件未损坏、编码受支持；中文路径通常可直接打开，若仍失败可先把视频复制到 ASCII 路径。"
        )
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    if not np.isfinite(fps) or fps <= 1e-3:
        fps = float(fps_fallback)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        min_face_detection_confidence=float(min_detection_confidence),
        min_pose_detection_confidence=float(min_detection_confidence),
        min_hand_landmarks_confidence=float(min_tracking_confidence),
    )
    landmarker = vision.HolisticLandmarker.create_from_options(options)
    rows: list[np.ndarray] = []
    face_counts: list[int] = []
    pose_counts: list[int] = []
    left_counts: list[int] = []
    right_counts: list[int] = []
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames and frame_index >= int(max_frames):
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(round(frame_index * 1000.0 / max(fps, 1e-3)))
            result = landmarker.detect_for_video(image, timestamp_ms)
            row = np.full((543, 2), np.nan, dtype=np.float32)
            pose = _normalized_points(getattr(result, "pose_landmarks", None), POSE_OUT)
            face = _normalized_points(getattr(result, "face_landmarks", None), FACE_OUT)
            left = _normalized_points(getattr(result, "left_hand_landmarks", None), HAND_OUT)
            right = _normalized_points(getattr(result, "right_hand_landmarks", None), HAND_OUT)
            row[0:33] = pose
            row[33:501] = face
            row[501:522] = left
            row[522:543] = right
            rows.append(row)
            pose_counts.append(int(np.isfinite(pose).any(axis=1).sum()))
            face_counts.append(int(np.isfinite(face).any(axis=1).sum()))
            left_counts.append(int(np.isfinite(left).any(axis=1).sum()))
            right_counts.append(int(np.isfinite(right).any(axis=1).sum()))
            frame_index += 1
            if verbose and frame_index % 50 == 0:
                log(f"  已提取 {frame_index} 帧")
    finally:
        cap.release()
        landmarker.close()

    if not rows:
        raise RuntimeError(f"视频没有可读取帧：{vp}")
    kp = np.stack(rows, axis=0).astype(np.float32)
    meta = {
        "source_video": str(vp),
        "fps": float(fps),
        "decoded_frames": int(kp.shape[0]),
        "container_frame_count": total,
        "width": width,
        "height": height,
        "layout": "pose33+face468+left21+right21",
        "mediapipe_version": getattr(mp, "__version__", "unknown"),
        "face_landmarks_trimmed_to": FACE_OUT,
        "pose_detected_frames": int(sum(x >= 33 for x in pose_counts)),
        "face_detected_frames": int(sum(x >= FACE_OUT for x in face_counts)),
        "left_hand_detected_frames": int(sum(x >= 21 for x in left_counts)),
        "right_hand_detected_frames": int(sum(x >= 21 for x in right_counts)),
        "missing_value": "NaN",
        "note": "若 MediaPipe 输出 478 个 face 点，只取前 468 个以匹配数据集。",
    }
    return kp, meta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从 mp4 提取 MediaPipe Holistic 543 点")
    parser.add_argument("--video", required=True, help="输入 mp4 路径（支持中文和空格）")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None, help="输出 npy 缓存路径；默认 outputs/keypoints/<stem>.npy")
    parser.add_argument("--model", default=None, help="holistic_landmarker.task 路径")
    parser.add_argument("--download-model", action="store_true", help="模型缺失时下载")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    model = Path(args.model) if args.model else cfg.resolve_project_path(str(cfg.get("inference.mediapipe_model")))
    out = Path(args.out) if args.out else cfg.outputs_dir / "keypoints" / f"{Path(args.video).stem}.npy"
    if not out.is_absolute():
        out = cfg.project_root / out
    ensure_model(model, download=args.download_model)
    kp, meta = extract_video(
        args.video,
        model_path=model,
        min_detection_confidence=float(cfg.get("inference.min_detection_confidence", 0.5)),
        min_tracking_confidence=float(cfg.get("inference.min_tracking_confidence", 0.5)),
        fps_fallback=float(cfg.get("inference.fps_fallback", 30.0)),
        max_frames=args.max_frames or int(cfg.get("inference.max_frames", 0)),
    )
    if not args.no_save:
        ensure_dir(out.parent)
        save_npy_keypoints(out, kp[:, None, :, :], meta)
        save_json(out.with_suffix(".json"), meta)
        log(f"关键点已保存：{out}")
    log(
        f"完成：T={kp.shape[0]}, pose/face/left/right 检测帧="
        f"{meta['pose_detected_frames']}/{meta['face_detected_frames']}/"
        f"{meta['left_hand_detected_frames']}/{meta['right_hand_detected_frames']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
