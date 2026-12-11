# -*- coding: utf-8 -*-
"""MediaPipe 手部识别参考实现（组员 B 临时版，A 交付后可直接替换）

作用：让 B 在 A 交代码之前就能在真图上跑通「读图 -> 识别 -> 画框 -> 存图」。
返回格式与 hand_detector.py 中的约定一致，所以 hand_detector 会自动用它。
"""

import numpy as np

_hands = None      # 全局只加载一次


def check_ready():
    """确认 mediapipe 装好了；没装就抛 RuntimeError，让 hand_detector 换下一个后端"""
    try:
        import mediapipe  # noqa: F401
    except ImportError as exc:
        raise RuntimeError('未安装 mediapipe') from exc
    if not hasattr(mediapipe, 'solutions'):
        raise RuntimeError('这个 mediapipe 版本没有 solutions 接口')


def _ensure():
    global _hands
    if _hands is not None:
        return _hands
    import mediapipe as mp
    _hands = mp.solutions.hands.Hands(
        static_image_mode=True,      # 单张照片模式：每帧都重新检测
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return _hands


def close_model():
    global _hands
    if _hands is not None:
        _hands.close()
        _hands = None


def detect(frame_bgr):
    """输入一帧 BGR 原图，返回 [{'box': [l, t, r, b], 'keypoints': [[x, y] * 21]}]"""
    h, w = frame_bgr.shape[:2]
    rgb = frame_bgr[:, :, ::-1].copy()           # BGR -> RGB
    result = _ensure().process(rgb)

    out = []
    if not result.multi_hand_landmarks:
        return out
    for hand in result.multi_hand_landmarks:
        pts = [[lm.x * w, lm.y * h] for lm in hand.landmark]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        box = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
        out.append({'box': box, 'keypoints': pts})
    return out
