"""关键词多标签分支的唯一特征入口：归一化 + 特征整理 + 滑窗。

训练与推理都必须通过本文件；不要在 train_keyword.py / predict_keywords.py
里复制一套归一化或速度特征逻辑。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .keypoints import add_velocity, load_npy, resample
from .utils import ensure_dir, save_json

LAYOUTS: dict[str, dict[str, Any]] = {
    "pose33_only": {
        "n_points": 33,
        "use_hands": False,
        "zero_is_missing": False,
        "description": "33 pose points only; no hand fill; 33*2*2=132 dims/frame",
    },
    "pose33_hands42": {
        "n_points": 75,
        "use_hands": True,
        "zero_is_missing": False,
        "description": "pose 33 + hands 42; missing hand points filled by same-side pose wrist; 300 dims/frame",
    },
    "pose33_hands42_zero_is_missing": {
        "n_points": 75,
        "use_hands": True,
        "zero_is_missing": True,
        "description": "same 75 points; frames with no valid hand are invalid and down-weighted; 300 dims/frame",
    },
}


def layout_info(layout: str) -> dict[str, Any]:
    """why：layout 决定特征维度和缺失策略，集中定义避免训练/推理各写一份。"""
    if layout not in LAYOUTS:
        raise ValueError(f"未知 layout={layout!r}，可用：{sorted(LAYOUTS)}")
    return dict(LAYOUTS[layout])


def layout_dim(layout: str, *, velocity: bool = True) -> int:
    """why：模型输入维度由 layout 自动算，改点集时不需要手改超参。"""
    n = int(layout_info(layout)["n_points"])
    return n * 2 * (2 if velocity else 1)


def _fill_frame_params(origin: np.ndarray, scale: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """肩部缺失帧沿用最近有效帧的坐标框。

    why：肩宽归一化比 bbox 稳定，但肩本身偶尔 NaN；如果这时把整帧丢掉，
    会让长序列出现空洞。沿用最近有效帧至少保持坐标系连续，并保留 invalid 标记。
    """
    origin = origin.copy()
    scale = scale.copy()
    last = None
    for t in range(len(valid)):
        if valid[t]:
            last = t
        elif last is not None:
            origin[t] = origin[last]
            scale[t] = scale[last]
    # 若开头就缺失，用第一个有效帧回填；全缺失则用单位坐标框。
    if valid.any():
        first = int(np.flatnonzero(valid)[0])
        for t in range(first):
            origin[t] = origin[first]
            scale[t] = scale[first]
    else:
        origin[:] = 0.0
        scale[:] = 1.0
    return origin, scale


def normalize_sequence(kp: np.ndarray, layout: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """原始 (T,543,2) -> 肩宽归一化的 (T,N,2) + 每帧有效标记。

    why 肩中点/肩宽：肩是人体最稳定的刚性尺度；bbox 会随手臂张开大幅变化，
    手腕又会随动作移动，都会把“动作幅度”错误地编码成“人体尺度”。
    """
    info = layout_info(layout)
    kp = np.asarray(kp, dtype=np.float32)
    if kp.ndim == 4 and kp.shape[1] == 1:
        kp = kp[:, 0]
    if kp.ndim != 3 or kp.shape[1] != 543 or kp.shape[2] != 2:
        raise ValueError(f"normalize_sequence 期望 (T,543,2)，实际 {kp.shape}")
    T = kp.shape[0]
    pose = kp[:, :33]
    left = kp[:, 501:522]
    right = kp[:, 522:543]

    # 每只手每帧是否有至少一个有效点；用于 zero_is_missing 的段权重。
    left_present = np.isfinite(left).all(axis=-1).any(axis=-1)
    right_present = np.isfinite(right).all(axis=-1).any(axis=-1)

    # 肩部是唯一允许定义坐标框的点；肩缺失时该帧 invalid，但参数沿用最近有效帧。
    shoulder_ok = np.isfinite(pose[:, 11]).all(-1) & np.isfinite(pose[:, 12]).all(-1)
    origin = (pose[:, 11] + pose[:, 12]) / 2.0
    scale = np.linalg.norm(pose[:, 11] - pose[:, 12], axis=-1)
    scale = np.where(np.isfinite(scale) & (scale > 1e-5), scale, 1.0)
    origin, scale = _fill_frame_params(origin, scale, shoulder_ok)

    # 手点缺失用同侧 pose 手腕填，而不是时间插值：手部检测率低，
    # 插值会把前后来回的动作误当成“手停在中间”。
    left_filled = left.copy()
    right_filled = right.copy()
    lm = ~np.isfinite(left_filled).all(-1)  # (T,21)
    rm = ~np.isfinite(right_filled).all(-1)
    left_filled = np.where(lm[..., None], pose[:, 15:16, :], left_filled)
    right_filled = np.where(rm[..., None], pose[:, 16:17, :], right_filled)

    if info["use_hands"]:
        selected = np.concatenate([pose, left_filled, right_filled], axis=1)
    else:
        selected = pose
    # pose 的非肩点如果 NaN，保底填 0；这些帧仍由 shoulder_ok 标记。
    selected = np.nan_to_num(selected, nan=0.0)
    norm = (selected - origin[:, None, :]) / scale[:, None, None]

    frame_valid = shoulder_ok.copy()
    if info["zero_is_missing"]:
        # 任一只手不可见时，该侧 21 点都只是手腕复制，不能作为真实手形监督。
        # 因此只要缺一侧就标 invalid；这是保守口径，覆盖率会写进报告。
        frame_valid = frame_valid & left_present & right_present
    return norm.astype(np.float32), frame_valid.astype(bool), {
        "left_present": left_present,
        "right_present": right_present,
        "shoulder_ok": shoulder_ok,
    }


def _resample_valid(valid: np.ndarray, target_len: int) -> np.ndarray:
    """有效掩码用最近邻重采样；why：插值会把 invalid 帧“抹成”半有效。"""
    T = len(valid)
    if T == target_len:
        return valid.astype(bool, copy=True)
    if T <= 1:
        return np.repeat(valid.astype(bool), target_len)
    src = np.linspace(0, T - 1, target_len)
    idx = np.clip(np.rint(src).astype(int), 0, T - 1)
    return valid[idx].astype(bool, copy=True)


def augment_sequence(
    seq: np.ndarray,
    valid: np.ndarray,
    *,
    rng: np.random.Generator,
    time_scale: tuple[float, float] = (0.85, 1.15),
    drop_frame_prob: float = 0.08,
    noise_std: float = 0.005,
    rotation_deg: float = 8.0,
    p: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """只对 train 做时间缩放/丢帧/噪声/小旋转；绝不水平翻转。"""
    if len(seq) < 3 or rng.random() > p:
        return seq.astype(np.float32, copy=True), valid.astype(bool, copy=True)
    out = seq.astype(np.float32, copy=True)
    v = valid.astype(bool, copy=True)

    lo, hi = float(time_scale[0]), float(time_scale[1])
    if hi > lo and rng.random() < 0.7:
        factor = float(rng.uniform(lo, hi))
        new_len = max(4, int(round(len(out) * factor)))
        out = resample(out, new_len)
        v = _resample_valid(v, new_len)

    if len(out) > 6 and drop_frame_prob > 0:
        drop = rng.random(len(out)) < drop_frame_prob
        drop[0] = False
        drop[-1] = False
        if (~drop).sum() >= 4:
            out = out[~drop]
            v = v[~drop]

    if rotation_deg and rotation_deg > 0:
        angle = math.radians(float(rng.uniform(-rotation_deg, rotation_deg)))
        c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        out = out @ rot.T

    if noise_std and noise_std > 0:
        out = out + rng.normal(0.0, float(noise_std), size=out.shape).astype(np.float32)
    return out.astype(np.float32, copy=False), v


def featurize(
    seq: np.ndarray,
    valid: np.ndarray,
    layout: str,
    *,
    fixed_len: int = 120,
    augment: bool = False,
    rng: np.random.Generator | None = None,
    aug: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(T,N,2) -> (T,D) 帧特征，xy 与一阶差分拼接。

    why 速度：单纯坐标只能说明“手在哪”，无法区分“手停住”和“手划过去”；
    一阶差分把动作方向/快慢显式编码，是多标签动作关键词最便宜有效的特征。
    """
    if augment:
        a = dict(aug or {})
        seq, valid = augment_sequence(
            seq,
            valid,
            rng=rng or np.random.default_rng(0),
            time_scale=tuple(a.get("time_scale", [0.85, 1.15])),
            drop_frame_prob=float(a.get("drop_frame_prob", 0.08)),
            noise_std=float(a.get("noise_std", 0.005)),
            rotation_deg=float(a.get("rotation_deg", 8.0)),
            p=float(a.get("p", 0.8)),
        )
    if fixed_len and fixed_len > 0:
        seq = resample(seq, int(fixed_len))
        valid = _resample_valid(valid, int(fixed_len))
    both = add_velocity(seq)  # (T,N,4): x,y,vx,vy
    feat = both.reshape(both.shape[0], -1).astype(np.float32)
    if layout_info(layout)["zero_is_missing"]:
        # 无效帧置 0，配合 window/frame weight 避免把“手腕复制”当真实手形。
        feat[~valid] = 0.0
    return feat, valid.astype(np.float32)


def make_windows(feat: np.ndarray, valid: np.ndarray, *, window: int = 11, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(T,D) -> (N, window*D) 与每个窗口的有效帧比例。

    why 滑窗：关键词是局部动作，整段平均会把“拿”与“放下”混在一起；
    11 帧约覆盖 0.37 秒（30fps），足够一个手形短语，又不会跨到下一个词。
    """
    if window < 1:
        raise ValueError("window 必须 >=1")
    T = feat.shape[0]
    if T == 0:
        return np.zeros((0, window * feat.shape[1]), np.float32), np.zeros((0,), np.float32)
    if T < window:
        pad = window - T
        left = pad // 2
        right = pad - left
        feat = np.concatenate([np.repeat(feat[:1], left, 0), feat, np.repeat(feat[-1:], right, 0)], axis=0)
        valid = np.concatenate([np.repeat(valid[:1], left, 0), valid, np.repeat(valid[-1:], right, 0)], axis=0)
        T = window
    starts = list(range(0, T - window + 1, max(1, stride)))
    windows = np.stack([feat[s : s + window].reshape(-1) for s in starts], axis=0)
    weights = np.asarray([float(np.mean(valid[s : s + window])) for s in starts], dtype=np.float32)
    return windows.astype(np.float32), weights


def window_at(feat: np.ndarray, valid: np.ndarray, start: int, *, window: int = 11) -> tuple[np.ndarray, float]:
    """取单个窗口；why：训练时只随机看一个窗口，避免每个 epoch 展开全部 110 窗。"""
    T = feat.shape[0]
    if T < window:
        pad = window - T
        feat = np.concatenate([feat[:1]] * ((pad + 1) // 2) + [feat] + [feat[-1:]] * (pad // 2), axis=0)
        valid = np.concatenate([valid[:1]] * ((pad + 1) // 2) + [valid] + [valid[-1:]] * (pad // 2), axis=0)
        T = window
        start = 0
    start = int(np.clip(start, 0, T - window))
    return feat[start : start + window].reshape(-1).astype(np.float32), float(np.mean(valid[start : start + window]))


def mean_window_feature(feat: np.ndarray, valid: np.ndarray, *, window: int = 11) -> np.ndarray:
    """推理回退用的段级表示：窗口特征的均值。

    why 窗口平均：比单帧稳定，也比整段单点更保留局部动作；仅作检索回退，
    不把它冒充生成模型。
    """
    windows, weights = make_windows(feat, valid, window=window)
    if len(windows) == 0:
        return np.zeros((window * feat.shape[1],), dtype=np.float32)
    w = weights[:, None]
    return (windows * w).sum(axis=0) / max(float(w.sum()), 1e-6)


def load_cached_sequence(cache_file: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(Path(cache_file), allow_pickle=False)
    return data["seq"].astype(np.float32), data["valid"].astype(bool)


def cache_file(cache_root: str | Path, layout: str, sample_id: str) -> Path:
    """why：把归一化结果按 layout 分开缓存，避免不同点集互相覆盖。"""
    return Path(cache_root) / layout / f"{sample_id}.npz"


def build_feature_cache(
    samples: Sequence[Any],
    layout: str,
    cache_root: str | Path,
    *,
    force: bool = False,
    verbose: bool = True,
) -> Path:
    """缓存归一化后的变长序列；训练/推理仍调用同一 normalize/featurize。"""
    root = Path(cache_root) / layout
    ensure_dir(root)
    todo = [s for s in samples if force or not cache_file(cache_root, layout, s.sample_id).is_file()]
    if verbose and todo:
        try:
            from tqdm import tqdm

            todo_iter = tqdm(todo, desc=f"cache {layout}", ncols=90)
        except Exception:
            todo_iter = todo
    else:
        todo_iter = todo
    for s in todo_iter:
        kp, _ = load_npy(s.keypoint_path)
        seq, valid, _ = normalize_sequence(kp, layout)
        np.savez_compressed(cache_file(cache_root, layout, s.sample_id), seq=seq, valid=valid)
    save_json(
        root / "_manifest.json",
        {
            "layout": layout,
            "n_samples": len(samples),
            "n_cached": len(list(root.glob("*.npz"))),
            "feature_dim": layout_dim(layout),
            "note": "cached normalized sequence, not raw video",
        },
    )
    return root


def ensure_feature_cache(
    samples: Sequence[Any],
    layout: str,
    cache_root: str | Path,
    *,
    force: bool = False,
) -> Path:
    missing = [s for s in samples if not cache_file(cache_root, layout, s.sample_id).is_file()]
    if force or missing:
        return build_feature_cache(samples, layout, cache_root, force=force)
    return Path(cache_root) / layout


def labels_from_gloss(glosses: Sequence[str], token_to_id: Mapping[str, int]) -> np.ndarray:
    """每个样本的 0/1 多标签；why：gloss 是词序列，正好对应可监督的关键词。"""
    y = np.zeros((len(glosses), len(token_to_id)), dtype=np.float32)
    for i, g in enumerate(glosses):
        for tok in str(g).split():
            j = token_to_id.get(tok)
            if j is not None:
                y[i, j] = 1.0
    return y
