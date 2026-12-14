"""关键点读取、选点、缺失填充、重采样、归一化、速度特征与轻量增强。

训练和推理必须调用同一套 `preprocess_keypoints` / `preprocess_npy`。
默认：pose 33 + left_hand 21 + right_hand 21 = 75 点，丢弃 face 468 点。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .utils import ensure_dir, save_json


class KeypointFormatError(ValueError):
    """关键点数组格式不符合预期。"""


def _get(cfg: Any, dotted: str, default: Any = None) -> Any:
    if hasattr(cfg, "get") and not isinstance(cfg, Mapping):
        return cfg.get(dotted, default)
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _range(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"layout.{name} 必须是 [start, end]，当前={value!r}")
    start, end = int(value[0]), int(value[1])
    if start < 0 or end <= start:
        raise ValueError(f"layout.{name} 非法：{value!r}")
    return start, end


def load_npy(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """读取关键点 npy，返回 float32 (T,543,2) 与元数据。

    兼容两种格式：
    - 数据集原格式：dict(keypoints=..., chinese_text=..., ...)
    - 重提取格式：裸 ndarray (T,543,2) 或 (T,1,543,2)
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"关键点文件不存在：{p}")
    obj = np.load(p, allow_pickle=True)
    try:
        data = obj.item() if getattr(obj, "shape", None) == () else obj
    finally:
        if hasattr(obj, "close"):
            obj.close()
    if isinstance(data, dict):
        if "keypoints" not in data:
            raise KeypointFormatError(f"{p} 缺少 keypoints 字段，实际字段：{sorted(data.keys())}")
        kp = np.asarray(data["keypoints"], dtype=np.float32)
        meta = {k: v for k, v in data.items() if k != "keypoints"}
    elif isinstance(data, np.ndarray):
        kp = np.asarray(data, dtype=np.float32)
        meta = {"format": "plain_array"}
    else:
        raise KeypointFormatError(f"{p} 不是 dict 或 ndarray，实际类型：{type(data)!r}")
    raw_shape = tuple(int(x) for x in kp.shape)
    if kp.ndim == 4 and kp.shape[1] == 1:
        kp = kp[:, 0]
    if kp.ndim != 3 or kp.shape[-1] != 2:
        raise KeypointFormatError(f"{p} keypoints 期望 (T,543,2) 或 (T,1,543,2)，实际 {kp.shape}")
    if kp.shape[1] != 543:
        raise KeypointFormatError(f"{p} 期望 543 个关键点，实际 {kp.shape[1]}")
    meta["source_path"] = str(p)
    meta["raw_shape"] = raw_shape
    meta["num_frames"] = int(kp.shape[0])
    return kp, meta


def _selected_ranges(layout: Mapping[str, Any]) -> list[tuple[str, int, int]]:
    selected = layout.get("selected") or ["pose", "left_hand", "right_hand"]
    if not selected:
        raise ValueError("layout.selected 不能为空")
    out: list[tuple[str, int, int]] = []
    for name in selected:
        if name not in layout:
            raise ValueError(f"layout.selected 含未知部位 {name!r}；可用：pose/face/left_hand/right_hand")
        start, end = _range(layout[name], name)
        out.append((str(name), start, end))
    return out


def selected_point_count(layout: Mapping[str, Any]) -> int:
    return sum(end - start for _, start, end in _selected_ranges(layout))


def _global_to_local(layout: Mapping[str, Any], global_index: int) -> int:
    offset = 0
    for name, start, end in _selected_ranges(layout):
        if start <= global_index < end:
            return offset + (global_index - start)
        offset += end - start
    raise ValueError(
        f"归一化所需的肩关节全局索引 {global_index} 不在 layout.selected 内；"
        "请把 pose 加入 selected。"
    )


def select_points(kp: np.ndarray, layout: Mapping[str, Any]) -> np.ndarray:
    """按可配置索引选择部位，返回 (T,N,2)。默认 33+21+21=75 点。"""
    ranges = _selected_ranges(layout)
    parts = []
    for name, start, end in ranges:
        if end > kp.shape[1]:
            raise KeypointFormatError(f"layout.{name}=[{start},{end}) 超出关键点数量 {kp.shape[1]}")
        parts.append(kp[:, start:end])
    return np.concatenate(parts, axis=1).astype(np.float32, copy=False)


def fill_missing(
    kp: np.ndarray,
    *,
    zero_as_missing: bool = False,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """逐点沿时间做线性插值。

    缺失定义：任一坐标为 NaN，或（zero_as_missing=True 且 x、y 同时接近 0）。
    如果某个点整段都缺失，则保留 0 并在统计中报告；不把没有依据的值伪装成有效。
    """
    if kp.ndim != 3 or kp.shape[-1] != 2:
        raise KeypointFormatError(f"fill_missing 期望 (T,N,2)，实际 {kp.shape}")
    out = kp.astype(np.float32, copy=True)
    nan_mask = np.isnan(out).any(axis=-1)
    zero_mask = np.zeros_like(nan_mask)
    if zero_as_missing:
        zero_mask = (np.abs(out[..., 0]) <= eps) & (np.abs(out[..., 1]) <= eps)
    mask = nan_mask | zero_mask
    T, N, _ = out.shape
    if T == 0:
        raise KeypointFormatError("关键点序列长度为 0")

    all_missing_points = 0
    interpolated_points = 0
    for n in range(N):
        valid = ~mask[:, n]
        vcount = int(valid.sum())
        if vcount == 0:
            out[:, n, :] = 0.0
            all_missing_points += 1
            continue
        if vcount == T:
            continue
        interpolated_points += 1
        if vcount == 1:
            out[:, n, :] = out[valid, n, :][0]
            continue
        t_valid = np.flatnonzero(valid).astype(np.float64)
        t_all = np.arange(T, dtype=np.float64)
        for c in range(2):
            out[:, n, c] = np.interp(t_all, t_valid, out[valid, n, c]).astype(np.float32)

    stats = {
        "frames": int(T),
        "points": int(N),
        "nan_point_ratio": float(nan_mask.mean()) if T * N else 0.0,
        "zero_missing_ratio": float(zero_mask.mean()) if T * N else 0.0,
        "interpolated_points": int(interpolated_points),
        "all_missing_points": int(all_missing_points),
        "zero_as_missing": bool(zero_as_missing),
    }
    return out, stats


def resample(kp: np.ndarray, target_len: int) -> np.ndarray:
    """线性时间重采样到固定帧数；target_len<=0 时原样返回。"""
    if target_len is None or int(target_len) <= 0:
        return kp.astype(np.float32, copy=False)
    target_len = int(target_len)
    T = kp.shape[0]
    if T == target_len:
        return kp.astype(np.float32, copy=False)
    if T <= 1:
        return np.repeat(kp.astype(np.float32, copy=False), target_len, axis=0)
    src = np.linspace(0.0, T - 1.0, num=target_len, dtype=np.float64)
    lo = np.floor(src).astype(np.int64)
    hi = np.minimum(lo + 1, T - 1)
    alpha = (src - lo).astype(np.float32)[:, None, None]
    return ((1.0 - alpha) * kp[lo] + alpha * kp[hi]).astype(np.float32, copy=False)


def normalize(
    kp: np.ndarray,
    shoulder_left: int,
    shoulder_right: int,
) -> tuple[np.ndarray, np.ndarray]:
    """以两肩中点为原点、肩宽为尺度进行逐帧局部归一化。

    返回 (归一化关键点, 每帧肩宽)。肩宽过小/无效的帧不缩放，只做平移。
    """
    if kp.shape[0] == 0:
        return kp, np.zeros((0,), dtype=np.float32)
    left = kp[:, shoulder_left, :]
    right = kp[:, shoulder_right, :]
    mid = (left + right) / 2.0
    width = np.linalg.norm(left - right, axis=-1).astype(np.float32)
    safe_width = np.where(np.isfinite(width) & (width > 1e-5), width, 1.0)
    out = (kp - mid[:, None, :]) / safe_width[:, None, None]
    return out.astype(np.float32, copy=False), width


def add_velocity(kp: np.ndarray) -> np.ndarray:
    """一阶差分速度；首帧速度置 0，保持 (T,N,4) 的 xy+v。"""
    if kp.shape[0] == 0:
        return np.zeros((0, kp.shape[1], 4), dtype=np.float32)
    vel = np.zeros_like(kp)
    if kp.shape[0] > 1:
        vel[1:] = kp[1:] - kp[:-1]
    return np.concatenate([kp, vel], axis=-1).astype(np.float32, copy=False)


def augment_keypoints(
    kp: np.ndarray,
    *,
    rng: np.random.Generator,
    time_scale: tuple[float, float] = (0.85, 1.15),
    drop_frame_prob: float = 0.08,
    noise_std: float = 0.004,
    rotation_deg: float = 8.0,
    p: float = 0.8,
) -> np.ndarray:
    """时间缩放、随机丢帧、坐标噪声、小角度旋转。

    明确不做水平翻转：左右手语义会改变。
    """
    if kp.shape[0] < 3 or rng.random() > p:
        return kp.astype(np.float32, copy=True)
    out = kp.astype(np.float32, copy=True)

    # 1) 时间缩放：先在时间轴重采样，后续再统一到 fixed_len。
    lo, hi = float(time_scale[0]), float(time_scale[1])
    if hi > lo and rng.random() < 0.7:
        factor = float(rng.uniform(lo, hi))
        new_len = max(4, int(round(out.shape[0] * factor)))
        out = resample(out, new_len)

    # 2) 随机丢帧，保留首尾，避免丢掉整段动作边界。
    if out.shape[0] > 6 and drop_frame_prob > 0:
        drop = rng.random(out.shape[0]) < drop_frame_prob
        drop[0] = False
        drop[-1] = False
        if int((~drop).sum()) >= 4:
            out = out[~drop]

    # 3) 小角度旋转（围绕归一化后的原点）。y 轴向下，但小角度影响有限。
    if rotation_deg and rotation_deg > 0:
        angle = math.radians(float(rng.uniform(-rotation_deg, rotation_deg)))
        c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        out = out @ rot.T

    # 4) 坐标小噪声。
    if noise_std and noise_std > 0:
        out = out + rng.normal(0.0, float(noise_std), size=out.shape).astype(np.float32)
    return out.astype(np.float32, copy=False)


def feature_dim(layout: Mapping[str, Any], preprocess: Mapping[str, Any]) -> int:
    n = selected_point_count(layout)
    channels = preprocess.get("feature_channels") or ["xy", "velocity"]
    per_point = 0
    for ch in channels:
        if ch == "xy":
            per_point += 2
        elif ch == "velocity":
            per_point += 2
        else:
            raise ValueError(f"未知 feature_channel：{ch!r}（仅支持 xy/velocity）")
    return int(n * per_point)


def preprocess_keypoints(
    kp: np.ndarray,
    config: Any,
    *,
    augment: bool = False,
    rng: np.random.Generator | None = None,
    extra_stats: dict[str, Any] | None = None,
) -> np.ndarray:
    """核心预处理：选点 -> 缺失填充 -> 肩归一化 -> 增强 -> 固定长度 -> 速度。

    返回 (T, D)，默认 T=120、D=300。
    """
    layout = _get(config, "layout", {})
    pre = _get(config, "preprocess", {})
    kp = np.asarray(kp, dtype=np.float32)
    if kp.ndim == 4 and kp.shape[1] == 1:
        kp = kp[:, 0]
    if kp.ndim != 3 or kp.shape[-1] != 2:
        raise KeypointFormatError(f"preprocess 期望 (T,543,2)，实际 {kp.shape}")

    selected = select_points(kp, layout)
    selected, fill_stats = fill_missing(
        selected,
        zero_as_missing=bool(pre.get("zero_as_missing", False)),
        eps=float(pre.get("zero_eps", 1e-6)),
    )

    shoulder_width = None
    if bool(pre.get("normalize", True)):
        sl = _global_to_local(layout, int(layout.get("shoulder_left", 11)))
        sr = _global_to_local(layout, int(layout.get("shoulder_right", 12)))
        selected, shoulder_width = normalize(selected, sl, sr)

    if augment:
        aug = _get(config, "augment", {})
        if bool(aug.get("enabled", True)):
            selected = augment_keypoints(
                selected,
                rng=rng or np.random.default_rng(0),
                time_scale=tuple(aug.get("time_scale", [0.85, 1.15])),
                drop_frame_prob=float(aug.get("drop_frame_prob", 0.08)),
                noise_std=float(aug.get("noise_std", 0.004)),
                rotation_deg=float(aug.get("rotation_deg", 8.0)),
                p=float(aug.get("p", 0.8)),
            )

    fixed_len = int(pre.get("fixed_len", 120) or 0)
    if fixed_len > 0:
        selected = resample(selected, fixed_len)

    channels = list(pre.get("feature_channels") or ["xy", "velocity"])
    feats = []
    velocity = add_velocity(selected)
    for ch in channels:
        if ch == "xy":
            feats.append(selected)
        elif ch == "velocity":
            feats.append(velocity[..., 2:4])
        else:
            raise ValueError(f"未知 feature_channel：{ch!r}")
    if not feats:
        raise ValueError("preprocess.feature_channels 不能为空")
    feat = np.concatenate(feats, axis=-1).reshape(selected.shape[0], -1)

    if extra_stats is not None:
        extra_stats.update(fill_stats)
        extra_stats.update(
            {
                "selected_points": int(selected.shape[1]),
                "feature_dim": int(feat.shape[1]),
                "output_frames": int(feat.shape[0]),
                "shoulder_width_median": float(np.nanmedian(shoulder_width))
                if shoulder_width is not None and len(shoulder_width)
                else None,
            }
        )
    return feat.astype(np.float32, copy=False)


def preprocess_npy(
    path: str | Path,
    config: Any,
    *,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """读取单个 npy 并预处理；训练/推理共用。"""
    kp, meta = load_npy(path)
    stats: dict[str, Any] = {"id": Path(path).stem}
    feat = preprocess_keypoints(kp, config, augment=augment, rng=rng, extra_stats=stats)
    stats.update(
        {
            "source_frames": int(kp.shape[0]),
            "chinese_text": meta.get("chinese_text"),
            "gloss": meta.get("gloss"),
            "signer": meta.get("signer"),
        }
    )
    return feat, stats


def save_npy_keypoints(path: str | Path, keypoints: np.ndarray, meta: dict[str, Any] | None = None) -> Path:
    """保存推理提取的 543 点缓存。只写项目 outputs，不碰数据集。"""
    p = Path(path)
    ensure_dir(p.parent)
    payload = {"keypoints": np.asarray(keypoints, dtype=np.float32)}
    if meta:
        payload.update(meta)
    np.save(p, payload, allow_pickle=True)
    return p


def write_preprocess_report(path: str | Path, config: Any, extra: dict[str, Any] | None = None) -> Path:
    layout = _get(config, "layout", {})
    pre = _get(config, "preprocess", {})
    data = {
        "selected": layout.get("selected"),
        "selected_points": selected_point_count(layout),
        "feature_dim": feature_dim(layout, pre),
        "fixed_len": pre.get("fixed_len"),
        "zero_as_missing": pre.get("zero_as_missing"),
        "normalize": pre.get("normalize"),
        "channels": pre.get("feature_channels"),
        "layout_status": layout.get("status"),
    }
    if extra:
        data.update(extra)
    return save_json(path, data)
