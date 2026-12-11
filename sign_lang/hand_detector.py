# -*- coding: utf-8 -*-
"""手部识别接口适配层（组员 B 维护）

这个文件是 B 和 A 之间唯一的接缝：A 换模型、换返回格式，都只改这里，
demo.py / 以后的视频和摄像头都不用动。

跨组约定（组长确认后以组长版本为准）：
  输入：一帧原图，numpy uint8，OpenCV 的 BGR 顺序
  输出：每只手一个 dict
        {
          'box': [left, top, right, bottom],   # 原图像素坐标，顺序固定
          'keypoints': [[x, y], ...],          # 21 个关键点，原图像素；没有就 []
        }
  没有检测到手：返回空列表 []

候选后端（按顺序找，找到哪个用哪个）：
  1. hand_a.py        —— A 交付的识别模块，需提供 detect(frame_bgr)
  2. hand_mediapipe.py —— 本目录自带的 MediaPipe 参考实现，装了 mediapipe 就能跑
  3. 示例坐标          —— 环境变量 HAND_DEMO_BOXES="50,60,400,700;800,100,1000,600"
                         （A 还没交代码时，用假坐标先把界面调通）
"""

import json
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))

_backend = None       # 已加载的后端模块
_backend_name = '未加载'


# ---------------------------------------------------------------- 后端选择

def _defines_function(path, name):
    """源码里有没有 def name(...) ；不 import，避免把 YOLO 拖起来"""
    try:
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.startswith('def %s(' % name):
                    return True
    except OSError:
        return False
    return False


# A 的函数名：组长确认后统一叫 detect_hand；detect 只是早期草稿的叫法
A_FUNC_NAMES = ('detect_hand', 'detect')


class _FnBackend(object):
    """把 A 的裸函数包成和 hand_mediapipe 一样的 .detect(frame) 接口"""

    def __init__(self, fn, close_model):
        self.detect = fn
        self.close_model = close_model


def _pick_entry(module, modname):
    """从模块里挑识别函数，优先 detect_hand，其次 detect"""
    for fname in A_FUNC_NAMES:
        fn = getattr(module, fname, None)
        if callable(fn):
            return _FnBackend(fn, getattr(module, 'close_model', None)), '%s.%s（A 的识别模块）' % (modname, fname)
    return None, None


def _load_backend():
    global _backend, _backend_name
    if _backend is not None:
        return _backend

    # 1) A 的模块 hand_a.py：detect_hand(frame) 或 detect(frame) 都认
    try:
        import hand_a
        backend, name = _pick_entry(hand_a, 'hand_a')
        if backend is not None:
            _backend, _backend_name = backend, name
            return _backend
    except ImportError:
        pass

    # 1b) A 直接写在 detect.py 里也能自动接上
    #     先看源码再导入：detect.py 原来里面是 YOLO，导入它会拖慢启动
    detect_py = os.path.join(BASE, 'detect.py')
    if any(_defines_function(detect_py, n) for n in A_FUNC_NAMES):
        try:
            import detect as a_detect
            backend, name = _pick_entry(a_detect, 'detect.py')
            if backend is not None:
                _backend, _backend_name = backend, name
                return _backend
        except ImportError:
            pass

    # 2) 自带的 MediaPipe 参考实现
    try:
        import hand_mediapipe
        hand_mediapipe.check_ready()          # 没装 mediapipe 会抛错
        _backend, _backend_name = hand_mediapipe, 'hand_mediapipe（MediaPipe 参考实现）'
        return _backend
    except Exception:
        pass

    # 3) 示例坐标
    _backend, _backend_name = _SampleBackend(), '示例坐标（还没接识别模块）'
    return _backend


def backend_name():
    _load_backend()
    return _backend_name


def close_model():
    """释放当前后端已加载的模型，下次识别时重新创建。"""
    close = getattr(_backend, 'close_model', None)
    if close is not None:
        close()


def is_placeholder():
    """当前是不是「示例坐标」占位后端（也就是根本没有识别能力）"""
    return isinstance(_load_backend(), _SampleBackend)


def active_backend():
    """返回当前后端对象，供 demo 打印状态用"""
    return _load_backend()


class _SampleBackend:
    """A 还没交代码时用：不识别，只把预置的框回放出来，专门用来调界面

    两种配法（都不需要改代码）：
      1. sample_boxes.json：{"hand_yes.jpg": [[380,40,820,745]], "xxx.jpg": []}
         —— 按文件名匹配，换图天然就会清框，最适合演示
      2. 环境变量 HAND_DEMO_BOXES="380,40,820,745;..."：对所有图都生效
    """

    def __init__(self):
        self.for_all = False
        self.boxes = []
        self.table = {}

        raw = os.environ.get('HAND_DEMO_BOXES')
        if raw is not None and raw.strip():
            self.for_all = True
            self.boxes = _parse_boxes(raw)
            return

        path = os.path.join(BASE, 'sample_boxes.json')
        try:
            with open(path, encoding='utf-8') as f:
                data = json.load(f)
            for name, boxes in data.items():
                if name.startswith('_'):
                    continue
                self.table[name] = _parse_boxes(boxes)
        except (OSError, ValueError):
            pass

    def detect_for(self, source):
        """source 是图片文件名；表里没有这张图就当无手，演示时正好用来测清框"""
        name = os.path.basename(source or '')
        if self.for_all:
            return [{'box': list(b), 'keypoints': []} for b in self.boxes]
        if name in self.table:
            return [{'box': list(b), 'keypoints': []} for b in self.table[name]]
        return []


def _parse_boxes(value):
    """接受 "左,上,右,下;..." 字符串，或 [[l,t,r,b], ...]，或单个 [l,t,r,b]"""
    out = []
    if isinstance(value, str):
        for part in value.split(';'):
            nums = [float(v) for v in part.replace(',', ' ').split()]
            if len(nums) == 4:
                out.append([int(v) for v in nums])
        return out
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, (int, float)) for v in value) and len(value) == 4:
            return [[int(v) for v in value]]
        for item in value:
            out.extend(_parse_boxes(item))
    return out


# ---------------------------------------------------------------- 对外入口

_last_note = ''


def last_note():
    """最近一次识别的补充说明（占位后端用来说明为什么没框）"""
    return _last_note


def detect_hands(frame_bgr, source=None):
    """输入一帧原图（BGR），返回 [{'box': [...], 'keypoints': [...]}, ...]

    source：图片文件名，可不传；只有「示例坐标」占位后端会用到
    """
    global _last_note
    backend = _load_backend()

    if isinstance(backend, _SampleBackend):
        raw = backend.detect_for(source)
        name = os.path.basename(source or '')
        if backend.for_all:
            _last_note = '示例坐标（环境变量，对所有图生效）'
        elif name in backend.table and raw:
            _last_note = '示例坐标（sample_boxes.json 里配了 %s）' % name
        elif name in backend.table:
            _last_note = '示例坐标：sample_boxes.json 里把 %s 配成了空，所以无框' % name
        else:
            _last_note = ('示例坐标：sample_boxes.json 里没有 %s 的条目，'
                          '所以按无手处理' % (name or '这张图'))
    else:
        raw = backend.detect(frame_bgr)
        _last_note = ''

    return normalize(raw)


# ---------------------------------------------------------------- 格式归一化

def _as_box(seq):
    """把 4 个数变成 [left, top, right, bottom]，并保证 left<right、top<bottom"""
    x1, y1, x2, y2 = (int(round(float(v))) for v in seq[:4])
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def _box_from_points(points):
    """21 个关键点 -> 手框：取最左、最上、最右、最下"""
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def _looks_like_points(obj):
    return (isinstance(obj, (list, tuple)) and len(obj) >= 2
            and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in obj)
            and all(isinstance(v, (int, float)) for p in obj for v in p[:2])
            and len(obj) >= 5)          # 4 个数会被当成框，>=5 个点才当关键点


def _normalize_one(item):
    """单个识别结果 -> {'box': [...], 'keypoints': [...]}，认不出来返回 None"""
    if isinstance(item, dict):
        kps = item.get('keypoints') or item.get('landmarks') or []
        kps = [[float(p[0]), float(p[1])] for p in kps]
        box = item.get('box') or item.get('bbox') or item.get('rect')
        if box is None and all(k in item for k in ('x1', 'y1', 'x2', 'y2')):
            box = [item['x1'], item['y1'], item['x2'], item['y2']]
        if box is None and kps:
            box = _box_from_points(kps)
        if box is None or len(box) < 4:
            return None
        return {'box': _as_box(box), 'keypoints': kps}

    if isinstance(item, (list, tuple)):
        if len(item) == 4 and all(isinstance(v, (int, float)) for v in item):
            return {'box': _as_box(item), 'keypoints': []}
        if _looks_like_points(item):                 # 只是一串关键点
            return {'box': _box_from_points(item),
                    'keypoints': [[float(p[0]), float(p[1])] for p in item]}
    return None


def normalize(raw):
    """把 A 可能的几种返回格式统一成 list[dict]

    支持：
      []                                  空
      [[l, t, r, b], ...]                 只有框
      [(l, t, r, b), ...]
      [{'box': [...], 'keypoints': [...]}, ...]
      (hands, boxes)                      两个列表分开返回
      {'boxes': [...], 'hands': [...]}    字典包一层
    """
    if raw is None:
        return []

    if isinstance(raw, dict):
        boxes = raw.get('boxes') or raw.get('box') or []
        hands = raw.get('hands') or raw.get('keypoints') or []
        if not isinstance(boxes, (list, tuple)):
            boxes = [boxes]
        if not isinstance(hands, (list, tuple)):
            hands = [hands]
        if hands and len(hands) == len(boxes):
            return [n for n in (_normalize_one({'box': b, 'keypoints': k})
                                for b, k in zip(boxes, hands)) if n]
        return [n for n in (_normalize_one(b) for b in boxes) if n]

    if isinstance(raw, tuple) and len(raw) == 2:
        first, second = raw
        # (关键点列表, 框列表)：第一个元素形如 [[21 个点], ...]
        if (isinstance(first, (list, tuple)) and first
                and all(_looks_like_points(h) for h in first)):
            hands, boxes = first, second
            if len(boxes) == len(hands):
                return [n for n in (_normalize_one({'box': b, 'keypoints': k})
                                    for b, k in zip(boxes, hands)) if n]
            return [n for n in (_normalize_one(h) for h in hands) if n]
        raw = list(raw)

    if isinstance(raw, (list, tuple)):
        return [n for n in (_normalize_one(item) for item in raw) if n]

    return []
