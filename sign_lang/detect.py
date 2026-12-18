import os
import sys
import json
os.environ["GLOG_minloglevel"] = "3"
os.environ["GLOG_logtostderr"] = "0"
os.environ["ABSL_LOG_LEVEL"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
warnings.filterwarnings("ignore")
from contextlib import contextmanager
import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ONNX_PATH = os.path.join(BASE, "weights", "hand.onnx")

IMGSZ = 640
CONF_THR = 0.60
IOU_THR = 0.30
MERGE_IOU = 0.20
MAX_HANDS = 2

_session = None
_input_name = None


@contextmanager
def mute_stderr():
    """临时把底层 stderr 指向空设备，屏蔽推理期的 INFO/WARNING"""
    try:
        fd = sys.stderr.fileno()
        saved = os.dup(fd)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, fd)
        try:
            yield
        finally:
            os.dup2(saved, fd)
            os.close(devnull)
            os.close(saved)
    except Exception:
        yield


def get_model():
    """加载 ONNX 会话，全局只加载一次，后续逐帧复用"""
    global _session, _input_name
    if _session is None:
        import onnxruntime as ort
        with mute_stderr():
            _session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
        _input_name = _session.get_inputs()[0].name
    return _session


def close_model():
    """释放 ONNX 会话"""
    global _session, _input_name
    if _session is not None:
        _session = None
        _input_name = None


def _iou(a, b):
    """两个 xyxy 框的 IoU"""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _nms(boxes, scores, iou_thr):
    """按置信度排序做 NMS，保留下标"""
    order = list(np.argsort(scores)[::-1])
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if _iou(boxes[i], boxes[j]) < iou_thr]
    return keep


def detect_hand(frame, session=None):
    """输入 BGR 原图，返回 [{'bbox': [l,t,r,b], 'keypoints': []}]；无手返回 []"""
    if frame is None:
        return []
    h, w = frame.shape[:2]
    if session is None:
        session = get_model()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMGSZ, IMGSZ))
    blob = rgb.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None, ...]

    out = session.run(None, {_input_name: blob})[0]
    det = out[0].T  # [8400, 5]：cx, cy, w, h, conf
    det = det[det[:, 4] >= CONF_THR]
    if len(det) == 0:
        return []

    sx, sy = w / IMGSZ, h / IMGSZ
    boxes, scores = [], []
    for cx, cy, bw, bh, cf in det:
        l = (cx - bw / 2) * sx
        t = (cy - bh / 2) * sy
        r = (cx + bw / 2) * sx
        b = (cy + bh / 2) * sy
        l = int(max(0, min(l, w - 1)))
        t = int(max(0, min(t, h - 1)))
        r = int(max(0, min(r, w - 1)))
        b = int(max(0, min(b, h - 1)))
        boxes.append([l, t, r, b])
        scores.append(float(cf))

    keep = _nms(np.array(boxes), np.array(scores), IOU_THR)

    merged = []  # [box, score]，把错位重叠的重复框并成一只手
    for i in sorted(keep, key=lambda k: scores[k], reverse=True):
        placed = False
        for m in merged:
            if _iou(boxes[i], m[0]) >= MERGE_IOU:
                m[0] = [min(boxes[i][0], m[0][0]), min(boxes[i][1], m[0][1]),
                        max(boxes[i][2], m[0][2]), max(boxes[i][3], m[0][3])]
                m[1] = max(m[1], scores[i])
                placed = True
                break
        if not placed:
            merged.append([boxes[i], scores[i]])

    merged = merged[:MAX_HANDS]
    return [{"bbox": m[0], "conf": round(m[1], 2), "keypoints": []} for m in merged]


def run(source):
    """统一入口：source 为视频文件路径或摄像头编号。模型加载一次，逐帧复用，结束释放"""
    session = get_model()
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            print("无法打开画面：", source)
            return
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            result = detect_hand(frame, session)
            print(json.dumps(result, separators=(',', ':'), ensure_ascii=False))
            cv2.imshow("detect", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        close_model()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "0"
    source = int(arg) if arg.isdigit() else arg
    run(source)
