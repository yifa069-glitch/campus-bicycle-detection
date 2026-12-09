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
import mediapipe as mp

mp_hands = mp.solutions.hands


@contextmanager
def mute_stderr():
    """临时把底层 stderr 指向空设备，屏蔽 mediapipe 的 INFO/WARNING"""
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


def detect_hand(frame):
    """输入 BGR 图像，返回 [{'keypoints': [[x,y,z]*21], 'bbox': [l,t,r,b]}]"""
    if frame is None:
        return []
    h, w = frame.shape[:2]
    with mute_stderr():
        hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        hands.close()
    out = []
    if res.multi_hand_landmarks:
        for hand_lm in res.multi_hand_landmarks:
            xs = [lm.x * w for lm in hand_lm.landmark]
            ys = [lm.y * h for lm in hand_lm.landmark]
            box = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
            kps = [[int(lm.x * w), int(lm.y * h), round(lm.z, 4)] for lm in hand_lm.landmark]
            out.append({"keypoints": kps, "bbox": box})
    return out


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.join(base, "gesture.jpg")
    img = cv2.imread(img_path)
    if img is None:
        print("读取失败，请把 gesture.jpg 放到脚本同目录：" + img_path)
        sys.exit(1)
    result = detect_hand(img)
    print(json.dumps(result, separators=(',', ':'), ensure_ascii=False))