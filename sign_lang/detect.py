import os
import sys
import json
os.environ["GLOG_minloglevel"] = "3"
os.environ["GLOG_logtostderr"] = "0"
os.environ["ABSL_LOG_LEVEL"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
warnings.filterwarnings("ignore")
from contextlib import ExitStack, contextmanager
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands

MAX_HANDS = 2
MIN_DETECTION_CONF = 0.1

# 模块级持久模型：只加载一次，后续所有调用复用
_persistent_hands = None


@contextmanager
def mute_stderr():
    """临时把底层 stderr 指向空设备，屏蔽 mediapipe 的 INFO/WARNING"""
    with ExitStack() as cleanup:
        try:
            fd = sys.stderr.fileno()
            saved = os.dup(fd)
            cleanup.callback(os.close, saved)
            devnull = cleanup.enter_context(open(os.devnull, 'wb'))
            os.dup2(devnull.fileno(), fd)
            cleanup.callback(os.dup2, saved, fd)
        except (AttributeError, OSError, ValueError):
            # 无控制台时跳过重定向。模型本身的错误由调用方处理。
            pass
        yield


def create_model():
    """新建一个手部模型"""
    with mute_stderr():
        return mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_HANDS,
            min_detection_confidence=MIN_DETECTION_CONF,
        )


def get_model():
    """取持久模型：第一次调用时加载，之后复用同一个"""
    global _persistent_hands
    if _persistent_hands is None:
        _persistent_hands = create_model()
    return _persistent_hands


def close_model():
    """释放持久模型"""
    global _persistent_hands
    if _persistent_hands is not None:
        _persistent_hands.close()
        _persistent_hands = None


def detect_hand(frame, hands=None):
    """输入 BGR 帧；hands 可省略，省略时自动复用持久模型。
    返回 [{'keypoints': [[x,y,z]*21], 'bbox': [l,t,r,b]}]"""
    if frame is None:
        return []
    if hands is None:
        hands = get_model()
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with mute_stderr():
        res = hands.process(rgb)
    out = []
    if res.multi_hand_landmarks:
        for hand_lm in res.multi_hand_landmarks:
            xs = [lm.x * w for lm in hand_lm.landmark]
            ys = [lm.y * h for lm in hand_lm.landmark]
            box = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
            kps = [[int(lm.x * w), int(lm.y * h), round(lm.z, 4)] for lm in hand_lm.landmark]
            out.append({"keypoints": kps, "bbox": box})
    return out


def run(source):
    """统一入口：source 为视频文件路径，或摄像头编号(如 0)。模型启动加载一次，逐帧复用，结束释放"""
    hands = get_model()
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            print("无法打开画面：", source)
            return
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            result = detect_hand(frame, hands)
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
