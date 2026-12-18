# -*- coding: utf-8 -*-
"""把手部 .pt 导出为任务规格的 hand.onnx，并校验输入输出。

规格：640×640、RGB、float32、0–1 归一化、不内置 NMS、输出 [1,5,N]（cx,cy,w,h,conf）。
"""
import os
import glob
import cv2
import numpy as np
from ultralytics import YOLO

BASE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(BASE, "weights", "asl_hand_yolov8n.pt")
ONNX_OUT = os.path.join(BASE, "weights", "hand.onnx")
SAMPLE = r"C:\Users\31322\Desktop\gesture1.jpg"

IMGSZ = 640


def main():
    model = YOLO(WEIGHTS)
    print("task:", model.task)
    print("names:", model.names)
    print("nc:", len(model.names))

    # 导出 ONNX：无 NMS、float32、640
    exported = model.export(
        format="onnx",
        imgsz=IMGSZ,
        half=False,
        nms=False,
        simplify=False,
        dynamic=False,
        opset=12,
    )
    exported = str(exported)
    print("exported file:", exported)

    # 统一复制到 weights/hand.onnx
    if os.path.abspath(exported) != os.path.abspath(ONNX_OUT):
        import shutil
        shutil.copyfile(exported, ONNX_OUT)

    # 用 onnxruntime 校验结构
    import onnxruntime as ort
    sess = ort.InferenceSession(ONNX_OUT, providers=["CPUExecutionProvider"])
    for inp in sess.get_inputs():
        print("input :", inp.name, inp.shape, inp.type)
    for out in sess.get_outputs():
        print("output:", out.name, out.shape, out.type)

    # 样图跑一帧，确认前向可用
    if os.path.exists(SAMPLE):
        img = cv2.imread(SAMPLE)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (IMGSZ, IMGSZ))
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        out = sess.run(None, {sess.get_inputs()[0].name: blob})
        print("sample output shape:", out[0].shape)


if __name__ == "__main__":
    main()
