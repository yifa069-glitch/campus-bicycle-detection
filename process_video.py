# -*- coding: utf-8 -*-
"""把一段视频逐帧送进 detect_hand，画框后另存 mp4，并统计识别情况

用法：python process_video.py 输入.mp4 [输出.mp4]
"""

import os
import sys
import time

import cv2

import detect

BOX_COLOR = (0, 0, 230)      # BGR 红
LINE = 3


def main():
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else \
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'demo_video.mp4')
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit('打不开视频：' + src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    idx = 0
    with_hand = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        hands = detect.detect_hand(frame)
        if hands:
            with_hand += 1
        for hand in hands:
            x1, y1, x2, y2 = [int(v) for v in hand['bbox']]
            cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, LINE)
            cv2.putText(frame, 'hand', (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, BOX_COLOR, 2)
        writer.write(frame)
        if idx % 30 == 0:
            print('  已处理 %d/%d 帧' % (idx, n))

    cap.release()
    writer.release()
    cost = time.time() - t0
    print('总帧数=%d  有手帧=%d (%.0f%%)  耗时=%.1f秒  平均=%.1f 帧/秒'
          % (idx, with_hand, 100.0 * with_hand / max(1, idx), cost, idx / max(cost, 1e-6)))
    print('输出：', dst)


if __name__ == '__main__':
    main()
