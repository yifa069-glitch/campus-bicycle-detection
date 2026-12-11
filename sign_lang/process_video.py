# -*- coding: utf-8 -*-
"""把一段视频逐帧送进 detect_hand，画框后另存 mp4，并统计识别情况

用法：
    python process_video.py 输入.mp4
    python process_video.py 输入.mp4 结果.mp4
    python process_video.py 输入.mp4 out\\结果.mp4

输出路径规则：
    不填       -> 本目录 out/demo_video.mp4
    只给文件名 -> 当前工作目录下的该文件
    带子目录   -> 相对当前工作目录解析；目录不存在会自动创建
"""

import os
import sys
import time

import cv2

import detect

BASE = os.path.dirname(os.path.abspath(__file__))
BOX_COLOR = (0, 0, 230)      # BGR 红
LINE = 3


def resolve_dst(argv):
    """算出输出文件的绝对路径，三种写法都接受"""
    if len(argv) > 2 and argv[2].strip():
        raw = argv[2].strip()
        # 只给了纯文件名 -> 落在当前工作目录，不能直接用 __file__ 目录
        dst = raw if os.path.isabs(raw) else os.path.join(os.getcwd(), raw)
    else:
        dst = os.path.join(BASE, 'out', 'demo_video.mp4')
    return os.path.abspath(dst)


def main():
    if len(sys.argv) < 2:
        sys.exit('用法：python process_video.py 输入.mp4 [输出.mp4]')

    src = os.path.abspath(sys.argv[1])
    dst = resolve_dst(sys.argv)
    out_dir = os.path.dirname(dst)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cap = None
    writer = None
    idx = 0
    with_hand = 0
    try:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            sys.exit('打不开视频：' + src)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            sys.exit('打不开输出文件：' + dst)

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

        cost = time.time() - t0
        print('总帧数=%d  有手帧=%d (%.0f%%)  耗时=%.1f秒  平均=%.1f 帧/秒'
              % (idx, with_hand, 100.0 * with_hand / max(1, idx), cost, idx / max(cost, 1e-6)))
        print('输出：', dst)
    finally:
        # 中途报错也要把摄像头/视频、写文件句柄和识别模型全部释放
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        close = getattr(detect, 'close_model', None)
        if close is not None:
            try:
                close()
            except Exception:
                pass


if __name__ == '__main__':
    main()
