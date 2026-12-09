# -*- coding: utf-8 -*-
"""自动跑 C 的三张调试图，各截一张带窗口底部「识别后端」的图"""

import ctypes
import os

try:                                    # 先声明 DPI 感知，截图坐标才和窗口一致
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

import tkinter as tk
from PIL import ImageGrab

import demo

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, 'screenshots')

JOBS = [('单手.png', 'shot_单手.png'),
        ('双手.jpeg', 'shot_双手.png'),
        ('无手.png', 'shot_无手.png')]


def main():
    os.makedirs(OUT, exist_ok=True)
    root = tk.Tk()
    root.geometry('1120x800+80+40')
    app = demo.App(root)
    root.update()

    for src, name in JOBS:
        app.load_path(os.path.join(BASE, 'images', src))
        root.update_idletasks()
        root.update()
        x, y = root.winfo_rootx(), root.winfo_rooty()
        w, h = root.winfo_width(), root.winfo_height()
        shot = ImageGrab.grab((x, y, x + w, y + h))
        path = os.path.join(OUT, name)
        shot.save(path)
        print('%s -> %s  状态：%s' % (src, name, app.status.cget('text')))

    root.destroy()


if __name__ == '__main__':
    main()
