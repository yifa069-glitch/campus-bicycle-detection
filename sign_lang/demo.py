# -*- coding: utf-8 -*-
"""手语识别演示（组员 B）—— 周二版：图片识别手并画框

职责：读一张本地图片 -> 调 hand_detector.detect_hands() 拿手框
      -> 在图上画框（可选画关键点）-> 显示出来，可另存结果图
      -> 换成无手图时清掉上一张的框，提示「未检测到手」

启动：双击 启动演示.bat，或在本目录执行 python demo.py
命令行自测：python demo.py --test images/hand_yes.jpg 输出图.jpg
没有识别模块时先用假坐标调界面：
      set HAND_DEMO_BOXES=320,60,760,700  &&  python demo.py
"""

import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog
from tkinter import messagebox

import hand_detector

BASE = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE, 'images')

BOX_COLOR = (230, 0, 0)
LABEL_BG = (230, 0, 0)
LABEL_FG = (255, 255, 255)
POINT_COLOR = (0, 160, 255)
CN_FONT_PATH = r'C:\Windows\Fonts\msyh.ttc'

DRAW_KEYPOINTS = False     # 想看 21 个关键点就改成 True（周五讲解时有用）


def get_font(size):
    """优先用微软雅黑，保证中文标签能显示"""
    for path in (CN_FONT_PATH, r'C:\Windows\Fonts\simhei.ttf', r'C:\Windows\Fonts\simsun.ttc'):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def imread_unicode(path):
    """cv2.imread 读不了中文路径，先读字节再解码"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError('打不开这张图：' + path)
    return img


def to_pil(frame_bgr):
    return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def draw_results(pil_img, hands, draw_points=False):
    """在 PIL 图上画手框和标签，返回一张新图（不改动原图）"""
    im = pil_img.convert('RGB').copy()
    draw = ImageDraw.Draw(im)
    w, h = im.size
    line_width = max(2, int(min(w, h) / 220))
    font_size = max(14, int(min(w, h) / 38))
    font = get_font(font_size)
    dot = max(2, line_width)

    for i, hand in enumerate(hands, 1):
        box = [int(v) for v in hand['box']]
        draw.rectangle(box, outline=BOX_COLOR, width=line_width)

        if draw_points:
            for x, y in hand.get('keypoints') or []:
                draw.ellipse([x - dot, y - dot, x + dot, y + dot], fill=POINT_COLOR)

        text = '手 %d' % i
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = max(4, font_size // 4)

        # 标签默认贴在框上方，太贴顶部就放到框内
        top = box[1] - th - pad * 2
        if top < 0:
            top = box[1] + pad
        draw.rectangle([box[0], top, box[0] + tw + pad * 2, top + th + pad * 2], fill=LABEL_BG)
        draw.text((box[0] + pad, top + pad), text, font=font, fill=LABEL_FG)

    return im


def render_result(image_path, hands, out_path, draw_points=False):
    """按原图分辨率画框并另存，GUI 和命令行共用"""
    frame = imread_unicode(image_path)
    draw_results(to_pil(frame), hands, draw_points).save(out_path, quality=92)
    return out_path


class App:
    def __init__(self, root):
        self.root = root
        root.title('手语识别演示')
        root.geometry('1120x800')
        root.minsize(760, 560)

        self.cur_image = None      # 当前打开的 PIL 图
        self.cur_path = None       # 当前图片路径
        self.cur_frame = None      # 当前图片的 BGR 数组（交给识别函数）
        self.hands = []            # 当前识别结果
        self.scale = 1.0           # 显示缩放比例
        self.tk_img = None         # 必须留着引用，否则图会消失

        bar = tk.Frame(root, padx=10, pady=8)
        bar.pack(side='top', fill='x')

        tk.Button(bar, text='打开图片', font=('Microsoft YaHei', 11, 'bold'),
                  bg='#1a73e8', fg='white', padx=16, pady=4,
                  command=self.on_open).pack(side='left')

        tk.Button(bar, text='保存结果图', font=('Microsoft YaHei', 11),
                  padx=14, pady=4, command=self.on_save).pack(side='left', padx=8)

        self.status = tk.Label(bar, text='请先点「打开图片」', font=('Microsoft YaHei', 11),
                               anchor='w')
        self.status.pack(side='left', padx=14, fill='x', expand=True)

        self.hint = tk.Label(bar, text='框坐标：左, 上, 右, 下（原图像素）',
                             font=('Microsoft YaHei', 9), fg='#888')
        self.hint.pack(side='right')

        self.canvas = tk.Canvas(root, bg='#2b2b2b', highlightthickness=0)
        self.canvas.pack(side='top', fill='both', expand=True, padx=10, pady=(0, 10))
        self.canvas.bind('<Configure>', self.on_resize)
        self.lbl_font = tkfont.Font(family='Microsoft YaHei', size=12, weight='bold')

        # 界面底部说明当前用的是哪个识别后端，免得 A 换了模块没人知道
        tk.Label(root, text='识别后端：' + hand_detector.backend_name(),
                 font=('Microsoft YaHei', 9), fg='#666', anchor='w'
                 ).pack(side='bottom', fill='x', padx=12, pady=(0, 6))

    # ---------- 交互 ----------

    def on_open(self):
        init_dir = IMAGES_DIR if os.path.isdir(IMAGES_DIR) else BASE
        path = filedialog.askopenfilename(
            title='选择一张照片',
            initialdir=init_dir,
            filetypes=[('图片文件', '*.jpg *.jpeg *.png *.bmp'), ('所有文件', '*.*')],
        )
        if not path:
            return
        try:
            self.load_path(path)
        except Exception as exc:
            messagebox.showerror('打不开这张图', str(exc))

    def load_path(self, path):
        """按路径加载并识别；不弹对话框，命令行/自动截图也走这里"""
        frame = imread_unicode(path)

        self.cur_frame = frame
        self.cur_image = to_pil(frame)
        self.cur_path = path
        self.root.title('手语识别演示 - ' + os.path.basename(path))

        # 关键：换图先清空上一张的结果，再调识别
        self.hands = []
        try:
            self.hands = hand_detector.detect_hands(
                self.cur_frame, source=os.path.basename(path))
        except Exception as exc:
            self.render_display()
            self.status.config(text='识别出错：%s' % exc, fg='#c62828')
            raise

        self.render_display()

        if self.hands:
            self.status.config(text='检测到 %d 只手' % len(self.hands), fg='#0a8f3c')
        elif hand_detector.is_placeholder():
            self.status.config(text='未检测到手（%s）' % hand_detector.last_note(),
                               fg='#b26a00')
        else:
            self.status.config(text='未检测到手', fg='#c62828')

    def on_resize(self, event):
        if self.cur_image is not None:
            self.render_display()

    def on_save(self):
        if self.cur_image is None:
            messagebox.showinfo('提示', '请先打开一张图片')
            return
        name = os.path.splitext(os.path.basename(self.cur_path))[0]
        suffix = '_hand.jpg' if self.hands else '_无手.jpg'
        out = os.path.join(IMAGES_DIR, name + suffix)
        os.makedirs(IMAGES_DIR, exist_ok=True)
        try:
            draw_results(self.cur_image, self.hands, DRAW_KEYPOINTS).save(out, quality=92)
        except Exception as exc:
            messagebox.showerror('保存失败', str(exc))
            return
        messagebox.showinfo('已保存', out)

    # ---------- 绘制 ----------

    def render_display(self):
        """按窗口大小等比缩放显示，框跟着同比例缩放"""
        if self.cur_image is None:
            return
        cw = max(self.canvas.winfo_width(), 200)
        ch = max(self.canvas.winfo_height(), 200)
        w, h = self.cur_image.size
        self.scale = min(cw / w, ch / h, 1.0)

        disp = self.cur_image.convert('RGB').resize(
            (max(1, int(w * self.scale)), max(1, int(h * self.scale))), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(disp)

        self.canvas.delete('all')
        ox = (cw - disp.size[0]) // 2
        oy = (ch - disp.size[1]) // 2
        self.canvas.create_image(ox, oy, anchor='nw', image=self.tk_img)

        for i, hand in enumerate(self.hands, 1):
            box = [v * self.scale for v in hand['box']]
            x1, y1, x2, y2 = ox + box[0], oy + box[1], ox + box[2], oy + box[3]
            self.canvas.create_rectangle(x1, y1, x2, y2, outline='#e60000', width=3)

            if DRAW_KEYPOINTS:
                r = 3
                for px, py in hand.get('keypoints') or []:
                    cx, cy = ox + px * self.scale, oy + py * self.scale
                    self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r,
                                            fill='#00a0ff', outline='')

            text = '手 %d' % i
            tw = self.lbl_font.measure(text)
            th = self.lbl_font.metrics('linespace')
            ty = y1 - th - 6
            if ty < oy:
                ty = y1 + 4
            self.canvas.create_rectangle(x1, ty, x1 + tw + 10, ty + th + 6,
                                         fill='#e60000', outline='')
            self.canvas.create_text(x1 + 5, ty + 3, anchor='nw', text=text,
                                    font=self.lbl_font, fill='white')


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == '--test':
        # 命令行自测，不开窗口，验证「调接口 -> 画框 -> 存图」整条链路
        if len(sys.argv) < 3:
            print('用法：python demo.py --test 图片路径 [输出路径]')
            return
        src = sys.argv[2]
        out = sys.argv[3] if len(sys.argv) > 3 else \
            os.path.join(IMAGES_DIR, os.path.splitext(os.path.basename(src))[0] + '_hand.jpg')
        frame = imread_unicode(src)
        hands = hand_detector.detect_hands(frame, source=os.path.basename(src))
        print('识别后端：', hand_detector.backend_name())
        print('识别结果：', hands)
        if not hands:
            if hand_detector.is_placeholder():
                print('未检测到手（%s）' % hand_detector.last_note())
            else:
                print('未检测到手（返回空列表 []），不画框')
        render_result(src, hands, out, DRAW_KEYPOINTS)
        print('结果图已保存：', out)
        return

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
