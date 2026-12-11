# -*- coding: utf-8 -*-
"""手语识别演示（组员 B）—— 图片 / 本地视频 / 摄像头 三个入口

职责：读图片或视频帧或摄像头画面 -> 调 hand_detector.detect_hands() 拿手框
      -> 画框显示；手离开画面时框自动消失；可另存结果图
      视频播完自动停；摄像头随时开/关，关掉后能再打开

启动：双击 启动演示.bat，或在本目录执行 python demo.py
命令行自测：python demo.py --test images/hand_yes.jpg 输出图.jpg
没有识别模块时先用假坐标调界面：
      set HAND_DEMO_BOXES=320,60,760,700  &&  python demo.py
"""

import os
import sys
import time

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

        self.cap = None            # 视频 / 摄像头句柄
        self.play_job = None       # 播放循环的 after() 任务号
        self.play_mode = None      # None / 'video' / 'camera'
        self.play_fps = 25.0
        self.frame_no = 0
        self.t_start = 0.0
        self.playing = False

        bar = tk.Frame(root, padx=10, pady=8)
        bar.pack(side='top', fill='x')

        tk.Button(bar, text='打开图片', font=('Microsoft YaHei', 11, 'bold'),
                  bg='#1a73e8', fg='white', padx=16, pady=4,
                  command=self.on_open).pack(side='left')

        tk.Button(bar, text='打开视频', font=('Microsoft YaHei', 11),
                  bg='#2e7d32', fg='white', padx=14, pady=4,
                  command=self.on_open_video).pack(side='left', padx=(8, 0))

        self.btn_camera = tk.Button(bar, text='打开摄像头', font=('Microsoft YaHei', 11),
                                    bg='#6a1b9a', fg='white', padx=14, pady=4,
                                    command=self.toggle_camera)
        self.btn_camera.pack(side='left', padx=8)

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

        # 关窗口前必须释放摄像头，不然下次打不开
        root.protocol('WM_DELETE_WINDOW', self.on_quit)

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
        self._stop_playback(silent=True)      # 切到静态图时先停掉视频/摄像头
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
            messagebox.showinfo('提示', '请先打开一张图片或一段视频')
            return
        if self.play_mode == 'camera':
            name = 'camera'
        else:
            name = os.path.splitext(os.path.basename(self.cur_path or 'frame'))[0]
        suffix = '_hand.jpg' if self.hands else '_无手.jpg'
        out = os.path.join(IMAGES_DIR, name + suffix)
        os.makedirs(IMAGES_DIR, exist_ok=True)
        try:
            self.cur_image.save(out, quality=92)
        except Exception as exc:
            messagebox.showerror('保存失败', str(exc))
            return
        messagebox.showinfo('已保存', out)

    # ---------- 视频 / 摄像头 ----------

    def on_open_video(self):
        init_dir = BASE
        path = filedialog.askopenfilename(
            title='选择一段视频',
            initialdir=init_dir,
            filetypes=[('视频文件', '*.mp4 *.avi *.mov *.mkv'), ('所有文件', '*.*')],
        )
        if not path:
            return
        self._stop_playback(silent=True)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror('打不开视频', path)
            return
        self.play_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.root.title('手语识别演示 - ' + os.path.basename(path))
        self._start_playback(cap, 'video', self.play_fps)

    def toggle_camera(self):
        if self.play_mode == 'camera':
            self._stop_playback()
            return
        self._stop_playback(silent=True)
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            messagebox.showerror(
                '打不开摄像头',
                '没有找到可用的摄像头（可能没插，或被别的程序占用）。\n'
                '没有摄像头的话，这一段请用手机拍视频代替。')
            return
        self.root.title('手语识别演示 - 摄像头')
        self._start_playback(cap, 'camera', 30.0)

    def _start_playback(self, cap, mode, fps):
        self.cap = cap
        self.play_mode = mode
        self.play_fps = fps
        self.playing = True
        self.frame_no = 0
        self.t_start = time.time()
        self.hands = []
        if mode == 'camera':
            self.btn_camera.config(text='关闭摄像头')
        self.play_job = self.root.after(1, self._tick)

    def _tick(self):
        self.play_job = None
        if not self.playing or self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            if self.play_mode == 'camera':
                self._stop_playback()
                self.status.config(text='摄像头没画面了，已停止', fg='#c62828')
            else:
                self._stop_playback()
                self.status.config(text='视频播放结束', fg='#0a8f3c')
            return

        self.frame_no += 1
        self.cur_frame = frame
        # 每帧都重新识别：手移开时结果为空，旧框自动消失
        try:
            self.hands = hand_detector.detect_hands(frame)
        except Exception as exc:
            self._stop_playback()
            self.status.config(text='识别出错：%s' % exc, fg='#c62828')
            return

        self.cur_image = draw_results(to_pil(frame), self.hands, DRAW_KEYPOINTS)
        self.render_display()

        cost = time.time() - self.t_start
        speed = self.frame_no / cost if cost > 0 else 0
        if self.hands:
            self.status.config(text='检测到 %d 只手   %.1f 帧/秒' % (len(self.hands), speed),
                               fg='#0a8f3c')
        else:
            self.status.config(text='画面里没有手   %.1f 帧/秒' % speed, fg='#b26a00')

        if self.play_mode == 'video':
            delay = max(1, int(1000.0 / max(self.play_fps, 1)))
        else:
            delay = 1
        self.play_job = self.root.after(delay, self._tick)

    def _stop_playback(self, silent=False):
        self.playing = False
        if self.play_job is not None:
            try:
                self.root.after_cancel(self.play_job)
            except Exception:
                pass
            self.play_job = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
            hand_detector.close_model()
        was = self.play_mode
        self.play_mode = None
        try:
            self.btn_camera.config(text='打开摄像头')
        except Exception:
            pass
        if not silent and was is not None:
            self.status.config(text='已停止', fg='#666')

    def on_quit(self):
        self._stop_playback(silent=True)
        self.root.destroy()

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
