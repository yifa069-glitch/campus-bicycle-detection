# -*- coding: utf-8 -*-
"""显示图片、视频与摄像头的手框，独立进程分析本地视频的关键词。"""

import json
import os
import subprocess
import tempfile
from pathlib import Path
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

REQUIRED_MODEL_FILES = ('keyword_model.pt', 'models/holistic_landmarker.task')
ROI_MODEL_FILES = ('hand.onnx', 'hand_landmarker.task', 'pose_landmarker_lite.task')


def missing_files(model_dir, relatives):
    """返回模型目录里缺失的相对路径，顺序固定，便于界面稳定显示。"""
    root = Path(model_dir)
    return [name for name in relatives if not (root / name).is_file()]


def hand_label(hand, index):
    """优先显示识词帧里的左右手标签，图片/摄像头仍用通用编号。"""
    return str(hand.get('label') or ('手 %d' % index))


def describe_pipeline(pipeline):
    """把 worker 返回的 pipeline 元数据翻译成验收时可读的模式说明。"""
    pipeline = pipeline or {}
    backend = pipeline.get('backend')
    names = {'roi': 'ROI（YOLO + MediaPipe）', 'base': '原版 Holistic'}
    if backend in names:
        name = names[backend]
    elif backend:
        name = '未知模式（%s）' % backend
    else:
        name = '模式未返回'
    parts = [name]
    if backend == 'roi' and pipeline.get('stride'):
        parts.append('每 %s 帧检手' % pipeline.get('stride'))
    missing = pipeline.get('missing') or []
    if missing:
        parts.append('回退原因：缺少 ' + '、'.join(str(item) for item in missing))
    return ' · '.join(parts)


def format_keyword_result(result):
    """显示实际识词模式、耗时和候选词；候选词为空时明确提示。"""
    elapsed = result.get('elapsed_seconds')
    elapsed_text = '耗时未知' if elapsed is None else '耗时 %.2f 秒' % float(elapsed)
    items = [
        '%s %.0f%%' % (item.get('token', '?'), float(item.get('prob', 0.0)) * 100.0)
        for item in (result.get('keywords') or [])
    ]
    mode = describe_pipeline(result.get('pipeline') or {})
    return '识词模式：%s · %s · 重播查看手框  |  %s' % (
        mode, elapsed_text, '  ·  '.join(items) or '没有达到阈值的词')


def hands_from_preview(row, frame_size):
    """把识词进程的 (2,21,2) 归一化关键点还原为当前帧上的左右手框。"""
    height, width = frame_size[:2]
    hands = []
    for index, points in enumerate(np.asarray(row)):
        points = np.asarray(points, dtype=np.float32)
        if points.shape != (21, 2) or not np.isfinite(points).all():
            continue
        xy = np.clip(points * (width, height), 0, (width - 1, height - 1)).astype(int)
        hands.append({
            'box': [int(xy[:, 0].min()), int(xy[:, 1].min()),
                    int(xy[:, 0].max()), int(xy[:, 1].max())],
            'keypoints': xy.tolist(),
            'label': '左手' if index == 0 else '右手',
        })
    return hands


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

        text = hand_label(hand, i)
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
        root.geometry('1080x690')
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
        self.video_path = None
        self.worker = None
        self.poll_job = None
        self.worker_log = None
        self.preview_dir = None
        self.preview = None
        self.model_dir = Path(BASE).parent / 'keyword' / 'outputs'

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

        results = tk.Frame(root, bg='#eaf2fc', padx=12, pady=9)
        results.pack(fill='x', padx=10, pady=(0, 8))
        self.replay = tk.Button(results, text='重播视频', command=self.replay_video, state='disabled')
        self.replay.pack(side='right', padx=4)
        tk.Button(results, text='选择模型', command=self.choose_model).pack(side='right', padx=4)
        self.words = tk.Label(results, text=self.model_hint(),
                              font=('Microsoft YaHei', 11), bg='#eaf2fc', fg='#173d65',
                              anchor='w', justify='left', wraplength=620)
        self.words.pack(side='left', fill='x', expand=True)
        results.bind('<Configure>', lambda e: self.words.config(wraplength=max(350, e.width-230)))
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
        self.clear_video()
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
            # cur_image 只保存原帧，框由画布叠加；保存时再生成带框结果图，避免视频里重复画框。
            draw_results(self.cur_image, self.hands, DRAW_KEYPOINTS).save(out, quality=92)
        except Exception as exc:
            messagebox.showerror('保存失败', str(exc))
            return
        messagebox.showinfo('已保存', out)

    # ---------- 视频 / 摄像头 ----------

    def missing_models(self):
        return missing_files(self.model_dir, REQUIRED_MODEL_FILES)

    def missing_roi_models(self):
        return missing_files(self.model_dir, ROI_MODEL_FILES)

    def models_available(self):
        return not self.missing_models()

    def model_hint(self):
        missing = self.missing_models()
        if missing:
            return '未启用视频识词：缺少 %s。当前仍可显示手框。' % '、'.join(missing)
        missing_roi = self.missing_roi_models()
        mode = (os.environ.get('HAND_MODE') or 'auto').strip().lower()
        if missing_roi and mode == 'auto':
            return ('识词模型已就绪；自动回退原版 Holistic：缺少 %s。'
                    % '、'.join(missing_roi))
        if missing_roi and mode == 'roi':
            return ('ROI 模式缺少 %s；识词会失败，请补齐或改用 HAND_MODE=auto/base。'
                    % '、'.join(missing_roi))
        return '识词模型已就绪。打开本地视频可查看整段候选关键词。'

    def choose_model(self):
        filename = filedialog.askopenfilename(
            title='选择本地模型目录中的 keyword_model.pt',
            filetypes=[('关键词模型', 'keyword_model.pt')])
        if not filename:
            return
        model = Path(filename)
        if model.name != 'keyword_model.pt' or not (model.parent / 'models/holistic_landmarker.task').is_file():
            messagebox.showerror('模型不完整', '请确认 keyword_model.pt 同目录下有 models/holistic_landmarker.task。')
            return
        self.model_dir = model.parent
        if self.video_path:
            self.load_video(self.video_path)
        else:
            self.words.config(text=self.model_hint())

    def on_open_video(self):
        init_dir = os.path.join(os.path.dirname(BASE), 'videos')
        if not os.path.isdir(init_dir):
            init_dir = os.path.expanduser('~')
        path = filedialog.askopenfilename(
            title='选择一段视频',
            initialdir=init_dir,
            filetypes=[('视频文件', '*.mp4 *.avi *.mov *.mkv'), ('所有文件', '*.*')],
        )
        if path:
            self.load_video(path)

    def load_video(self, path):
        self.clear_video()
        self.video_path = path
        self.cur_path = path
        if not self.replay_video():
            self.clear_video()
            return
        self.replay.config(state='normal')
        if not self.models_available():
            return
        self.words.config(text='正在分析整段视频，播放结束后仍可等待结果…')
        keyword_dir = os.path.join(os.path.dirname(BASE), 'keyword')
        script = os.path.join(keyword_dir, 'recognize.py')
        # 源码版使用第二个环境。离线版通过 recognize.py 选择独立的依赖目录。
        interpreter = os.path.join(keyword_dir, '.venv311', 'Scripts', 'python.exe')
        if not os.path.isfile(interpreter):
            interpreter = sys.executable
        try:
            self.worker_log = tempfile.TemporaryFile()
            self.preview_dir = tempfile.TemporaryDirectory()
            self.worker = subprocess.Popen(
                [interpreter, '-B', '-X', 'utf8', script, path, str(self.model_dir)],
                env=dict(os.environ, HAND_PREVIEW_DIR=self.preview_dir.name),
                stdout=subprocess.PIPE, stderr=self.worker_log,
                creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as exc:
            self.clear_video()
            self.words.config(text='关键词进程启动失败：' + str(exc))
            return
        self.poll_job = self.root.after(150, self.poll_words)

    def _discard_preview(self):
        """丢弃上一段识词帧关键点及其临时目录，换片/失败时都要调用。"""
        self.preview = None
        if self.preview_dir is not None:
            self.preview_dir.cleanup()
            self.preview_dir = None

    def poll_words(self):
        self.poll_job = None
        if self.worker.poll() is None:
            self.poll_job = self.root.after(150, self.poll_words)
            return
        returncode = self.worker.returncode
        output, _ = self.worker.communicate()
        self.worker = None
        self.worker_log.seek(0)
        log = self.worker_log.read().decode('utf-8', errors='replace')
        self.worker_log.close()
        self.worker_log = None
        try:
            result = json.loads(output)
        except ValueError:
            self._discard_preview()
            lines = [line for line in log.strip().splitlines() if line.strip()]
            detail = lines[-1] if lines else '识词进程异常退出（返回码 %s）' % returncode
            self.words.config(text='识词失败：' + detail)
            print(log, file=sys.stderr)
            return
        try:
            self.preview = np.load(Path(self.preview_dir.name) / "preview.npy", allow_pickle=False)
        except (AttributeError, OSError, ValueError):
            self.preview = None
        finally:
            if self.preview_dir is not None:
                self.preview_dir.cleanup()
                self.preview_dir = None
        self.words.config(text=format_keyword_result(result))

    def clear_video(self):
        if self.poll_job is not None:
            self.root.after_cancel(self.poll_job)
            self.poll_job = None
        if self.worker is not None:
            if self.worker.poll() is None:
                self.worker.terminate()
            self.worker.communicate()
            self.worker = None
        if self.worker_log is not None:
            self.worker_log.close()
            self.worker_log = None
        self._discard_preview()
        self.video_path = None
        self.words.config(text=self.model_hint())
        self.replay.config(state='disabled')

    def replay_video(self):
        path = self.video_path
        self._stop_playback(silent=True)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror('打不开视频', path)
            return
        self.play_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.root.title('手语识别演示 - ' + os.path.basename(path))
        self._start_playback(cap, 'video', self.play_fps)
        return True

    def toggle_camera(self):
        if self.play_mode == 'camera':
            self._stop_playback()
            return
        self.clear_video()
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
            if self.play_mode == 'video' and self.preview is not None:
                self.hands = []
                if self.frame_no <= len(self.preview):
                    self.hands = hands_from_preview(self.preview[self.frame_no-1], frame.shape)
            elif self.play_mode == 'video' and self.worker is not None:
                self.hands = []
            else:
                self.hands = hand_detector.detect_hands(frame)
        except Exception as exc:
            self._stop_playback()
            self.status.config(text='识别出错：%s' % exc, fg='#c62828')
            return

        # 框统一在画布层绘制；视频帧本身保持原样，避免每帧画两遍、保存时又没有框。
        self.cur_image = to_pil(frame)
        self.render_display()

        cost = time.time() - self.t_start
        speed = self.frame_no / cost if cost > 0 else 0
        if self.play_mode == 'video' and self.worker is not None:
            self.status.config(text='正在分析，完成后重播查看手框')
        elif self.hands:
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
        self.clear_video()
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

            text = hand_label(hand, i)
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
