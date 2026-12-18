"""从本地视频提取关键点并预测整段视频的候选关键词。"""
from __future__ import annotations

import argparse
import os
from src.hand_roi import extract
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.config import load_config
from src.extract_mediapipe import ensure_model, extract_video
from src.features import featurize, make_windows, normalize_sequence
from src.model_keyword import load_checkpoint
from src.utils import ensure_dir, save_json

APP_TITLE = "超市手语 · 关键词识别（演示版）"


class Runtime:
    """在当前识别进程内复用分类模型。"""

    def __init__(self, root: Path, model_dir: Path | None = None) -> None:
        self.root = root
        self.cfg = load_config()
        self.model_path = (model_dir or root / "outputs") / "keyword_model.pt"
        if not self.model_path.is_file():
            raise FileNotFoundError(f"找不到模型：{self.model_path}")
        self.model, self.ckpt = load_checkpoint(self.model_path)
        self.class_tokens = list(self.ckpt["class_tokens"])
        self.layout = str(self.ckpt["layout"])
        self.model_type = str(self.ckpt["model_type"])
        self.window = int(self.ckpt["feature_config"].get("window", 11))
        self.fixed_len = int(self.ckpt["feature_config"].get("fixed_len", 120))
        self.threshold = float(self.ckpt.get("threshold", 0.5))
        if model_dir is None:
            self.mp_model = self.cfg.resolve_project_path(self.cfg.get("inference.mediapipe_model"))
        else:
            self.mp_model = model_dir / "models" / "holistic_landmarker.task"
        ensure_model(self.mp_model)


def predict_video(video: str | Path, runtime: Runtime, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """根据视频内容预测关键词和分数。"""
    t0 = time.perf_counter()
    video = Path(video)
    if not video.is_file():
        raise FileNotFoundError(f"视频不存在：{video}")
    if progress:
        progress("正在加载 MediaPipe 模型…")
    ensure_model(runtime.mp_model)
    if progress:
        progress("正在提取 543 点，请稍候（通常 10–60 秒）…")
    kp, meta = extract(
        video, extract_video,
        model_path=runtime.mp_model,
        min_detection_confidence=float(runtime.cfg.get("inference.min_detection_confidence", 0.5)),
        min_tracking_confidence=float(runtime.cfg.get("inference.min_tracking_confidence", 0.5)),
        fps_fallback=float(runtime.cfg.get("inference.fps_fallback", 30.0)),
    )
    if progress:
        progress("正在归一化 + 特征整理…")
    seq, valid, _ = normalize_sequence(kp, runtime.layout)
    feat, valid = featurize(seq, valid, runtime.layout, fixed_len=runtime.fixed_len, augment=False)

    if progress:
        progress("正在分类…")
    import torch

    with torch.no_grad():
        if runtime.model_type == "mlp":
            windows, _ = make_windows(feat, valid, window=runtime.window)
            x = torch.from_numpy(windows)
            probs = torch.sigmoid(runtime.model(x)).mean(dim=0).cpu().numpy()
        else:
            x = torch.from_numpy(feat).unsqueeze(0)
            v = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0)
            probs = torch.sigmoid(runtime.model(x, v))[0].cpu().numpy()

    # 全部遮蔽时 attention 仍能产生数值，不能把这些分数当成识词结果。
    if runtime.model_type == "gru" and not valid.any():
        probs = np.empty(0, dtype=np.float32)
    order = np.argsort(-probs)
    keywords = [
        {"token": runtime.class_tokens[int(i)], "prob": float(probs[int(i)])}
        for i in order
        if float(probs[int(i)]) >= runtime.threshold
    ]
    max_prob = float(probs.max()) if len(probs) else 0.0
    low_confidence = not keywords or max_prob < runtime.threshold

    result = {
        "input": str(video),
        "keywords": keywords,
        "low_confidence": low_confidence,
        "max_prob": max_prob,
        "layout": runtime.layout,
        "model_type": runtime.model_type,
        "valid_steps": int(valid.sum()),
        "decoded_frames": meta.get("decoded_frames"),
        "pipeline": {k: meta[k] for k in ("backend", "stride", "yolo_calls", "p95_ms", "missing") if k in meta},
        "hands_per_side": np.isfinite(kp[:,501:].reshape(-1,2,21,2)).all(axis=(2,3)).sum(axis=0).tolist(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    if not len(probs):
        result["warning"] = "没有有效时间步，无法识词，请检查双手与肩部是否同时可见"
    cache = os.environ.get("HAND_PREVIEW_DIR")
    if cache:
        np.save(Path(cache) / "preview.npy", kp[:,501:].reshape(-1,2,21,2), allow_pickle=False)
    return result


def format_result(result: dict[str, Any]) -> str:
    lines = ["=== 识别结果 ===", f"输入：{result['input']}", ""]
    lines.append(f"识别到的关键词（阈值 0.5）：")
    if result.get("warning"):
        lines.append(result["warning"])
    elif result["low_confidence"]:
        lines.append("  低置信度：所有关键词概率均 < 0.5，仅供参考")
    elif not result["keywords"]:
        lines.append("  （无）")
    else:
        for item in result["keywords"]:
            lines.append(f"  {item['token']} ({item['prob']:.2f})")
    return "\n".join(lines)


def _build_gui(runtime: Runtime, *, smoke: bool = False) -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from tkinter.scrolledtext import ScrolledText

    root = tk.Tk()
    root.title(APP_TITLE)
    root.geometry("820x660")
    root.minsize(720, 560)
    try:
        root.option_add("*Font", ("Microsoft YaHei UI", 10))
    except Exception:
        pass

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("Title.TLabel", font=("Microsoft YaHei UI", 16, "bold"))
    style.configure("Hint.TLabel", foreground="#6b6b6b")
    style.configure("Run.TButton", font=("Microsoft YaHei UI", 11, "bold"))

    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="超市手语 · 关键词识别", style="Title.TLabel").pack(anchor="w")
    ttk.Label(
        frame,
        text="候选词按模型分数排序，结果覆盖整段视频。",
        style="Hint.TLabel",
    ).pack(anchor="w", pady=(2, 12))

    path_row = ttk.Frame(frame)
    path_row.pack(fill="x")
    ttk.Label(path_row, text="视频文件：").pack(side="left")
    path_var = tk.StringVar()
    entry = ttk.Entry(path_row, textvariable=path_var)
    entry.pack(side="left", fill="x", expand=True, padx=(4, 8))
    ttk.Button(path_row, text="选择 mp4…", command=lambda: _browse()).pack(side="left")

    btn_row = ttk.Frame(frame)
    btn_row.pack(fill="x", pady=8)
    run_btn = ttk.Button(btn_row, text="开始识别", style="Run.TButton", command=lambda: _start())
    run_btn.pack(side="left")
    ttk.Button(btn_row, text="清空结果", command=lambda: _clear()).pack(side="left")
    ttk.Button(btn_row, text="保存结果", command=lambda: _save()).pack(side="left", padx=8)
    ttk.Button(btn_row, text="复制结果", command=lambda: _copy()).pack(side="left")

    ttk.Label(frame, textvariable=status_var, style="Hint.TLabel").pack(anchor="w", pady=(0, 6))

    out = ScrolledText(frame, height=20, wrap="word", font=("Microsoft YaHei UI", 10))
    out.pack(fill="both", expand=True)
    out.insert("1.0", "等待识别…\n\n提示：第一次运行模型加载约几秒；视频提取 10–60 秒。")
    out.configure(state="disabled")

    state: dict[str, Any] = {"running": False, "result": None}

    def _set_text(text: str) -> None:
        out.configure(state="normal")
        out.delete("1.0", "end")
        out.insert("1.0", text)
        out.configure(state="disabled")

    def _browse() -> None:
        p = filedialog.askopenfilename(
            title="选择手语视频",
            filetypes=[("MP4 视频", "*.mp4"), ("所有文件", "*.*")],
        )
        if p:
            path_var.set(p)

    def _clear() -> None:
        state["result"] = None
        _set_text("等待识别…")
        status_var.set("已清空。")

    def _copy() -> None:
        if not state["result"]:
            messagebox.showinfo("没有结果", "请先识别。")
            return
        root.clipboard_clear()
        root.clipboard_append(format_result(state["result"]))
        status_var.set("结果已复制到剪贴板。")

    def _save() -> None:
        if not state["result"]:
            messagebox.showinfo("没有结果", "请先识别。")
            return
        p = filedialog.asksaveasfilename(
            title="保存识别结果",
            defaultextension=".txt",
            filetypes=[("文本文件", "*.txt"), ("JSON", "*.json")],
            initialfile="关键词识别结果.txt",
        )
        if not p:
            return
        try:
            path = Path(p)
            if path.suffix.lower() == ".json":
                save_json(path, state["result"])
            else:
                path.write_text(format_result(state["result"]), encoding="utf-8")
            status_var.set(f"已保存：{path}")
        except Exception as exc:
            messagebox.showerror("保存失败", f"{type(exc).__name__}: {exc}")

    def _start() -> None:
        if state["running"]:
            return
        video = path_var.get().strip().strip('"')
        if not video:
            messagebox.showwarning("请选择视频", "先选择一个 .mp4 文件。")
            return
        if not Path(video).is_file():
            messagebox.showerror("文件不存在", video)
            return
        state["running"] = True
        run_btn.configure(state="disabled")
        status_var.set("开始识别，请稍候…")
        _set_text("正在识别，请稍候…\n\n不要关闭窗口。")

        def worker() -> None:
            try:
                result = predict_video(video, runtime, progress=lambda s: root.after(0, status_var.set, s))
                root.after(0, done_ok, result)
            except Exception as exc:
                root.after(0, done_err, exc, traceback.format_exc())

        def done_ok(result: dict[str, Any]) -> None:
            state["result"] = result
            state["running"] = False
            run_btn.configure(state="normal")
            status_var.set(f"完成，用时 {result['elapsed_seconds']:.1f}s。")
            _set_text(format_result(result))
            try:
                ensure_dir(root_dir / "outputs")
                save_json(root_dir / "outputs" / "gui_last_result.json", result)
                (root_dir / "outputs" / "gui_last_result.txt").write_text(format_result(result), encoding="utf-8")
            except Exception:
                pass

        def done_err(exc: Exception, tb: str) -> None:
            state["running"] = False
            run_btn.configure(state="normal")
            status_var.set("识别失败。")
            _set_text(f"识别失败：{type(exc).__name__}: {exc}\n\n{tb}")
            messagebox.showerror("识别失败", f"{type(exc).__name__}: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def _on_close() -> None:
        if state["running"]:
            if not messagebox.askyesno("正在识别", "识别还没结束，确定关闭吗？"):
                return
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root_dir = runtime.root
    if smoke:
        root.after(700, root.destroy)
    root.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="超市手语关键词识别（GUI/演示）")
    parser.add_argument("--check", action="store_true", help="只检查模型与依赖，不开 GUI")
    parser.add_argument("--cli", action="store_true", help="命令行模式（调试）")
    parser.add_argument("--video", default=None, help="--cli 时的视频路径")
    parser.add_argument("--gui-check", action="store_true", help="构建 GUI 后立即关闭，用于自检")
    args = parser.parse_args(argv)
    root_dir = Path(__file__).resolve().parent
    try:
        runtime = Runtime(root_dir)
    except Exception as exc:
        print(f"启动失败：{type(exc).__name__}: {exc}")
        if not args.check:
            try:
                import tkinter.messagebox as mb

                mb.showerror("启动失败", f"{type(exc).__name__}: {exc}")
            except Exception:
                pass
        return 2
    if args.check:
        print("模型加载成功")
        print(f"layout={runtime.layout}, model={runtime.model_type}, classes={len(runtime.class_tokens)}")
        return 0
    if args.cli:
        if not args.video:
            print("--cli 需要 --video")
            return 2
        try:
            result = predict_video(args.video, runtime)
        except Exception as exc:
            print(f"识别失败：{type(exc).__name__}: {exc}")
            return 2
        print(format_result(result))
        return 0
    if args.gui_check:
        # 真正构建完整窗口并自动关闭，验证控件/布局/闭包没有语法或运行时错误。
        try:
            _build_gui(runtime, smoke=True)
        except Exception as exc:
            print(f"GUI 构建失败：{type(exc).__name__}: {exc}")
            return 2
        print("GUI OK")
        return 0
    return _build_gui(runtime)


if __name__ == "__main__":
    raise SystemExit(main())
