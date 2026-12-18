"""Run local videos through the real detector, landmarks and GRU. No video export."""
import argparse
import json
import os
from pathlib import Path

import torch

from keyword_app import Runtime, predict_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--stride", type=int, choices=(1, 3), default=3)
    args = parser.parse_args()
    os.environ.update(HAND_MODE="roi", HAND_STRIDE=str(args.stride))
    os.environ.pop("HAND_PREVIEW_DIR", None)
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    runtime = Runtime(root, root / "outputs")
    if runtime.model_type != "gru":
        raise RuntimeError("需要 GRU 权重")
    trace = {}

    def inspect_input(model, inputs):
        x, valid = inputs
        if x.shape != (1, 120, 300) or valid.shape != (1, 120) or not torch.isfinite(x).all():
            raise ValueError("GRU 输入维度或数值异常")
        trace.update(shape=list(x.shape), valid_steps=int(valid.sum()))

    runtime.model.register_forward_pre_hook(inspect_input)
    for video in args.videos:
        trace.clear()
        row = predict_video(video, runtime)
        pipeline = row["pipeline"]
        if (pipeline["backend"] != "roi" or pipeline["stride"] != args.stride
                or not pipeline["yolo_calls"] or not trace):
            raise RuntimeError("联调链路不完整")
        row["input"] = video.stem
        row.update(trace, threshold=runtime.threshold)
        if not trace["valid_steps"] and row["keywords"]:
            raise RuntimeError("无有效时间步却返回了候选词")
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
