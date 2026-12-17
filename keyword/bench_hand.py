"""Compare three modes in fresh workers. JSON lines omit source paths."""

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        raise SystemExit("python keyword/bench_hand.py video.mp4 [video2.mp4 ...]")
    root = Path(__file__).resolve().parent
    for number, video in enumerate(sys.argv[1:], 1):
        for mode, stride in [("base", 1), ("roi", 1), ("roi", 3)]:
            env = dict(os.environ, HAND_MODE=mode, HAND_STRIDE=str(stride))
            env.pop("HAND_PREVIEW_DIR", None)
            times = []
            results = []
            for trial in range(4):
                start = time.perf_counter()
                data = subprocess.check_output(
                    [
                        sys.executable,
                        str(root / "recognize.py"),
                        video,
                        str(root / "outputs"),
                    ],
                    env=env,
                )
                times.append(time.perf_counter() - start)
                row = json.loads(data)
                if row["pipeline"]["backend"] != mode:
                    raise RuntimeError("识词模式不符")
                results.append(row)
            wall = statistics.median(times[1:])
            print(
                json.dumps(
                    {
                        "id": number,
                        "cold_s": times[0],
                        "median_s": wall,
                        "fps": row["decoded_frames"] / wall,
                        "frames": row["decoded_frames"],
                        "runs_s": times[1:],
                        "pipeline": row["pipeline"],
                        "hands": row["hands_per_side"],
                        "keywords": row["keywords"],
                        "stable_tokens": len(
                            {
                                tuple(k["token"] for k in item["keywords"])
                                for item in results[1:]
                            }
                        )
                        == 1,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
