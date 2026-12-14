"""Run the keyword model in its own process with its matching MediaPipe version."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

base = Path(__file__).resolve().parent
bundled = base.parent / 'runtime' / 'keywords'
if bundled.is_dir():
    sys.path.insert(0, str(bundled))
sys.path.insert(0, str(base))
from keyword_app import Runtime, predict_video


if __name__ == '__main__':
    with redirect_stdout(sys.stderr):
        model_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None
        result = predict_video(sys.argv[1], Runtime(base, model_dir))
    print(json.dumps(result, ensure_ascii=True))
