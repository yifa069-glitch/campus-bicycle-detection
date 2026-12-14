"""为 Windows 源码版准备两个相互独立的 Python 3.11 环境。"""
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]


def prepare(folder):
    env = folder / ".venv311"
    python = env / "Scripts" / "python.exe"
    if not python.is_file():
        venv.create(env, with_pip=True)
    requirements = folder / "requirements.txt"
    installed = env / "installed-requirements.txt"
    if not installed.exists() or installed.read_bytes() != requirements.read_bytes():
        subprocess.run([python, "-m", "pip", "install", "-r", requirements], check=True)
        installed.write_bytes(requirements.read_bytes())
    return python


def enable_chinese_paths():
    # MediaPipe 0.10.21 原生层在 Windows 上无法打开含中文的绝对路径。
    # 只处理本项目的独立环境，启动时工作目录固定在仓库根目录。
    module = ROOT / "sign_lang/.venv311/Lib/site-packages/mediapipe/python/solution_base.py"
    if str(module).isascii():
        return
    source = module.read_text(encoding="utf-8")
    original = "    resource_util.set_resource_dir(root_path)"
    relative = "    root_path = os.path.relpath(root_path)"
    if relative not in source:
        if original not in source:
            raise RuntimeError("请核对识手环境中的 MediaPipe 版本，应为 0.10.21。")
        module.write_text(source.replace(original, relative + "\n" + original), encoding="utf-8")


if __name__ == "__main__":
    if sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32:
        raise SystemExit("请安装 64 位 Python 3.11，安装时保留 pip 和 Tcl/Tk。")
    main_python = prepare(ROOT / "sign_lang")
    enable_chinese_paths()
    prepare(ROOT / "keyword")
    command = [main_python, "-B", "-X", "utf8", ROOT / "sign_lang/demo.py", *sys.argv[1:]]
    raise SystemExit(subprocess.call(command, cwd=ROOT))
