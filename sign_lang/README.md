# 运行与验证手语识别程序

[返回项目首页](../README.md) · [下载 Windows x64 离线版](https://github.com/yifa069-glitch/campus-bicycle-detection/releases/download/handsign-v1.0.0/HandSign-Windows-x64.zip)

## 从源码启动

使用 Windows x64 和 64 位 Python 3.11，安装时保留 pip、Tcl/Tk，并启用 Python Launcher 或将 Python 加入 PATH。在仓库根目录双击 **启动程序.bat**。首次运行需要联网安装依赖，后续启动复用环境。原来的 `sign_lang/启动演示.bat` 也会进入同一个程序。

| 模块 | 入口 | 独立环境 |
| --- | --- | --- |
| 手部识别和界面 | [demo.py](demo.py)、[detect.py](detect.py)、[hand_detector.py](hand_detector.py) | `sign_lang/.venv311`，MediaPipe 0.10.21 |
| 视频关键词识别 | [recognize.py](../keyword/recognize.py)、[keyword_app.py](../keyword/keyword_app.py) | `keyword/.venv311`，MediaPipe 1.3.0 |

两套 MediaPipe 依赖不同。源码启动器会分别安装，并为识手环境处理中文模型路径。离线版直接使用附带的 `runtime`。两种方式都从项目根目录运行。

## 联调版模型路径

图片、摄像头和独立视频导出使用 ONNX Runtime。先准备 `sign_lang/weights/hand.onnx`。识词增强模式另读 `keyword/outputs/models/` 中的同名文件。请按[联调版配置](../README.md#在-windows-上运行联调版)核对两处路径。原版离线包使用原有检测器。

[静态验收记录](../docs/detection/)与脚本生成的 [界面截图](screenshots/) 分开存放。

## 验收

- **图片** 依次打开 [单手](images/单手.png)、[双手](images/双手.jpeg)、[无手](images/无手.png)，应看到 1、2、0 个框。窗口底部应显示 `detect.py.detect_hand`。点击「保存结果图」后到 `sign_lang/images/` 查看。
- **本地视频** 选一段已知含义的手语视频，观察手框是否随着手移动。按[模型配置说明](../README.md#启用视频关键词识别)选择本地模型。等关键词出现，再点「重播视频」。换片后，上一段的关键词应清空。记录命中的词、漏掉的词和多报的词。
- **摄像头** 伸手、移手、收手，核对手框出现和消失。关闭摄像头后再次打开，确认画面继续刷新。

## 导出带框视频

在仓库根目录打开 PowerShell，把命令里的 `输入.mp4` 换成实际文件路径。输出视频只绘制手框，整段关键词在界面查看。

源码版首次启动完成后运行

```powershell
.\sign_lang\.venv311\Scripts\python.exe .\sign_lang\process_video.py "输入.mp4" "out\带框结果.mp4"
```

离线版在解压后的 `HandSign` 目录运行

```powershell
.\runtime\python.exe .\sign_lang\process_video.py "输入.mp4" "out\带框结果.mp4"
```

## 排查启动问题

先确保已完整解压。若界面能显示手框但识词进程启动失败，请检查本地分类模型、关键点模型和识词环境是否齐全。源码版将两个模型放入 `keyword/outputs/` 对应位置后，在仓库根目录执行以下命令，正常情况下会显示 `classes=32`。

```powershell
.\keyword\.venv311\Scripts\python.exe .\keyword\keyword_app.py --check
```
