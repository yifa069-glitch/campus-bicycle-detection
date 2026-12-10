# Windows 图片、视频和摄像头识手演示

给组员使用的[独立压缩包](../packages/sign_lang.zip)。本版用 A 的 MediaPipe 模块定位手部，支持图片、本地视频和摄像头。手语转文字将在跨组联调时接入。

## 启动

1. 在 Windows x64 上安装 64 位 Python 3.11，包含 Tcl/Tk 和 pip。保留 Python Launcher 或勾选将 Python 加入 PATH。
2. 将 ZIP 全部解压到可写的全英文目录，例如 `D:\HandDemo`。这版 MediaPipe 在含中文的环境路径下可能找不到模型文件。
3. 双击 **启动演示.bat**。首次启动会创建独立的 `.venv311` 并联网安装依赖，之后复用该环境。程序使用 MediaPipe 0.10.21、opencv-contrib-python 4.11.0.86。
4. 窗口底部应显示 **detect.py.detect_hand（A 的识别模块）**。点击“打开图片”，选择自己的照片，或使用包中 images 文件夹内的样图。点“保存结果图”后按弹窗路径查看。

## 视频和摄像头

点击“打开视频”选择本地视频。播放时观察手进入、移动、离开画面时的框，视频结束后自动停止。点击“打开摄像头”可实时预览，再点“关闭摄像头”释放设备。

如需导出带框视频，在程序目录运行以下命令，结果保存在 `out/demo_video.mp4`。

```powershell
.\.venv311\Scripts\python.exe process_video.py "输入.mp4"
```

## 核对结果

| 调试图 | 应看到的结果 |
| --- | --- |
| 单手.png | 1 个框，覆盖手部 |
| 双手.jpeg | 2 个框，分别覆盖两只手 |
| 无手.png | 0 个框，切换后旧框消失 |

screenshots 中保留了 B 提交的界面截图。正式验收时由 C 换用另外预留的三张照片，核对框数和位置。若启动失败，请保留黑色窗口的报错并发给 B。

## 代码入口

`demo.py` 读取图片并调用 `hand_detector.detect_hands`。适配层调用 A 的 `detect.detect_hand`，输入为 OpenCV 的 BGR 图像，输出手框和关键点。A 的函数保留每点的 x、y、z，当前界面取 x、y 用于绘制。无手时返回空列表。

在解压目录打开 PowerShell，可以运行下面的命令复测一张图并保存结果。

```powershell
.\启动演示.bat --test "images\双手.jpeg" "双手结果.jpg"
```
