# 校园自行车识别

本周图片、视频和摄像头识手演示：[下载 Windows 程序包](packages/sign_lang.zip) · [启动与验收说明](sign_lang/README.md)。

在 Windows 电脑上选择校园照片，使用 YOLOv8n 检测自行车，显示检测框并保存结果图。当前仅返回置信度达到 0.5 的自行车。

## Windows 离线版（推荐组员使用）

[下载 Windows x64 离线包（317 MiB）](https://github.com/yifa069-glitch/campus-bicycle-detection/releases/download/windows-offline-v1/campus-bicycle-windows-x64-offline.zip)。私有仓库需要先登录具有访问权限的 GitHub 账号。

1. 在 Windows 10/11 x64 电脑上将 ZIP **全部解压**到可写的新目录，例如 `D:\BikeDemo`。保留解压后的目录结构。
2. 双击解压目录中的 **启动演示.bat**。包内自带 Python、Tk、CPU 推理依赖及 YOLOv8n 权重，解压后可离线运行。
3. 点“打开图片”，选择 `images/bike_yes.jpg`，预期出现一个自行车框。换成 `images/bike_no.jpg`，预期旧框消失。也可以选择自己的照片。
4. 点“保存结果图”，按弹窗路径打开保存的图片。若启动失败，把黑色窗口里的完整报错截图发给队长。

## 源码和轻量包启动

安装标准 64 位 Python 3.11 或 3.14（含 Tk 和 pip），双击根目录的「启动演示.bat」。首次运行需联网安装依赖。组员也可以下载 packages 目录中兼容 3.11 和 3.14 的压缩包，全部解压后启动。详细操作和样图来源见「启动说明.txt」。

## 项目记录

docs 保存小组分工和交接说明，images 保存测试照片，results 保存实测输出。B 已在另一台电脑验证启动、画框、换图和保存。12 月 3 日的五张校园照片按顺序检出 1、0、1、1、0 个框；车辆重叠时存在漏检。周日预留照片的现场验收尚待完成。
