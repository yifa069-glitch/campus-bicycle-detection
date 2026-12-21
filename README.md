# 超市手语关键词识别

在 Windows 上给图片、视频和摄像头画面中的手画框。加载本地识词模型后，程序还能分析购物手语视频，在窗口上方列出整段视频的候选词和分数。

## 版本与评测

| 需要做什么 | 入口 |
| --- | --- |
| 下载 Windows 演示版或查看原版源码 | [离线版](https://github.com/yifa069-glitch/campus-bicycle-detection/releases/tag/handsign-v1.0.0) · [main](https://github.com/yifa069-glitch/campus-bicycle-detection/tree/main) |
| 联调 YOLO、MediaPipe 和 BiGRU | [feature/hand-roi](https://github.com/yifa069-glitch/campus-bicycle-detection/tree/feature/hand-roi) · [配置与验收](https://github.com/yifa069-glitch/campus-bicycle-detection/blob/feature/hand-roi/手语联调任务.md) |
| 查看 12 段视频的测试记录 | [评测目录](https://github.com/yifa069-glitch/campus-bicycle-detection/tree/hand/eval/evaluation) · [Issue #1 结论](https://github.com/yifa069-glitch/campus-bicycle-detection/issues/1#issuecomment-7888474599) |

**演示建议沿用 Holistic。** 在独立验收集的 60 个可见手次中，旧版正确定位 32 次，两种增强版分别为 10 次。间隔版较逐帧版节省 1.93% 的总时间，未达到 10% 目标。样本没有词义标注，不能据此判断识词准确率。

## 在 Windows 上运行联调版

使用 64 位 Python 3.11，完整下载本分支，在仓库根目录双击 [启动程序.bat](启动程序.bat)。首次启动会创建两个独立环境并安装依赖。离线发行包不包含本分支的增强识词流程。

| 功能 | 本地文件 | 缺失时的行为 |
| --- | --- | --- |
| 图片、摄像头、独立识手与带框视频导出 | `sign_lang/weights/hand.onnx` | 默认检测器首次推理时加载，缺失可能报错 |
| 视频识词基础文件 | `keyword/outputs/keyword_model.pt` 和 `keyword/outputs/models/holistic_landmarker.task` | 无法启用完整识词 |
| 视频识词增强文件 | `keyword/outputs/models/` 下的 `hand.onnx`、`hand_landmarker.task`、`pose_landmarker_lite.task` | auto 缺文件回退到 Holistic，强制 roi 则报错 |

两条路径分别读取同名 ONNX。只配置识词目录不会为图片或摄像头配置权重。仅使用获授权的本地文件，参见[权重清单](docs/detection/权重清单.txt)。不要提交真人视频、私有权重或带个人路径的日志。

## 启用视频关键词识别

在界面选择本地 `keyword_model.pt` 后导入 MP4。默认 auto 在增强文件齐全时使用 ROI。若要复现旧版识词，关闭现有窗口并在仓库根目录运行以下 PowerShell 命令。

~~~powershell
$env:HAND_MODE = "base"
.\启动程序.bat
~~~

要检查增强链路，可把授权视频拖到 [联调识词.bat](联调识词.bat)。脚本强制使用 ROI，默认每 3 帧检测，丢失时提前重检。可通过 [check_pipeline.py](keyword/check_pipeline.py) 的 `--stride 1` 切换为逐帧。实际后端以 `pipeline.backend` 为准。

识词进程对整段视频评分。增强模式先检测手框，裁剪后提点并映射回原图，再与人体腕点配对。双肩和双手同时有效的帧才参与当前模型的有效步统计。若 `valid_steps` 为零，后端返回空候选和警告。单手近景不适合验证双手识词。

模型从 32 个购物相关词中选出分数达到 0.50 的候选词，按分数从高到低显示。例如“买”和“超市”同时出现，表示模型在整段视频中预测到了这两个词。排列顺序与动作时间无关，百分比是模型分数。当前模型会多报和漏报，适合研究演示，整句翻译仍有待实现。

## 仓库导航

| 位置 | 内容 |
| --- | --- |
| [sign_lang/](sign_lang/) | 界面、图片与摄像头识手、视频播放和导出、测试图片 |
| [keyword/](keyword/) | 视频识词入口、特征处理、分类器和推理配置 |
| [archive/bicycle/](archive/bicycle/) | 早期校园自行车项目、分工记录、测试图片与结果 |
| [archive/](archive/) | 旧版程序包和早期项目归档 |
| [docs/](docs/README.md) | 检测验收、首轮联调、评测数据和已知问题 |
| [使用与测试](sign_lang/README.md) | 界面测试和视频导出 |
