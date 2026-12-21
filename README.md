# 超市手语关键词识别

在 Windows 上给图片、视频和摄像头画面中的手画框。加载本地识词模型后，程序还能分析购物手语视频，在窗口上方列出整段视频的候选词和分数。

**[下载 Windows x64 离线版](https://github.com/yifa069-glitch/campus-bicycle-detection/releases/download/handsign-v1.0.0/HandSign-Windows-x64.zip)** · [版本说明与校验值](https://github.com/yifa069-glitch/campus-bicycle-detection/releases/tag/handsign-v1.0.0) · [源码运行与测试](sign_lang/README.md)

## 版本与评测

| 需要做什么 | 入口 |
| --- | --- |
| 下载 Windows 演示版或查看原版源码 | [离线版](https://github.com/yifa069-glitch/campus-bicycle-detection/releases/tag/handsign-v1.0.0) · [main](https://github.com/yifa069-glitch/campus-bicycle-detection/tree/main) |
| 联调 YOLO、MediaPipe 和 BiGRU | [feature/hand-roi](https://github.com/yifa069-glitch/campus-bicycle-detection/tree/feature/hand-roi) · [配置与验收](https://github.com/yifa069-glitch/campus-bicycle-detection/blob/feature/hand-roi/手语联调任务.md) |
| 查看 12 段视频的测试记录 | [评测目录](https://github.com/yifa069-glitch/campus-bicycle-detection/tree/hand/eval/evaluation) · [Issue #1 结论](https://github.com/yifa069-glitch/campus-bicycle-detection/issues/1#issuecomment-7888474599) |

**演示建议沿用 Holistic。** 在独立验收集的 60 个可见手次中，旧版正确定位 32 次，两种增强版分别为 10 次。间隔版较逐帧版节省 1.93% 的总时间，未达到 10% 目标。样本没有词义标注，不能据此判断识词准确率。

## 第一次运行

1. 在 64 位 Windows 电脑上完整解压 `HandSign-Windows-x64.zip`，进入 `HandSign`，双击 **启动程序.bat**。离线版自带 Python、运行依赖和手部检测组件，支持中文目录。
2. 点击 **打开图片**，选择 `sign_lang/images/双手.jpeg`，确认两只手各有一个框。换成 `无手.png`，旧框应消失。
3. 点击 **打开视频**，选择自己的手语 MP4。尽量让上半身和双手保持在画面内。
4. 点击 **打开摄像头** 查看实时手框。使用完毕，点击 **关闭摄像头** 释放设备。

## 启用视频关键词识别

**公开版默认提供手部检测，关键词识别需要另备模型。** 已有项目研究版的组员，点击 **选择模型**，从本机原来的 `HandSign/keyword/outputs/` 中选中 `keyword_model.pt`。程序会同时读取旁边的 `models/holistic_landmarker.task`。两个文件都留在本机。

也可以按以下结构将获授权的模型放在程序目录中，之后启动时会自动识别。

```text
keyword/outputs/
├── keyword_model.pt
└── models/
    └── holistic_landmarker.task
```

打开视频后，等上方显示候选词，再点 **重播视频** 对照手部动作。视频和模型都在本地处理。

## 如何看结果

| 输入 | 界面输出 | 可以保存的内容 |
| --- | --- | --- |
| 图片 | 手的位置和数量 | 当前结果图 |
| 本地视频 | 逐帧手框，加载模型后显示整段关键词和分数 | 当前画面，或用脚本导出带框 MP4 |
| 摄像头 | 实时手框和处理帧率 | 当前画面 |

模型从 32 个购物相关词中选出分数达到 0.50 的候选词，按分数从高到低显示。例如“买”和“超市”同时出现，表示模型在整段视频中预测到了这两个词。排列顺序与动作时间无关，百分比是模型分数。当前模型会多报和漏报，适合研究演示，整句翻译仍有待实现。

## 程序如何工作

同一段原视频进入两个独立进程。界面用 MediaPipe Hands 定位每只手的 21 个关键点，按坐标范围画框。识词进程用 Holistic 提取全身关键点，选取 33 个身体点和双手共 42 个点，按肩宽归一化，整理成 120 帧的位置与速度特征，再交给双向 GRU 预测候选词。

## 仓库导航

| 位置 | 内容 |
| --- | --- |
| [sign_lang/](sign_lang/) | 界面、图片与摄像头识手、视频播放和导出、测试图片 |
| [keyword/](keyword/) | 视频识词入口、特征处理、分类器和推理配置 |
| [archive/bicycle/](archive/bicycle/) | 早期校园自行车项目、分工记录、测试图片与结果 |
| [archive/](archive/) | 旧版程序包和早期项目归档 |

手语增强实验的 PR 请提交至 `feature/hand-roi`。演示版从 [Releases](https://github.com/yifa069-glitch/campus-bicycle-detection/releases) 下载。数据集限研究使用，原始手语视频、训练样本、原句检索库和研究模型由组内保管。
