# 手语识别联调记录

[返回联调版](../README.md) · [原任务单](../手语联调任务.md) · [评测目录](https://github.com/yifa069-glitch/campus-bicycle-detection/tree/hand/eval/evaluation)

| 阶段 | 证据 | 结论 |
| --- | --- | --- |
| 单图检手 | [框和置信度](detection/验收结果.json) · [双手](detection/shot_双手.png) · [边缘](detection/shot_边缘.png) · [无手](detection/shot_无手.png) | 分别检测到 2、1、0 只手，仅验证静态检测 |
| 模型核对 | [手部权重](detection/权重清单.txt) · [MediaPipe 清单](detection/模型清单.txt) | 清单为当时的来源记录，手部权重许可仍待确认 |
| 首轮联调 | [两段视频](hand-roi-2026-12-18.md) · [修复 #3](https://github.com/yifa069-glitch/campus-bicycle-detection/pull/3) | 修复零有效步仍输出候选的问题 |
| 分场景评测 | [12 片结果](https://github.com/yifa069-glitch/campus-bicycle-detection/blob/hand/eval/evaluation/C组评测/评测结论与最差三例.md) · [诊断明细](https://github.com/yifa069-glitch/campus-bicycle-detection/tree/hand/eval/evaluation/records) | 6 段单手片中有 261 帧取得手点候选，但未配对成功 |

## 待验证项

- 对单手近景和旁人干扰，区分姿态缺失、主体选择和腕距限制。尚未确定每次拒绝的原因。
- [界面与回放 #2](https://github.com/yifa069-glitch/campus-bicycle-detection/pull/2) 等待修正模型目录与缓存异常处理。缓存缺失时，回放框可能来自另一套检测器。
- 补充带词义真值的双手视频和第二台 Windows 电脑的复测记录。现有单机定位率不能替代跨设备测试或关键词 F1。
