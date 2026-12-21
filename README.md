# 手语识别评测资料

**先看 [评测索引](evaluation/README.md)** · [下载 C 组评测包](https://github.com/yifa069-glitch/campus-bicycle-detection/raw/hand/eval/evaluation/C组评测_12段三模式.zip) · [联调源码](https://github.com/yifa069-glitch/campus-bicycle-detection/tree/feature/hand-roi)

本分支保存评测资料。复现本轮实验请使用 [f08e319](https://github.com/yifa069-glitch/campus-bicycle-detection/tree/f08e319ddcd14108ce5598709393bf541b43114a) 的代码和本地授权模型。

## 查看结果

- [评测结论与最差三例](evaluation/C组评测/评测结论与最差三例.md) 汇总 12 段样本中调参集和验收集的表现。
- [逐帧配对明细](evaluation/records/逐帧配对明细.csv) 可按样本和帧号核对手部候选在配对环节的保留情况。
- [本地复现说明](evaluation/C组评测/复现说明.md) 列出环境、运行顺序和目视判定规则。

请从 [main](https://github.com/yifa069-glitch/campus-bicycle-detection/tree/main) 获取原版程序。不要将样本原片、缓存和模型提交到公开仓库。
