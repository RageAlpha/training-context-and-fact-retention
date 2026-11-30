# M46 · 训练时的前文与旧知识保留

模型读新文章时，能看到哪一段前文，会影响它记住已经学会的事实吗？本仓库发布 M46 的配对训练实验、事前方案、评分代码和结果表。每对分支共享模型起点和训练文本，统计单位是模型种子。

## 从哪里读起

- [研究进展](work/m46-context/STATUS.md)串起各阶段的结论。[评分记录](work/m46-context/SCORES.md)列出预测表现和适用范围。
- [第一层 V 的干预实验](work/m46-context/boundary-v-momentum/direction/v-recovery/RESULTS.md)比较隔断、连读和只替换第一层 V 更新三个条件。
- [前文内容与位置实验](work/m46-context/boundary-v-momentum/direction/prefix-content-position/RESULTS.md)将同一段文字放在两个读取位置。两个独立的八模型批次中，放近后每百道原先会做的旧题平均多答对 0.258 和 0.178 道；固定位置后，内容来源的差异在两批中的置信区间都跨过零。[逐模型数据](work/m46-context/boundary-v-momentum/direction/prefix-content-position/paired.csv) · [事前方案](work/m46-context/boundary-v-momentum/direction/prefix-content-position/PLAN.md)

## 用 CPU 复算前文内容与位置实验

从仓库根目录执行以下命令。需要 Python 3、NumPy 和 SciPy。压缩包收录原评分脚本实际读取的 112 条记录，包括 64 条交叉训练、16 条隔断基线和 32 条历史对照。解压目标是项目内实验子目录，请在新检出的副本中运行。

```bash
python3 -m pip install -r requirements.txt
python3 -m zipfile -e data/prefix-content-position-inputs.zip .
python3 work/m46-context/boundary-v-momentum/direction/prefix-content-position/score_cross.py
```

脚本检查起点、批次哈希、测点与原位回放偏差，并重建该实验的 `paired.csv`、`summary.csv` 和 `RESULTS.md`。可直接对照[汇总表](work/m46-context/boundary-v-momentum/direction/prefix-content-position/summary.csv)中的均值及置信区间。

## 训练与数据

M46 源码位于 [work/m46-context](work/m46-context/)。各实验目录保留相互引用时使用的相对位置。较早阶段附方案、汇总表和分析代码。重新训练时需要 CUDA、FineWeb-Edu 指定分片，以及该阶段依赖的前序模型和训练输出。其他阶段的逐步探针、权重和运行日志留在原工作目录。

以下命令准备公共训练数据并运行最初的配对试验。请在 Linux 环境的独立检出中执行，使用支持符号链接的文件系统。下载和重新训练需要联网与额外磁盘空间。

```bash
python3 -m pip install -r requirements-train.txt
sh families/llm/testbed-facts-v1/data/download.sh
python3 -I families/llm/testbed-facts-v1/tools/prep_vocab.py 1024
python3 work/m46-context/build_engine.py
python3 work/m46-context/run_pilot.py
python3 work/m46-context/run_pilot.py --followup
python3 work/m46-context/run_pilot.py --holdout
python3 work/m46-context/analyze.py
```

先导试验的设置见[原始协议](work/m46-context/protocol.txt)。后续实验各有事前方案与输入条件。已完成实验的数值可从各目录的数据表查阅。

## 来源与记录

训练框架和部分分析工具取自 [Training Law Finder](https://github.com/vukrosic/training-law-finder/tree/4e2dae88df4cab6069862c63e833692d1eaee3c9)。上游版权声明见 [LICENSE](LICENSE)。数据来源、下载版本与校验值记录在[下载脚本](families/llm/testbed-facts-v1/data/download.sh)中。

[冻结记录](work/m46-context/FREEZE.md)保留实验时登记的原始摘要。发布时将记录中的本机仓库目录转为相对路径，因此有四份冻结预测文件的字节摘要发生变化。下表给出发布文件的 SHA-256，变动字段为拟合文件路径，预测值和记录时间均保留。

| 预测文件（相对于研究目录） | 发布文件 SHA-256 |
|---|---|
| `fresh-layer-reading/predictions.jsonl` | `48cbcc5097f1eb72f29adc95220903d9f0cae87b9b9771a92b30b431d1366e68` |
| `prospective-320-first8/predictions.jsonl` | `1860735da44416e1db4ccc9435894156f4beb9f6fae6d5807c1e611853f4c7cb` |
| `prospective-320-four-conditions/predictions.jsonl` | `aa6c734cc362c43c60d9521c26f0fade46f6d156a61802a59cf56361baaf1bf4` |
| `width320-article-swap/predictions.jsonl` | `b230f3e190282ad0ba0e80ffe4a6a8085bb5d7748db98f4e52263cc847cf7641` |
