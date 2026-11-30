# 第一层 Q、K、V 训练更新实验

结论见 [RESULTS.md](RESULTS.md)。主要数据是 [branches.csv](branches.csv)，每行对应一个模型、一种更新组合和完整的 128 步阅读训练。预测目标 gain 表示每百道起点已会的旧题，相对同起点全隔断在训练期间平均多答对几道。准确率与真实世界知识的存储量是不同指标。

## 从原始结果重新计算

在仓库根目录、已安装本地实验所用 PyTorch、SciPy 和 tokenizers 的环境下执行。下面命令仅重新汇总已经完成的训练。绘图需要 Matplotlib。

```sh
cd work/m46-context/qkv-factorial
python analyze.py score
python ../../../fit/prereg.py score --pred predictions.jsonl --results results.jsonl
python audit.py
python subgroups.py
python uncertainty.py
python replays.py
python -c 'import norm_probe_v3 as n; n.summarize()'
python figure.py
python report.py
```

## 训练与冻结顺序

使用仓库已有的人物学习检查点、文章位置表和 FineWeb-Edu 分词文件。文件路径与指纹记在 [data-manifest.csv](data-manifest.csv) 和 [provenance.json](provenance.json)。本目录和底层依赖位于仓库的本地 work 目录，克隆公开仓库不会自动得到这些检查点和逐题数据。

运行顺序依次为 `run.py dev`、`analyze.py prepare`、`run_v2.py test`、`analyze.py score`、`norm_probe_v3.py`。现有运行会按已完成的文件跳过。事前方案、实现及预测的哈希在上一级 [FREEZE.md](../FREEZE.md)，预测始终使用开发组估计的系数。诊断回放先核查概率舍入，再单列完整轨迹偏差后使用 v3；最初的诊断代码、未通过的精度检查和修正后的试跑记录保留在本地。所有输出未经外部发布。

## 如何看数据

- [condition-means.csv](condition-means.csv) 和 [paired-tests.csv](paired-tests.csv) 给出相同模型和文章上的平均增益、各部件对比和可加性区间。early 和 late 是两个半程的平均增益，end 是最后一次测试的增益，web 是最终网页验证损失的差。
- [predictions.jsonl](predictions.jsonl) 记录验证前的 160 个预测。[prospective-scores.csv](prospective-scores.csv) 包含所有候选公式，另有[按种子重抽样的不确定性估计](seed-bootstrap.csv)。
- [single-step-effects.csv](single-step-effects.csv) 的每行是一次临时改变后立刻考试，gain_bits 为正确答案负 log2 概率的平均下降量，正数表示答案更受模型支持。每个种子含四个状态，每状态含九个配对干预。
- [fact-subgroups.csv](fact-subgroups.csv) 根据起点答对题的置信度四等分；confidence-1 为更有把握，confidence-4 为最没把握。same-facts-both-widths 只保留同种子的宽 256 与 384 起初都会的题。[time-curves.csv](time-curves.csv) 保留全部 17 个时点。


历史回放偏差的处理见 [REPLAY.md](REPLAY.md)。[逐条对照](historical-replays.csv) 和 [替换历史对照的敏感性检验](historical-sensitivity.csv) 单独报告。

四宽度补充轮运行 `width_test.py`，先冻结逐条预测再训练。运行 `width_confidence.py` 可重算共同题目的提升空间和置信度匹配检查。[补充轮方案](WIDTH-PLAN.md) · [前瞻评分](matched-widths/score2.txt)
