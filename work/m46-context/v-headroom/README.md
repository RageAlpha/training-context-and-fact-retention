# 第一层 V 动量与模型宽度

[中文结论](SUMMARY.md) · [主实验](RESULTS.md) · [独立文章检验](second-stream/RESULTS.md) · [动量保留时间](momentum-lifetime/RESULTS.md)

在仓库根目录进入 `work/m46-context/v-headroom`。训练环境需有 PyTorch、CUDA、SciPy、NumPy、tokenizers，并能读取仓库已有的人物题检查点与两套 FineWeb-Edu 分词数据。图形另用 matplotlib。主实验在 RTX A5000 上运行。原始结果包含每题在 17 个测量时点的对错、正确答案损失和带符号的答案分差。

|顺序|实现|输入或作用|
|---|---|---|
|1|experiment_v2.py|校准四对既有模型，冻结剂量，再在十二对新模型上执行同一方案|
|2|predict.py|用已冻结的剂量与校准数据形成数值预测；正式运行时在剂量冻结后立即执行，在生成新分支结果前保存|
|3|analysis_results.py、component_gap.py|用逐种子配对差计算主指标、等效区间、分差来源及各更新的时间曲线|
|4|paired_stream.py|用第一套文章的隔断数据赋予相同旧题相同权重，冻结后更换文章进行验证|
|5|lifetime.py|控制每步新增的 V 动量差可以直接保留几步，比较 1 步、8 步、自然衰减|
|6|third.py|在第二套网页未达到隔断配平门槛后，先冻结双校准的权重，再使用第三套文档一次验证|
|7|plot.py、verify.py|从结果表绘图、验证时间戳与数据流、检查复习前后优化器和随机状态相同|

所有正式分组和变更均在本地 [FREEZE.md](../FREEZE.md) 登记。首次启动 experiment.py 在插入只读分差记录器时发生导入错误，当时没有产生任何训练数据。experiment_v2.py 修正读取原评估函数命名空间的方式，统计方案未改变。主实验冻结与验证使用本地文件，不代表外部公开预注册。每个种子下 v、weight 和 momentum 分别表示联合替换、只替换 V 当步权重、只替换 V 动量。不同阶段的条件共享检查点，统计单位是模型种子，不能把所有分支看成独立重复。

[主方案](PLAN.md) · [按题配平方案](PAIR-PLAN.md) · [保留时间方案](LIFETIME-PLAN.md) · [检查点和数据哈希](manifest.csv)

[最终盲测方案](THIRD-PLAN.md) · [最终配平检验](third-stream/RESULTS.md)
