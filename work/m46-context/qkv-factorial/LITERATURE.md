# 相近工作与本轮检验的边界

2026-11-29 查阅。检索组合包括 factual knowledge retention during continued pretraining、continual learning query key value projections forgetting、attention projections context boundaries old factual recall，以及检索到论文的相关研究。以下是与解释本实验最有关的原始论文。

| 相关工作 | 已研究的问题 | 与本实验的关系 |
|---|---|---|
| [Chang 等，NeurIPS 2024](https://proceedings.nips.cc/paper_files/paper/2024/hash/6fdf57c71bc1f1ee29014b8dc52e723f-Abstract-Conference.html) | 预训练中事实学习与遗忘，包括重复与批量大小的影响 | 本实验沿用先学事实再测保留的思路，固定后续数据和批量 |
| [Continual Memorization of Factoids in Large Language Models](https://arxiv.org/abs/2411.07175) | 顺序训练中事实遗忘；混合通用数据的保护作用与较早、较分散的层表征相关 | 较早层与事实保留相关已有先例。这里比较一次文章内截断对同一层三个更新块的累计影响 |
| [Continual Learning with Query-Only Attention](https://arxiv.org/abs/2510.00365) | 仅查询的注意力架构在其持续学习任务中的可塑性和遗忘 | 该方法改变模型架构。本轮保留完整 Q、K、V 的计算，单独改变训练时哪些块采用可回看候选更新 |
| [Kayyam 等，ICML 2026](https://proceedings.mlr.press/v306/kayyam26a.html) | 共享 Q/K/V 投影的结构设计及其性能、缓存开销 | 逐个研究 Q/K/V 已有系统性先例，本实验的自变量是同一模型内部每步更新的来源 |
| [Yu 等，EMNLP 2023](https://aclanthology.org/2023.emnlp-main.615/) | 推理时调节注意力头的值向量可改变上下文答案和记忆答案之间的选择 | 正确率受读出方式影响，本实验测行为保留，并同时检查正确答案的概率变化 |
| [Zhu 等，How to Teach Large Multimodal Models New Skills](https://yaoyaoliu.csl.illinois.edu/cdn/papers/publications/zhu2026teach.pdf) | 多模态任务上限制哪些投影可微调并测学习和遗忘 | 本轮各参数仍学习，在等参数量的第一层 Q/K/V 行块之间比较训练更新来源 |
| [Towards Understanding Continual Factual Knowledge Acquisition](https://arxiv.org/abs/2605.10640) | 分析持续事实学习动力学并研究数据回放 | 有关参数和知识保留的理论是重要相邻工作。这里检验等量连续网页阅读期间的一项可控干预 |

这些论文没有直接给出本轮同一文章中点、同一优化器状态下按第一层 Q/K/V 交换候选更新后，旧题能多保留几道的数值预测。检索范围有限；这一差别不能单独建立首创性或会议录用前景。

补充轮按模型宽度再次检索。Lu 等在 EMNLP 2024 Findings 研究模型规模与事实记忆容量；另有工作用模型规模、微调数据量及预训练数据混合比例预测预训练损失的遗忘。这两项使“规模影响遗忘”本身不足以构成新意，尚未给出我们的第一层 V 更新来源和中点截断条件下每百题增益预测。[Lu 等](https://aclanthology.org/2024.findings-emnlp.658/) · [Scaling Laws for Forgetting during Finetuning with Pretraining Data Injection](https://openreview.net/pdf/7448f579e111bc24ee0f3bc7ca2349ce39fa691b.pdf)
