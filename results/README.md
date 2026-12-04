# Memoir 实验结果

## Colab T4 上的评测速度与 val_unseen 成绩

作者第 9,501 步检查点在 76 条固定训练指令上将 batch 从 2 调到 8，完整导航耗时从 64.43 秒降至 46.25 秒。用 batch 8 跑完全部 2,349 条 val_unseen 指令耗时 16 分 19 秒，SR 为 77.48%，SPL 为 73.02%。[分档测速、导航结果与复核](20261204-colab-batch-throughput/README.md) · [复现代码](../experiments/colab-batch-throughput-20261204/code/README.md)

## Loop 预训练第 3,000 步导航评估

在作者 IR2R 导航策略下，val_seen 的 SR / SPL 为 72.90% / 66.69%，val_unseen 为 77.74% / 73.20%。固定 seed 0 后，复测的 2,349 条 val_unseen 轨迹与首次评估逐条一致。[评估报告与指标复算](20261129-loop-best3000-validation/README.md)

## 世界模型导航结果对比（Table II）

![七个固定检查点在三个评测 seed 上的导航指标均值与样本标准差](20261130-table-ii-multiseed/table-ii.png)

七个模型在同一检查点上补跑了 seed 1 和 2，共 28 次完整评测。表中汇总 seed 0、1、2 的均值和样本标准差。每次覆盖 1,011 条 val_seen 指令和 2,349 条 val_unseen 指令。作者 Memoir 行沿用论文的三次运行汇总。

两行 2×512 Mamba-2 共用第 1,000 步预训练检查点。纯预训练行搭配作者发布的 IR2R 策略，检索上限为 10。后训练行采用第 15,001 步的 IR2R 策略，检索上限为 20。粗体标出七组实验中各列按未舍入数值比较的最优结果。[2×512 纯预训练评测报告](20261129-author-policy-pretrain-2x512/README.md)

两行 4×768 Mamba-2 共用第 5,000 步纯预训练权重，评测均使用 H=5、P=10。纯预训练行搭配作者的 IR2R 导航策略和编码器，后训练行使用第 10,103 步的导航模型。[4×768 纯预训练评测报告](20261129-author-policy-pretrain-4x768/README.md)

[原尺寸 PNG](20261130-table-ii-multiseed/table-ii.png) · [矢量 PDF](20261130-table-ii-multiseed/table-ii.pdf) · [Markdown 表格](20261130-table-ii-multiseed/table-ii.md) · [逐 seed 全部指标](20261130-table-ii-multiseed/per-seed.tsv) · [终端监控日志](20261130-table-ii-multiseed/monitor.log) · [历史 seed 0 表](20261124-world-model-comparison/table-ii.md)

## 混合世界模型预训练第 5,000 步

3 层 Mamba-2 和 1 层因果自注意力，隐藏宽度为 768。在 Colab T4 上固定权重和随机种子，沿专家轨迹比较 1、3、5 步的视点 Top-1、MRR 和剩余距离误差。对照模型为作者发布的 IR2R Transformer 和 IR2R 后训练第 1,245 步的纯 Mamba-2。

| 评测划分 | 场景数 | 指令数 | 共同预测起点 | 混合模型一步 Top-1 | 三步 Top-1 | 五步 Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| [val_seen](20261122-hybrid-pretrain-5000/val_seen/README.md) | 53 | 1,011 | 1,089 | 69.97% | 35.90% | 60.42% |
| [val_unseen](20261122-hybrid-pretrain-5000/val_unseen/README.md) | 11 | 2,349 | 2,292 | 61.69% | 26.18% | 42.71% |

表中三个步长使用同一批仍有五步可走的起点。在这些起点上，混合模型的三步命中率在已见场景比作者高 4.96 个百分点，在未见场景低 1.48 个百分点。两份报告也给出各预测步长全部有效起点的结果、按场景配对的区间以及三种模型的原始指标摘要。
