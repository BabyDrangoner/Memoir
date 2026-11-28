# Memoir 实验结果

## Loop 预训练第 3,000 步导航评估

在作者 IR2R 导航策略下，val_seen 的 SR / SPL 为 72.90% / 66.69%，val_unseen 为 77.74% / 73.20%。固定 seed 0 后，复测的 2,349 条 val_unseen 轨迹与首次评估逐条一致。[评估报告与指标复算](20261129-loop-best3000-validation/README.md)

## 世界模型导航结果对比（Table II）

![Memoir 世界模型在 Val Seen 和 Val Unseen 上的导航结果对比](20261124-world-model-comparison/table-ii.png)

两行 2×512 Mamba-2 共用第 1,000 步预训练检查点。纯预训练行搭配作者发布的 IR2R 策略，检索上限为 10。后训练行采用第 15,001 步的 IR2R 策略，检索上限为 20。粗体标出七组实验中各列按未舍入数值比较的最优结果。[2×512 纯预训练评测报告](20261129-author-policy-pretrain-2x512/README.md)

两行 4×768 Mamba-2 共用第 5,000 步纯预训练权重，评测均使用 H=5、P=10。纯预训练行搭配作者的 IR2R 导航策略和编码器，后训练行使用第 10,103 步的导航模型。[4×768 纯预训练评测报告](20261129-author-policy-pretrain-4x768/README.md)

[原尺寸 PNG（3054 × 1623）](20261124-world-model-comparison/table-ii.png) · [矢量 PDF](20261124-world-model-comparison/table-ii.pdf) · [Markdown 表格](20261124-world-model-comparison/table-ii.md)

## 混合世界模型预训练第 5,000 步

3 层 Mamba-2 和 1 层因果自注意力，隐藏宽度为 768。在 Colab T4 上固定权重和随机种子，沿专家轨迹比较 1、3、5 步的视点 Top-1、MRR 和剩余距离误差。对照模型为作者发布的 IR2R Transformer 和 IR2R 后训练第 1,245 步的纯 Mamba-2。

| 评测划分 | 场景数 | 指令数 | 共同预测起点 | 混合模型一步 Top-1 | 三步 Top-1 | 五步 Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| [val_seen](20261122-hybrid-pretrain-5000/val_seen/README.md) | 53 | 1,011 | 1,089 | 69.97% | 35.90% | 60.42% |
| [val_unseen](20261122-hybrid-pretrain-5000/val_unseen/README.md) | 11 | 2,349 | 2,292 | 61.69% | 26.18% | 42.71% |

表中三个步长使用同一批仍有五步可走的起点。在这些起点上，混合模型的三步命中率在已见场景比作者高 4.96 个百分点，在未见场景低 1.48 个百分点。两份报告也给出各预测步长全部有效起点的结果、按场景配对的区间以及三种模型的原始指标摘要。
