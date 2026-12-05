# Memoir 实验结果

## 世界模型导航结果对比（Table II）

![IR2R Table II：U08 与历史模型的六项导航指标，按 val_seen 和 val_unseen 分列](20261130-table-ii-multiseed/table-ii.png)

U08 在 val_seen 沿用历史模型的 **batch 4**，三个推理 seed 的 SR 为 **73.69 ± 0.20%**，SPL 为 **68.46 ± 0.18%**。val_unseen 的 **batch 2** 三种子结果为 **78.29 ± 0.33% SR、73.92 ± 0.26% SPL**。表中单列 **batch 8 的 seed 0**，方便查阅 4060 上最快设置的成绩。每个 seed 覆盖 val_seen 的 1,011 条指令或 val_unseen 的 2,349 条指令。[模型与完整评测报告](20261205-u08-evaluation/README.md) · [U08 代码和冻结配置](../experiments/u08/README.md)

在 RTX 4060 Laptop 上，batch 8 在 198 条指令的六档测速中吞吐最高。它在全量 val_unseen 上耗时 **45.69 分钟**，比同机 batch 2 快 **1.74 倍**。固定 seed 0 后，batch 8 成功 1,830 条，batch 2 成功 1,843 条，SR 和 SPL 分别相差 −0.55 和 −0.49 个百分点。[测速明细](20261205-u08-4060-throughput/README.md) · [同 seed 逐指令对照](20261205-u08-batch-quality/README.md)

历史七个模型均使用 batch 4，表中给出 seed 0、1、2 的均值和样本标准差。作者 Memoir 行沿用论文的三次运行汇总。各列粗体仅比较该划分上 batch 4、三个 seed 的实验均值。

两行 2×512 Mamba-2 共用第 1,000 步预训练检查点。纯预训练行搭配作者发布的 IR2R 策略，检索上限为 10。后训练行采用第 15,001 步的 IR2R 策略，检索上限为 20。[2×512 纯预训练评测报告](20261129-author-policy-pretrain-2x512/README.md)

两行 4×768 Mamba-2 共用第 5,000 步纯预训练权重，评测均使用 H=5、P=10。纯预训练行搭配作者的 IR2R 导航策略和编码器，后训练行使用第 10,103 步的导航模型。[4×768 纯预训练评测报告](20261129-author-policy-pretrain-4x768/README.md)

[原尺寸 PNG](20261130-table-ii-multiseed/table-ii.png) · [矢量 PDF](20261130-table-ii-multiseed/table-ii.pdf) · [Markdown 表格](20261130-table-ii-multiseed/table-ii.md) · [逐 seed 全部指标](20261130-table-ii-multiseed/per-seed.tsv) · [历史七组模型的终端监控日志](20261130-table-ii-multiseed/monitor.log) · [历史 seed 0 表](20261124-world-model-comparison/table-ii.md)

## STOP 决策与最终停点

在 Loop 第 6,004 步底座上，只训练 12,385 个 STOP 残差参数。下表使用同一组 2,349 条 IR2R val_unseen 指令，seed 0、H=5、P=10、batch 2。第 8 轮相对底座救回 44 条、损失 34 条。续训至第 16 轮后，成功总数持平，SPL 再提高 0.49 个百分点。底座曾按这一验证集的 SR 选出。

| 模型 | 曾进入 3 米 | 最终停在 3 米内 | SR（%） | SPL（%） |
|---|---:|---:|---:|---:|
| Loop 第 6,004 步 | 2,011 | 1,821 | 77.52 | 72.20 |
| 加 STOP 模块，第 8 轮 | 1,999 | 1,831 | 77.95 | 73.37 |
| 加 STOP 模块，第 16 轮 | 1,997 | 1,831 | 77.95 | 73.86 |

- **STOP 模块与失败案例**。含两轮训练记录、逐指令配对，以及 20 条失去入圈机会的案例复核。[第 8 轮](20261203-loop-stop-fulltrain/) · [第 16 轮](20261203-loop-stop-epoch16/) · [失败案例回放](20261203-loop-stop-diagnosis/)
- **到达目标与停止的区别**。20 个检查点记录了曾经进入 3 米及最终成功的数量；策略与世界模型互换实验在 2,889 条训练侧指令上运行。[检查点曲线与 PDF](20261130-loop-goal-radius/) · [四组权重互换](20261130-loop-policy-wm-2x2/)
- **动作与终点选择**。单世界模型分别改变 STOP 与 MOVE、或固定 STOP 只改变 MOVE。双模型另列，报告额外探查的行走成本与 SPL。[联合决策](20261203-loop-sr2/) · [固定 STOP 的 MOVE 对照](20261203-loop-sr2-moveonly/) · [训练侧终点诊断](20261203-stop-endpoint-diagnostics/) · [单、双模型全量对照](20261204-stop-navigation-extensions/)
- **原 Memoir 的早期 STOP 实验**。包含校准失败的候选、实际运行的完整验证和原模型 522 条失败任务的停止行为。[M1–M5](20261104-stop-decisions-m1-m5/) · [STOP-only 监督对照](20261106-08-stop-only-calibration/) · [原模型失败诊断](20261111-stop-failure-diagnostics/)

## Colab T4 上的评测速度与 val_unseen 成绩

作者第 9,501 步检查点在 76 条固定训练指令上将 batch 从 2 调到 8，完整导航耗时从 64.43 秒降至 46.25 秒。用 batch 8 跑完全部 2,349 条 val_unseen 指令耗时 16 分 19 秒，SR 为 77.48%，SPL 为 73.02%。[分档测速、导航结果与复核](20261204-colab-batch-throughput/README.md) · [复现代码](../experiments/colab-batch-throughput-20261204/code/README.md)

## Loop 预训练第 3,000 步导航评估

在作者 IR2R 导航策略下，val_seen 的 SR / SPL 为 72.90% / 66.69%，val_unseen 为 77.74% / 73.20%。固定 seed 0 后，复测的 2,349 条 val_unseen 轨迹与首次评估逐条一致。[评估报告与指标复算](20261129-loop-best3000-validation/README.md)

## 混合世界模型预训练第 5,000 步

3 层 Mamba-2 和 1 层因果自注意力，隐藏宽度为 768。在 Colab T4 上固定权重和随机种子，沿专家轨迹比较 1、3、5 步的视点 Top-1、MRR 和剩余距离误差。对照模型为作者发布的 IR2R Transformer 和 IR2R 后训练第 1,245 步的纯 Mamba-2。

| 评测划分 | 场景数 | 指令数 | 共同预测起点 | 混合模型一步 Top-1 | 三步 Top-1 | 五步 Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| [val_seen](20261122-hybrid-pretrain-5000/val_seen/README.md) | 53 | 1,011 | 1,089 | 69.97% | 35.90% | 60.42% |
| [val_unseen](20261122-hybrid-pretrain-5000/val_unseen/README.md) | 11 | 2,349 | 2,292 | 61.69% | 26.18% | 42.71% |

表中三个步长使用同一批仍有五步可走的起点。在这些起点上，混合模型的三步命中率在已见场景比作者高 4.96 个百分点，在未见场景低 1.48 个百分点。两份报告也给出各预测步长全部有效起点的结果、按场景配对的区间以及三种模型的原始指标摘要。
