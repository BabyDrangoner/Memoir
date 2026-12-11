# ScaleVLN-H14 跨指令记忆的 t-nDTW 复算

对 batch 4、seed 0、1、2 的六份完整预测分别离线评分。下表给出每个划分的三 seed 均值。三个 seed 的运行调度顺序不同，同一划分的预测文件 SHA-256 相同，三个指标的样本标准差均为 0。[逐 seed 复算数值与轨迹 SHA-256](tour-rescore-three-seeds.json) · [各次运行的指标与执行顺序 SHA-256](metrics.json)

| 划分 | 每个 seed 的指令数 | tour 数 | 单指令 nDTW | 旧版 t-nDTW（每段首视点） | Table II 修正后 t-nDTW（全部实走视点） | 差值（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| val_seen | 1,011 | 159 | 80.69 | 61.22 | 68.11 | +6.89 |
| val_unseen | 2,349 | 33 | 82.94 | 36.44 | 69.46 | +33.03 |

Table II 的 H14 行采用全部实走视点。旧版 Memoir 评分代码每段只取首视点，当一次动作跨过多条边时会漏掉途中视点，甚至实际停点。上表两列使用相同的轨迹、参考路线、tour 内指令顺序和评分函数，均按各 tour 的指令数加权汇总。其他模型沿用原评分，比较 t-nDTW 排名需要对各模型使用相同的取点规则。[Table II](../20261130-table-ii-multiseed/table-ii.md) · [Memoir 评分函数](../../nav_src/envs/eval_utils.py)

在 val_unseen 上，一条指令平均记录 6.31 个实走视点，按段首取样后平均留下 2.63 个。2,349 条指令中有 2,030 条的最后一段首视点与实际停点不同。改变取样使同一批轨迹的得分相差 33.03 个百分点。

## 在 CPU 上复算

从仓库根目录运行。将 `H14_RUNS` 设为六个本地评测运行目录的父目录，将 `R2R` 设为含 `tours_iVLN.json`、`connectivity/` 和 `annotations/R2R_{val_seen,val_unseen}_enc.json` 的数据目录。复算需要从对应的运行归档读取 `predictions.json`。下例复算 val_unseen 的 seed 0。[评分脚本](../../experiments/h14-memory/rescore_tours.py)

```bash
python -m pip install 'numpy==1.26.4' 'dtw-python==1.5.3' networkx jsonlines h5py
python experiments/h14-memory/rescore_tours.py \
  --predictions "$H14_RUNS/H14MEM-T2-20261207-VU-B4-S0/predictions.json" \
  --r2r "$R2R" --split val_unseen
```

将目录末尾的 `S0` 改为 `S1` 或 `S2` 即可复算其余 seed。val_seen 的目录使用 `VS`，对应参数为 `--split val_seen`。脚本输出 JSON，可按划分、seed 和预测 SHA-256 与上方逐 seed 明细配对。
