# U08 导航评测

每一步导航中，U08 的两个采样副本各运行 Loop6004（含 E8 STOP 适配器）和作者的 TSSM9501 策略。每个副本先在对齐的合法动作上融合两种策略，再对两个副本的动作概率取均值，选出的动作推进同一条物理轨迹。每个模型流独立维护导航和世界模型状态。两副本的随机种子为 `s` 和 `37591+s`，想象步数为 5，历史检索上限为 10。[融合实现](outputs/memoir-world-sampling-20261203/mc.py) · [冻结方法与权重 SHA](outputs/memoir-spl-budget-20261204/full/access/SR2-20261204-U08/method.json) · [结果汇总](../../results/20261205-u08-evaluation/README.md)

## 校验发布的源码

从 Memoir 仓库根目录开始。以下命令检查所有导入文件的字节，并核对冻结方法、权重身份、测速协议和 Memoir 运行时提交。代码和固定配置逐文件来自实验记录提交 `f9716a9001c3cf1c4f7d7fabe85420075797c1b0`，子目录保留了评测脚本需要的相对路径。[实验记录提交](https://github.com/BabyDrangoner/duet-vln/commit/f9716a9001c3cf1c4f7d7fabe85420075797c1b0)

```sh
cd experiments/u08
shasum -a 256 -c SHA256SUMS
python3 repro/memoir-u08/verify.py
```

评测会检查运行时的 Git HEAD。可以在独立目录用 Memoir 的基础分支和随附的两个源码提交重建该版本。以下命令从 `experiments/u08` 开始，最后一行应输出 `b2010464ace2b14bb57539f1bdf4488971ae4c54`。

```sh
bundle="$PWD/repro/memoir-u08/runtime.bundle"
runtime_dir=$(mktemp -d)
git clone --no-checkout --single-branch --branch codex/loop-pretrain-colab-20261127 \
  https://github.com/BabyDrangoner/Memoir.git "$runtime_dir/Memoir"
git -C "$runtime_dir/Memoir" bundle verify "$bundle"
git -C "$runtime_dir/Memoir" fetch "$bundle" HEAD
git -C "$runtime_dir/Memoir" checkout --detach FETCH_HEAD
git -C "$runtime_dir/Memoir" rev-parse HEAD
```

## 在 4060 WSL 上复现 val_seen

原实验使用 Python 3.11.16、PyTorch 2.5.1+cu121、NumPy 1.26.4、Transformers 4.44.2 和 MatterSim。冻结加载器使用训练目录 `/home/xxl/memoir-full-20261119/experiments/memoir-loop-author-ir2r-20261129`。其中的 `activate.sh` 设置环境和 `MEMOIR_DATASETS`，`Memoir/` 是上面的运行时检出，并包含离线 BERT 配置。WSL 资产归档还提供以下文件。[环境与辅助源码指纹](repro/memoir-u08/runtime.json) · [模型与资产加载代码](outputs/memoir-dual-world-pilot-20261203/runner/run.py)

| 资产 | 冻结加载位置 |
|---|---|
| Loop 初始化和训练身份 | 训练目录下的 `initial/full-model.pt` 和 `run/ir2r-b2/identity.json` |
| Loop 第 6,004 步快照 | `run/ir2r-b2/checkpoints/snapshots/step-000000006004-f52cc307ea744e48a75d4d84a1fc1946/` 内的 state、head、manifest、COMMITTED |
| 作者 IR2R 权重 | `/home/xxl/projects/memoir-smoke-20261022/datasets/R2R/outputs/ir2r_result/ckpts/best_val_unseen` |
| E8 STOP 适配器 | `/home/xxl/runs/memoir-loop-stop-20261203/fit/adapter.pt` |
| R2R 数据 | `$MEMOIR_DATASETS/R2R/` 下的标注、tour、连通图和 CLIP 视图特征 |

在新检出的 `experiments/u08` 目录中执行以下命令。队列以 batch 4 依次评测 seed 0、1、2，每个 seed 均覆盖 53 个场景、159 个 tour 和 1,011 条指令。原始轨迹与日志写到本次检出的 `outputs/memoir-u08-seen-b4-20261205/`。[val_seen 固定配置及数据 SHA](configs/memoir_u08_b4_val_seen_20261205.json) · [评测器](scripts/memoir_u08/seen_4060/evaluate.py)

```sh
mkdir -p outputs/memoir-loop-stop-20261203/fit
ln -s /home/xxl/runs/memoir-loop-stop-20261203/fit/adapter.pt \
  outputs/memoir-loop-stop-20261203/fit/adapter.pt
U08_RUNS="$PWD/outputs" bash scripts/memoir_u08/seen_4060/run.sh \
  configs/memoir_u08_b4_val_seen_20261205.json
```

复算三个 seed 的指令和 tour 指标时，先加载同一份 WSL 环境，再运行以下命令。

```sh
source /home/xxl/memoir-full-20261119/experiments/memoir-loop-author-ir2r-20261129/activate.sh
python scripts/memoir_u08/seen_4060/audit.py \
  --run-root "$PWD/outputs/memoir-u08-seen-b4-20261205" \
  --assets "$MEMOIR_DATASETS/R2R" --config configs/memoir_u08_b4_val_seen_20261205.json \
  --output "$PWD/outputs/memoir-u08-seen-b4-20261205/audit"
```

## 从保存的轨迹复算 val_unseen

以下命令读取已有 4060 归档，比较 batch 2、8 的全量 seed 0 轨迹，并复算同一 198 条指令上的 batch 对照。需要 NumPy、NetworkX、原始轨迹和 R2R 数据。实验协议保留当时的全量评测和小样本测速设置。正式验证的访问登记仍由原研究账本管理。[batch 2 三 seed 协议](outputs/memoir-u08-matrix-20261204/protocol.json) · [幂次测速协议](outputs/memoir-u08-speed-r3-20261205/protocol.json) · [配对指标复算协议](results/memoir/20261205-u08-batch-quality/protocol.json)

```sh
python scripts/analyze_memoir_u08_batch_quality.py \
  --outputs /home/xxl/runs --r2r "$MEMOIR_DATASETS/R2R" \
  --output /tmp/u08-batch-quality.json
```
