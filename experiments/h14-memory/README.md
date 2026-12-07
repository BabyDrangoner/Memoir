# 单 H14 跨指令全景记忆

默认配置 `--arm memory` 使用冻结的 ScaleVLN-H14 导航模型。机器人在同一 tour 内按视点保留实际获取的全景和已观测到的有向边。虚拟位置命中历史全景时，H14 用当前指令对该全景做一次前向。遇到新的视点或需要抵达最终停点时，机器人沿已知边实际移动，按实走距离评分。该配置使用公开 H14 权重即可运行。

| 配置 | 跨指令记忆 | 价值头 | val_unseen SR | val_unseen SPL |
|---|---|---|---:|---:|
| `memory`（默认） | 开 | 关 | 80.97% | 77.23% |
| `head` | 关 | 开 | 79.95% | 70.44% |
| `both` | 开 | 开 | 79.74% | 76.21% |

三组评测使用 batch 8、seed 0、33 条有序 tour、2,349 条指令。本次评测的源码、配置、权重身份及原始分数文件 SHA-256 见 [release.json](release.json)。当跨指令记忆关闭时，照片池按每条指令重新初始化。

## 准备运行环境

使用带 CUDA 和 MatterSim 的 Memoir IR2R 环境。已测版本为 Python 3.11、PyTorch 2.5.1+cu121、transformers 4.44.2、NumPy 1.26.4、h5py 3.16.0、NetworkX 3.6.1。环境还需具备本仓库 IR2R 加载器和评分器的依赖。入口按本仓库路径加载 Memoir 环境。

1. 从 [ScaleVLN 官方代码](https://github.com/wz0919/ScaleVLN/tree/3bdff0da2216066cade2e7923c4ad0b5c36d6592) 检出提交 `3bdff0da2216066cade2e7923c4ad0b5c36d6592`，将其中的 `VLN-DUET/map_nav_src/models` 用作 `--models`。
2. 从 [固定版本的 ScaleVLN 数据发布](https://huggingface.co/datasets/OpenGVLab/ScaleVLN/tree/8ef638db28d49184e23ad3edf8aa5281fd8db7e3) 解出 `r2r_trained_models.zip` 中的 `trained_models/finetune/duet_vit-h14_ft_best_val_unseen` 和 `features.zip` 中的 `features/clip_vit-h14_mp3d_original.hdf5`。传入这两个文件的路径，模型加载时会按 [原始配置](config-h14-alone.json) 校验 SHA-256。
3. `--datasets` 指向包含 `R2R/` 的数据父目录。其中需有 `R2R/connectivity/`、`R2R/tours_iVLN.json` 和 `R2R/annotations/R2R_{train,val_unseen}_enc.json` 中与评测面板对应的文件。

## 运行

从 Memoir 仓库根目录执行。以下四个环境变量分别指向上面准备的数据父目录、ScaleVLN 模型源码目录、H14 权重文件和 HDF5 全景特征文件。

```bash
python experiments/h14-memory/run.py \
  --datasets "$MEMOIR_DATASETS" --models "$SCALEVLN_MODELS" \
  --weights "$H14_WEIGHTS" --features "$H14_FEATURES" \
  --panel discovery --output runs/h14-memory-discovery
```

`discovery` 与 `confirm` 分别覆盖 144、288 条固定 train_dev 指令。输出目录使用一个新路径。输出包括逐指令指标、实际轨迹和记录每次读图、实拍、虚拟决策、实际移动的 `physical-timeline.jsonl.gz`。

正式 `val_unseen` 沿用评测账本的登记流程。使用 `--identity-only` 获取当前配置、代码和权重身份，登记本次访问，然后用 `--panel val_unseen --receipt /path/to/registration.json --output runs/<access_id>` 替换开发面板和输出参数。输出目录的名称需与新登记的 access ID 一致。

`--arm head` 与 `--arm both` 同时需要 `--head /path/to/head.pt`。本次消融使用的价值头 checkpoint SHA-256 为 `45f77429d5794bd9cd72a5c23fa891b79e087b0044e9fa7b87bf784a6d51ba4b`。可选的 `--arm native` 将跨指令记忆和价值头同时关闭。

## 源码入口

- [planner.py](planner.py) 管理全景采集、已知边、记忆查询与物理执行。
- [expert.py](expert.py) 加载冻结的 H14 权重并执行每步前向。[online.py](online.py) 是原始运行清单校验的单 H14 源文件。
- [evaluate.py](evaluate.py) 负责有序 IR2R 调度与打分。[run.py](run.py) 在临时目录中映射模型、数据和上游依赖，调用原始评测入口。
- [value_head.py](value_head.py) 提供可选岔路重排。[train_value.py](train_value.py) 保留对应的 4060 拟合程序，输入为本项目归档的 train_fit 岔路样本、轨迹记录与训练清单。
