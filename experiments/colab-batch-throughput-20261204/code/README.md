# 在 Colab T4 上复现 Memoir 的 batch 测速

本次实测使用作者第 9,501 步 TSSM 整模，H=5、P=10、seed 0。源码入口为 `batch_eval.py` 和 `kit/portable.py`。它们保留原始字节，可与结果中的 SHA-256 核对。[查看测速和导航结果](../../../results/20261204-colab-batch-throughput/)

## 准备运行环境

从本仓库打开本目录，在新的 Linux x86_64 Colab GPU 实例的终端运行以下命令。进入本目录后执行，数据和权重下载到当前实例。环境需要 Git、curl、uv、NVIDIA 驱动和 apt 安装权限。单独的视觉特征约 11.6 GB，作者检查点约 1.1 GB。

```bash
bash prepare_source.sh
bash install_colab.sh
python3 prepare_assets.py
export PYTHONPATH="$PWD/kit:$PWD/runtime/mattersim-build"
export LD_LIBRARY_PATH="$PWD/runtime/mattersim-build:/usr/lib64-nvidia:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python test_cpu.py
```

`prepare_source.sh` 从公开的 Memoir 提交 `0edd4133e2f433eac9b479e470d9850ec0394f2c` 还原实测代码树。补丁包含实测提交 `b2010464ace2b14bb57539f1bdf4488971ae4c54` 与该基线的差异。脚本验证 Git 树 `f802b4cecd0aeaae0e52dc8706abbc1aaa3647ff`，再校验本地 BERT 配置、评测依赖和项目代码共 107 个文件。原运行使用 Python 3.11.16、PyTorch 2.5.1+cu121、Transformers 4.44.2 和 tokenizers 0.19.1。安装脚本固定这些主要依赖和模拟器源码，其余未固定的 Python 依赖沿用该次安装方式。

## 比较 batch 2、4、8

```bash
out="$PWD/run"
.venv/bin/python -u batch_eval.py --adapter-file "$PWD/kit/portable.py" \
  --model author --out "$out" --mode benchmark --batches 2 4 8 --repeats 2
```

程序先预热，然后按正序、倒序各运行一遍。每档使用相同的 4 个训练场景、8 段 tour 前缀，共 76 条指令。`training/comparison.json` 中的 `first_coverage` 计时截至首次完成所有唯一指令；`full_native` 继续计时至原调度器退出。两个吞吐量均按唯一指令计算。`selected_batch` 在成功完成的较大 batch 中按首次覆盖吞吐选择。

## 单次全量复现

在同一实例、同一环境、同一输出目录中，先记录本次的批量选择和设备，再运行独立复现。这两个命令共用上面测出的结果。第二条执行 11 个场景、33 个 tour 的 2,349 条指令，并输出逐条预测、独立校验过的 SR/SPL 和实际耗时。

```bash
.venv/bin/python replay.py record --out "$out"
.venv/bin/python -u replay.py evaluate --out "$out"
```

`replay.py` 使用本次测速产生的身份记录、训练面板、比较结果和代码哈希生成新的运行收据，并调用实测的 `trial` 做推理和计分。正式研究项目的验证访问应在其对应账本登记。历史访问 S0018 的收据只对应归档的那台 T4 和当时的测速文件。新的独立复现使用自己的运行编号。不同 batch 的随机数消费顺序可能变化，测速阶段同步输出每条轨迹的变化统计。
