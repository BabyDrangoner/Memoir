#!/usr/bin/env bash
# Linux x86_64 with a CUDA-capable NVIDIA driver. Run in a disposable Colab runtime.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends build-essential cmake pkg-config libjsoncpp-dev libglm-dev libosmesa6-dev libopencv-dev
uv python install 3.11.16
uv venv --python 3.11.16 --seed .venv
py="$root/.venv/bin/python"
uv pip install -p "$py" 'torch==2.5.1+cu121' 'triton==3.1.0' --index-url https://download.pytorch.org/whl/cu121
uv pip install -p "$py" 'setuptools==79.0.1' 'gym==0.26.2' 'numpy==1.26.4' 'transformers==4.44.2' 'tokenizers==0.19.1' 'networkx==3.6.1' 'dtw-python==1.5.3' h5py shapely tensorboardX easydict jsonlines line_profiler einops
sim="$root/runtime/Matterport3DSimulator"
mkdir -p runtime
git init -q "$sim"
git -C "$sim" fetch --depth 1 https://github.com/peteanderson80/Matterport3DSimulator.git 589d091b111333f9e9f9d6cfd021b2eb68435925
git -C "$sim" checkout --detach FETCH_HEAD
git -C "$sim" apply "$root/patches/mattersim-compatibility.patch"
git init -q "$sim/pybind11"
git -C "$sim/pybind11" fetch --depth 1 https://github.com/pybind/pybind11.git a2e59f0e7065404b44dfe92a28aca47ba1378dc4
git -C "$sim/pybind11" checkout --detach FETCH_HEAD
cmake -S "$sim" -B runtime/mattersim-build -DOSMESA_RENDERING=ON -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE="$py"
cmake --build runtime/mattersim-build --target MatterSimPython -j2
export PYTHONPATH="$root/runtime/mattersim-build"
export LD_LIBRARY_PATH="$PYTHONPATH:/usr/lib64-nvidia:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"
"$py" -c 'import MatterSim, torch; print(torch.__version__, torch.cuda.get_device_name(0))'
