#!/usr/bin/env bash
# WSL2 Ubuntu 22.04 kurulumu - RTX 5060 (Blackwell, sm_120) icin
# Calistirma (Ubuntu terminalinde, repo klasorunden):  bash setup/wsl_setup.sh
# Not: NVIDIA surucusunu SADECE Windows'a kurun. WSL icine Linux NVIDIA surucusu KURMAYIN.
set -euo pipefail

ENV_NAME="nose"
PY_VER="3.10"

echo "==> 1/7 GPU WSL icinden gorunuyor mu?"
if ! nvidia-smi; then
  echo "HATA: nvidia-smi calismadi. Windows'ta en guncel NVIDIA surucusunu kurup 'wsl --shutdown' yapin." >&2
  exit 1
fi

echo "==> 2/7 Sistem paketleri"
sudo apt-get update
sudo apt-get install -y build-essential git wget curl ffmpeg libgl1 libglib2.0-0 ninja-build

echo "==> 3/7 CUDA Toolkit 12.8 (WSL-Ubuntu deposu; nvdiffrast derlemesi icin nvcc gerekir)"
if ! command -v /usr/local/cuda-12.8/bin/nvcc >/dev/null 2>&1; then
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
  sudo dpkg -i /tmp/cuda-keyring.deb
  sudo apt-get update
  sudo apt-get install -y cuda-toolkit-12-8
fi
if ! grep -q "cuda-12.8" ~/.bashrc; then
  {
    echo 'export CUDA_HOME=/usr/local/cuda-12.8'
    echo 'export PATH=$CUDA_HOME/bin:$PATH'
    echo 'export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}'
    echo 'export TORCH_CUDA_ARCH_LIST="12.0"'
  } >> ~/.bashrc
fi
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST="12.0"

echo "==> 4/7 Miniforge (conda)"
if [ ! -d "$HOME/miniforge3" ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
fi
# shellcheck disable=SC1091
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda env list | grep -q "^${ENV_NAME} " || conda create -y -n "$ENV_NAME" "python=${PY_VER}"
conda activate "$ENV_NAME"

echo "==> 5/7 PyTorch (CUDA 12.8 - RTX 50 serisi icin sart)"
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "==> 6/7 Proje kutuphaneleri"
pip install "numpy<2" scipy opencv-python mediapipe trimesh pillow \
  fastapi "uvicorn[standard]" python-multipart transformers onnxruntime ninja
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
# chumpy'nin setup.py'si yeni pip ile bozulabiliyor; build isolation kapali dene, olmazsa GitHub'dan kur
pip install --no-build-isolation chumpy || pip install --no-build-isolation git+https://github.com/mattloper/chumpy.git

# chumpy (FLAME .pkl dosyalarini acmak icin) yeni numpy ile import hatasi verir; tek satirlik yama:
CHUMPY_DIR=$(python -c "import importlib.util,os;print(os.path.dirname(importlib.util.find_spec('chumpy').origin))")
sed -i 's/^from numpy import bool, int, float, complex, object, unicode, str, nan, inf/from numpy import nan, inf/' "$CHUMPY_DIR/__init__.py"
# Python 3.10+ icin inspect.getargspec yamasi
sed -i 's/inspect.getargspec/inspect.getfullargspec/g' "$CHUMPY_DIR/ch.py"

echo "==> 7/7 Dogrulama"
python "$(dirname "$0")/check_gpu.py"

echo
echo "Kurulum tamam. Yeni terminalde:  conda activate ${ENV_NAME}"
