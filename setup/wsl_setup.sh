#!/usr/bin/env bash
# WSL2 Ubuntu 22.04 - KULLANICI kurulumu (RTX 5060 / Blackwell, sm_120)
# Once root olarak setup/wsl_system.sh calistirilmis olmali.
# Calistirma (Ubuntu'da, kullanici olarak):  cd ~/nose && bash setup/wsl_setup.sh
# Bu betik sudo KULLANMAZ; sifre sormaz. Tekrar calistirmak guvenlidir.
set -euo pipefail

ENV_NAME="nose"
PY_VER="3.10"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "==> 1/5 On kosullar"
if [ "$(id -u)" -eq 0 ]; then
  echo "HATA: Bu betigi root degil, normal kullanici olarak calistirin." >&2
  exit 1
fi
nvidia-smi >/dev/null || { echo "HATA: nvidia-smi calismiyor." >&2; exit 1; }
if [ ! -x /usr/local/cuda-12.8/bin/nvcc ]; then
  echo "HATA: CUDA 12.8 yok. Once root olarak calistirin: wsl -d Ubuntu-22.04 -u root -- bash $SCRIPT_DIR/wsl_system.sh" >&2
  exit 1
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

echo "==> 2/5 Miniforge (conda)"
if [ ! -d "$HOME/miniforge3" ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
  "$HOME/miniforge3/bin/conda" init bash >/dev/null
fi
# shellcheck disable=SC1091
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda env list | grep -q "^${ENV_NAME} " || conda create -y -n "$ENV_NAME" "python=${PY_VER}"
conda activate "$ENV_NAME"

echo "==> 3/5 PyTorch (CUDA 12.8 - RTX 50 serisi icin sart)"
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "==> 4/5 Proje kutuphaneleri"
pip install "numpy<2" scipy opencv-python mediapipe trimesh pillow \
  fastapi "uvicorn[standard]" python-multipart transformers onnxruntime ninja
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
# chumpy'nin setup.py'si yeni pip ile bozulabiliyor; build isolation kapali dene, olmazsa GitHub'dan kur
pip install --no-build-isolation chumpy || pip install --no-build-isolation git+https://github.com/mattloper/chumpy.git

# chumpy (FLAME .pkl dosyalarini acmak icin) yeni numpy ile import hatasi verir; yamalar:
CHUMPY_DIR=$(python -c "import importlib.util,os;print(os.path.dirname(importlib.util.find_spec('chumpy').origin))")
sed -i 's/^from numpy import bool, int, float, complex, object, unicode, str, nan, inf/from numpy import nan, inf/' "$CHUMPY_DIR/__init__.py"
sed -i 's/inspect.getargspec/inspect.getfullargspec/g' "$CHUMPY_DIR/ch.py"
python -c "import chumpy" && echo "chumpy OK"

echo "==> 5/5 Dogrulama"
python "$SCRIPT_DIR/check_gpu.py"

echo
echo "Kurulum tamam. Yeni terminalde:  conda activate ${ENV_NAME}"
