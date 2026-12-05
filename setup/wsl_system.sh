#!/usr/bin/env bash
# WSL2 Ubuntu 22.04 - SISTEM kurulumu (root olarak, sudo sifresi gerekmez):
#   wsl -d Ubuntu-22.04 -u root -- bash /home/<kullanici>/nose/setup/wsl_system.sh
# Not: NVIDIA surucusunu SADECE Windows'a kurun. WSL icine Linux NVIDIA surucusu KURMAYIN.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Bu betik root olarak calismali: wsl -d Ubuntu-22.04 -u root -- bash $0" >&2
  exit 1
fi

echo "==> 1/3 GPU WSL icinden gorunuyor mu?"
if ! nvidia-smi; then
  echo "HATA: nvidia-smi calismadi. Windows'ta en guncel NVIDIA surucusunu kurup 'wsl --shutdown' yapin." >&2
  exit 1
fi

echo "==> 2/3 Sistem paketleri"
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y build-essential git gh wget curl ffmpeg libgl1 libglib2.0-0 ninja-build

echo "==> 3/3 CUDA Toolkit 12.8 (WSL-Ubuntu deposu; nvdiffrast derlemesi icin nvcc gerekir)"
if [ ! -x /usr/local/cuda-12.8/bin/nvcc ]; then
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
  dpkg -i /tmp/cuda-keyring.deb
  apt-get update
  apt-get install -y cuda-toolkit-12-8
fi
/usr/local/cuda-12.8/bin/nvcc --version

echo
echo "Sistem kurulumu tamam. Simdi kullanici olarak:  cd ~/nose && bash setup/wsl_setup.sh"
