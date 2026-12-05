# İş 1 — Ortam doğrulaması ve envanter

- Tarih: 2026-12-05 17:02
- Durum: **TAMAM**

## Çıktılar

### `python setup/check_gpu.py`
```text
PyTorch 2.11.0+cu128, CUDA 12.8
GPU: NVIDIA GeForce RTX 5060 Laptop GPU  compute capability 12.0  VRAM 8.0 GB
matmul testi OK (284 ms)
nvdiffrast derleniyor / yukleniyor...
nvdiffrast OK: 1024x1024 render 0.80 ms/kare, kaplama %32

Her sey hazir.
```
*(İlk ölçümde `0.71 ms/kare`, ikinci doğrulamada `0.80 ms/kare`.)*

### `nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv`
```text
name, driver_version, memory.total [MiB]
NVIDIA GeForce RTX 5060 Laptop GPU, 591.86, 8151 MiB
```

### Python paket kontrolleri
```text
torch 2.11.0+cu128 cuda 12.8
mediapipe 1.3.0
cv2 4.11.0
```

### `ls -la backend/assets/flame/`
```text
total 1338944
-rw-r--r-- 1 yaren yaren     215062 Dec  5 16:10 FLAME_masks.pkl
-rw-r--r-- 1 yaren yaren 1264785156 Dec  5 16:46 FLAME_texture.npz
-rw-r--r-- 1 yaren yaren   53023668 Dec  5 16:10 flame2023_Open.pkl
-rw-r--r-- 1 yaren yaren   53023716 Dec  5 16:10 generic_model.pkl
-rw-r--r-- 1 yaren yaren       4518 Dec  5 16:10 mediapipe_landmark_embedding.npz
```

### `ls samples/`
```text
samples yok
```
