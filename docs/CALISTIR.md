# Çalıştırma Kuyruğu (Mac → GPU laptop)

Kodu Mac tarafı yazar; laptoptaki ajan buradaki işleri sırayla çalıştırır ve sonucu `docs/runs/is-<N>.md` dosyasına yazar.
Durumlar: `BEKLIYOR` → `TAMAM` / `HATA`. Laptop ajanı yalnızca durum kelimesini değiştirir.

Ortak hazırlık (her işten önce):
```bash
cd ~/nose && git pull --rebase && source ~/miniforge3/etc/profile.d/conda.sh && conda activate nose
```

---

## İş 1 — Ortam doğrulaması ve envanter · BEKLIYOR

```bash
python setup/check_gpu.py
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import torch, nvdiffrast, mediapipe, cv2, trimesh, fastapi; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('mediapipe', mediapipe.__version__); print('cv2', cv2.__version__)"
ls -la backend/assets/flame/ 2>/dev/null || echo "FLAME klasoru yok"
ls samples/ 2>/dev/null || echo "samples yok"
```
Kayda yaz: tüm çıktılar. Ayrıca `docs/LAPTOP_DURUM.md` "Bağlantı bilgisi" kısmını doldur (GPU, sürücü, PyTorch, CUDA, nvdiffrast ms/kare) ve tabloya "Kurulum tamam" satırı ekle.
