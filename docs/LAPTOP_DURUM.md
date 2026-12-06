# GPU Laptop — Durum Kaydı

Laptop ajanı her görevden sonra en üste yeni bir satır ekler (en yeni en üstte).

| Zaman | Görev | Durum | Süreler / ölçümler | Not / sorun |
| --- | --- | --- | --- | --- |
| 2026-12-06 06:40 | Hotspot + otomatik dağıtım | TAMAM | /health OK, 19 tam mod iş 38–59 sn | Hotspot `YAREN 7374`; Mac'ten API `http://192.168.137.1:8080` (portproxy 8080→8000); `nose-autopull` (20 sn'de bir git pull) + `nose-dev-api` (uvicorn --reload) açık, `nose-api` kapalı. **12:30 öncesi autopull/dev-api durdurulup `nose-api` açılmalı.** |
| 2026-12-05 17:27 | İş 4, 5, 8: Gerçek kişi (`kisi1`, video dahil) uçtan uca + API | TAMAM | run_folder 4.39 sn (fit 2.79 sn), API 6.51 sn, errors_px 2.45–4.96, textured=true, 8 görünüm (6 video) | `job_id=cb74b97f9e29` (`/?job=cb74b97f9e29`); Windows firewall kuralları eklendi; tüm İş 1–8 tamam |
| 2026-12-05 17:13 | İş 7: Sunucu yeni kodla yeniden başlatıldı (doku + yeni arayüz) | TAMAM | /health OK (`uv: true`), pytest 7 passed, yeni arayüz (`index-DKM7j3vX.js`) aktif | `C:\nose_foto` henüz yok (İş 4–5 bekliyor); dış IP için Windows firewall kuralları bekliyor |
| 2026-12-05 17:06 | Çalıştırma kuyruğu: İş 1, 2, 3, 6 | TAMAM (İş 4–5 bekliyor) | pytest 6 passed (3.78s); template.glb 0.22 MB; Engine startup 0.3 sn; /health OK | `libgles2` kuruldu (MediaPipe); `nose-api.service` açık (`0.0.0.0:8000`); İş 4–5 için `samples/` fotoğraf bekliyor; dış IP erişimi için Windows firewall kuralları gerekiyor |
| 2026-12-05 16:46 | Kurulum (WSL2, CUDA 12.8, PyTorch cu128, nvdiffrast, FLAME, Claude Code) | Kurulum tamam | matmul 157 ms; nvdiffrast 1024x1024: 0.71 ms/kare (kaplama %32) | 5 FLAME dosyası backend/assets/flame/ içinde; Claude Code 2.1.337 kurulu; C:\nose_foto bulunamadı (samples/ boş) |
| — | — | Başlamadı | — | — |

## Bağlantı bilgisi

- Laptop IP (Windows hotspot): `192.168.137.1` (eski ağ: `10.7.216.117`)
- API adresi (Mac'ten): `http://192.168.137.1:8080` — 8000 hotspot'ta WSL'e aynalanmıyor, 8080 portproxy ile açık
- GPU / sürücü / PyTorch / CUDA: NVIDIA GeForce RTX 5060 Laptop GPU (8.0 GB, compute capability 12.0 / sm_120) / Sürücü 591.86 / PyTorch 2.11.0+cu128 / CUDA 12.8 (`nvcc 12.8.93`) / `nvdiffrast 0.4.0` (`0.71–0.80 ms/kare` @ 1024x1024)
