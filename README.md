# Fotoğraftan 3D Burun Simülasyonu

Üç telefon fotoğrafından (ön, sağ ~45°, sol ~45°) kişiye özgü, dokulu bir 3D kafa üretir; burnu 12 araçla
milimetre/derece cinsinden düzenler ve öncesi/sonrasını 6 standart görünümde karşılaştırır.
Marmara Bölgesi Yapay Zekâ Hackathonu, 5–6 Aralık 2026.

> Tıbbi tanı veya cerrahi sonuç garantisi değildir; görselleştirme aracıdır.

## Mimari

- `backend/` — Python + PyTorch + nvdiffrast + MediaPipe + FastAPI (GPU makinesi, WSL2)
- `frontend/` — React + Vite + Three.js; burun araçları tarayıcıda anlık çalışır
- Burun bölgesi sunucudan `regions.json` (`nose_mask`) olarak gelir; 12 aracın ağırlıkları tarayıcıda hesaplanır
- Ayrıntı: [CLAUDE.md](CLAUDE.md)

## Kurulum

Donanım: NVIDIA GPU (geliştirme: RTX 5060 Laptop 8 GB, Windows 11 + WSL2 Ubuntu 22.04).

```bash
sudo bash setup/wsl_system.sh    # sistem paketleri + CUDA 12.8 (root)
bash setup/wsl_setup.sh          # conda, PyTorch cu128, nvdiffrast, bağımlılıklar (kullanıcı)
python setup/check_gpu.py        # ortam doğrulaması
```

FLAME dosyaları lisans gereği repoda yoktur: https://flame.is.tue.mpg.de/ adresinden indirip `backend/assets/flame/` içine koyun.

## Kullanılan modeller ve lisanslar

| Bileşen | Kullanım | Lisans |
| --- | --- | --- |
| [FLAME 2023 Open](https://flame.is.tue.mpg.de/) | Kafa şablonu, sabit topoloji | CC-BY-4.0 |
| FLAME texture/UV, vertex maskeleri, MediaPipe embedding | UV, burun bölgesi, landmark eşlemesi | FLAME lisansı (araştırma) |
| [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) | 478 yüz noktası, poz, iris (ölçek kontrolü) | Apache 2.0 |
| [MediaPipe Image Segmenter (selfie_multiclass)](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter) | Kişi/saç/ten/kıyafet ayrımı → profil çizgisi, yüz siluet iyileştirmesi, kulak hizalama, saç hacmi, doku maskeleri | Apache 2.0 |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | Doku izdüşümünde kesin görünürlük (rasterizasyon) | NVIDIA Source Code License (ticari olmayan) ⚠️ |
| [PyTorch](https://pytorch.org/) | Optimizasyon | BSD |
| [Three.js](https://threejs.org/) | 3D görüntüleme | MIT |
| [David başı, SMK Open (KAS2232)](https://open.smk.dk/artwork/image/KAS2232) | Anasayfadaki etkileşimli heykel ve 12 burun aracıyla düzenlenebilen stüdyo demosu; sadeleştirilmiş müze taraması (hasta verisi değildir) | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/); kaynak ve dönüşümler `frontend/public/models/SOURCE.md` içinde |
| [Lee Perry-Smith / Infinite-Realities kafa taraması](https://github.com/mrdoob/three.js/tree/dev/examples/models/gltf/LeePerrySmith) | Önceki anasayfadan korunan örnek model; güncel anasayfada kullanılmıyor | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/); kaynak ve lisans `frontend/public/models/` içinde |

⚠️ = ticari kullanıma izin vermeyen bileşen.

Gerçek akış: MediaPipe (478 nokta + segmentasyon) → çok-görüşlü FLAME landmark fit → profil ve tüm yüz siluet
ince ayarı + kulak hizalama + saç hacmi → nvdiffrast görünürlüklü UV doku (renk eşitleme, UV hizalama, iki bantlı
harmanlama) → Loop alt bölümleme → GLB. Ek eğitilmiş model kullanılmaz; MICA ve SegFormer denenmedi/kullanılmıyor.

## Gizlilik

Yüz fotoğrafları yalnızca GPU sunucusunda geçici iş klasöründe işlenir, iş bitince silinir, hiçbir üçüncü tarafa gönderilmez ve repoya eklenmez.

## Lisans

Bu projenin kendi kodu [PolyForm Noncommercial 1.0.0](LICENSE) lisansıyla paylaşılır:
kişisel kullanım, eğitim, araştırma ve kâr amacı gütmeyen kurumlar için serbesttir; **ticari kullanım yasaktır**.
Kopyalayan veya değiştiren herkes `LICENSE` dosyasını ve içindeki `Required Notice:` satırını korumalıdır.
Ticari kullanım için ekiple iletişime geçin.

Yukarıdaki tablodaki üçüncü taraf bileşenler (FLAME, MediaPipe, nvdiffrast, örnek 3D modeller vb.) bu lisansa
dahil değildir; her biri kendi lisansına tabidir.
