# GPU Laptop Ajanı — Görev Listesi

> **Güncel çalışma düzeni:** Kodu Mac tarafı yazıyor; laptop ajanı `docs/CALISTIR.md` kuyruğundaki işleri çalıştırıp
> sonuçları `docs/runs/` altına yazıyor. Bu liste teknik referans ve "bitti sayılır" ölçütleri için duruyor.
> Görev 2–5'in kodu yazıldı: `backend/nose3d/` (flame, landmarks, fit_fast, pipeline), `backend/app.py`.

Bu dosyayı GPU laptopta (Windows + WSL2 Ubuntu, RTX 5060 8 GB) çalışan Claude Code ajanı okur ve sırayla uygular.
Önce `CLAUDE.md`'yi oku: mimari, API sözleşmesi ve kurallar orada.

**Takvim kapıları:** Kapı 1 (5 Ara 18:30) = Görev 1–5 bitmiş, Mac'teki arayüz gri kafayı gösterebiliyor.
Kapı 2 (6 Ara 00:30) = dokulu, kişiye özgü kafa (Görev 6–7). Kod dondurma 6 Ara 12:30.

## Ajan için çalışma kuralları

- Yalnızca `backend/`, `setup/` ve `docs/LAPTOP_DURUM.md` dosyalarını değiştir. `frontend/` ve `assets/regions/` Mac tarafının.
- Her görev bitince: `git pull --rebase`, commit, push; `docs/LAPTOP_DURUM.md`'ye tarih/saat, ne bitti, ölçülen süreler, sorunlar.
- FLAME dosyaları, model ağırlıkları, yüz fotoğrafları ve `jobs/` asla commit edilmez (`.gitignore` kontrol et).
- Şifre gerektiren hiçbir girişi (FLAME sitesi, Google, GitHub) kendin yapmaya çalışma; DURUM dosyasına yaz ve kullanıcıya söyle.
- Takıldığın adımda 30 dakikadan fazla harcama: daha basit yolu uygula, DURUM'a "yedek yol kullanıldı" diye not düş.
- Uzun komutları (kurulum, derleme) arka planda çalıştır, çıktıyı dosyaya yaz.
- Kod Python 3.10, paket adı `nose3d` (`backend/nose3d/`), betikler `backend/scripts/`.

---

## Bölüm 0 — Ortam kurulumu (Windows tarafındaki ajan yapar)

Sıfırdan kurulum `docs/WINDOWS_KURULUM.md` talimatıyla Windows'taki ajan tarafından yapılır: WSL2 + Ubuntu 22.04,
`.wslconfig`, `setup/wsl_system.sh` (root), `setup/wsl_setup.sh` (kullanıcı), repo `~/nose`, Claude Code (WSL içinde).
Bu görev listesine başlarken ortam hazır olmalı; değilse eksik adımı DURUM'a yaz ve kullanıcıya söyle.

İnsanın yapması gerekenler (ajan yapamaz):

1. Yönetici izni / yeniden başlatma / Ubuntu kullanıcı şifresi / `gh auth login`.
2. [FLAME sitesine](https://flame.is.tue.mpg.de/) kayıt olup dosyaları indirmek. Ajan bunları
   `/mnt/c/Users/<kullanıcı>/Downloads` üzerinden `~/nose/backend/assets/flame/` içine kopyalar
   (sitedeki dosya adları biraz farklı olabilir):
   - FLAME 2023 Open model (`flame2023_Open.pkl`)
   - FLAME Vertex Masks (`FLAME_masks.pkl`)
   - Mediapipe Landmark Embedding (`mediapipe_landmark_embedding.npz`)
   - FLAME texture / UV şablonu (UV koordinatlı `head_template.obj` veya `FLAME_texture.npz`)
   - (Görev 8 için) FLAME 2020 (`generic_model.pkl`) — MICA bunu kullanır
3. Ekipteki 4 kişinin fotoğrafları (Windows'ta `C:\nose_foto\kisiN\` → ajan kopyalar): `~/nose/samples/kisiN/` içine `front.jpg`, `right45.jpg`, `left45.jpg`,
   (varsa) `right90.jpg`, `left90.jpg`, `video.mp4`. Bu klasör git'e girmez.

---

## Görev 1 — Ortam doğrulaması

- `conda activate nose && python setup/check_gpu.py`. Başarısızsa `bash setup/wsl_setup.sh` (sudo istemez) ile onar;
  CUDA 12.8 eksikse kullanıcıdan Windows'ta `wsl -d Ubuntu-22.04 -u root -- bash /home/<kullanıcı>/nose/setup/wsl_system.sh`
  çalıştırmasını iste. Betiği değiştirirsen commit'le.
- RTX 50 serisi: PyTorch **cu128** zorunlu, `TORCH_CUDA_ARCH_LIST="12.0"`.
- **Bitti sayılır:** `python setup/check_gpu.py` "Her şey hazır" diyor; PyTorch/CUDA/GPU sürümleri ve
  nvdiffrast ms/kare değeri DURUM'da.

## Görev 2 — FLAME modülü

- `backend/nose3d/flame.py`: FLAME'i PyTorch'ta uygula (shape 300, expression 100; pose: global, neck, jaw, eyes; LBS).
  `.pkl`'yi bir kez okuyup `backend/assets/flame/flame2023_open.npz` önbelleğine çevir (chumpy yaması kurulumda var).
- UV koordinatlarını (vt, ft) yükle.
- `backend/scripts/export_template.py`: şablon kafayı UV'li GLB olarak `out/template.glb`'ye yaz; nvdiffrast ile
  önden gri render'ı `out/template_front.png`'ye kaydet.
- **Bitti sayılır:** GLB Blender'da veya https://gltf-viewer.donmccurdy.com/ adresinde doğru açılıyor; PNG'de yüz görünüyor.

## Görev 3 — Landmark ve kalite kontrolü

- `backend/nose3d/landmarks.py`: MediaPipe Face Landmarker (Python Tasks API, `face_landmarker.task` modelini indir).
  Her görüntü için 478 nokta, `facial_transformation_matrix`'ten yaw/pitch.
- Kontroller → Türkçe uyarılar: yüz yok, yüz küçük (< kadrajın %35'i), bulanık (Laplacian varyansı), poz yanlış
  (ön |yaw| < 12°, çapraz 30–60°, profil 70–100°). Sağ/sol çapraz ters yüklendiyse yaw işaretine göre otomatik değiştir.
- **Bitti sayılır:** `python -m nose3d.landmarks samples/kisi1` her görüntünün yaw'ını ve uyarıları yazdırıyor.

## Görev 4 — Hızlı mod fitting (`mode=fast`)

- `backend/nose3d/fit_fast.py`: MediaPipe embedding ile FLAME yüzeyinde 3D landmark noktaları.
- Her görünüm için ayrı R, t; ortak odak uzaklığı (başlangıç f = max(w, h)); ortak β (ilk 100) ve nötr ifade.
- Adam: önce 100 adım yalnız poz, sonra 200 adım hepsi. Burun noktalarına 3× ağırlık. β ve ifadeye L2 düzenlileştirme.
- Çıktı: gri GLB + her görünüm için ortalama landmark hatası (px) + süre.
- **Bitti sayılır:** < 15 sn; üç görünümde landmark'lar yüze oturuyor (overlay PNG'leri `out/`'a).

## Görev 5 — FastAPI sunucusu → Kapı 1

- `backend/app.py`: `CLAUDE.md`'deki sözleşmeye birebir uy (`/health`, `/reconstruct`, `/files/...`). CORS açık.
- Her istek için `jobs/<job_id>/`; giriş fotoğrafları iş bitince silinir, sadece GLB/JSON kalır.
- Şimdilik `regions.json` boş `{}` dönebilir (bölgeleri Mac tarafı `assets/regions/` altında üretiyor;
  hazır olduğunda backend bu dosyayı kopyalar).
- Çalıştır: `uvicorn app:app --host 0.0.0.0 --port 8000` (backend klasöründen).
- Windows Güvenlik Duvarı için kullanıcıya söyle (PowerShell yönetici):
  `New-NetFirewallRule -DisplayName nose-api -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow`
  ve `Set-NetFirewallHyperVVMSetting -Name '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -DefaultInboundAction Allow`.
- **Bitti sayılır:** `curl -F front=@... -F right45=@... -F left45=@... "http://localhost:8000/reconstruct?mode=fast"`
  GLB adresi döndürüyor; laptopun IP adresi ve port DURUM'da (Mac buradan bağlanacak).

## Görev 6 — Doku

- `backend/nose3d/texture.py`: nvdiffrast ile UV uzayında (vt'yi clip-space konumu yaparak) 1024–2048 px konum ve
  normal haritası; her texel'i her görüntüye izdüşür; derinlik testiyle görünürlük; ağırlık = max(0, n·v)^4 × yüz maskesi.
- Görünümler arası pozlama farkını örtüşen ten bölgesinde ortalama renk eşleyerek düzelt; multiband (Laplacian piramit)
  harmanlama; görünmeyen bölgeler: saç bölgesi ortalama saç rengi, kalanı OpenCV inpaint.
- Doku GLB'ye gömülü (trimesh `TextureVisuals`).
- **Bitti sayılır:** dokulu GLB; ±45° görünümde keskin dikiş yok; kaş/göz/dudak fotoğraftaki yerinde.

## Görev 7 — Tam mod: siluet, burun kontürü, burun ofseti (`mode=full`)

- Yüz maskesi: Hugging Face `jonathandinu/face-parsing` (SegFormer, 19 sınıf).
- nvdiffrast ile render edilen maske vs. parsing maskesi (siluet kaybı); çapraz ve profillerde burun sırtı/ucunun 2D
  kenarı ile modelin izdüşümlü burun silueti arasında chamfer (burnu ortalamadan kurtaran terim).
- Ardından yalnız `FLAME_masks.pkl` içindeki `nose` vertex'lerine serbest ofset + Laplacian düzgünlük, 150 adım.
- **Bitti sayılır:** profil fotoğrafı ile render üst üste konunca burun sırtı ve ucu örtüşüyor (`out/` overlay'leri);
  full mod süresi DURUM'da. Full hata verirse fast'e otomatik düşüş çalışıyor.

## Görev 8 — MICA başlangıcı ve metrik ölçek

- MICA'yı (https://github.com/Zielon/MICA) ön fotoğrafa çalıştır → FLAME 2020 mesh'i. Topoloji aynı (5023 vertex)
  olduğu için FLAME 2023 β'yı nötr pozda **doğrusal en küçük kareler** ile bu mesh'e çöz (< 0.1 sn).
- Ölçek kontrolü: MediaPipe iris noktaları (468–477) ile iris çapı ~11,7 mm; sapma %8'den büyükse ölçeği düzelt.
- MICA bu ortamda (cu128) çalıştırılamazsa: β = 0 ile başla, ölçeği yalnız irise göre ayarla; DURUM'a yaz.
- **Bitti sayılır:** MICA başlangıcı fitting kaybını düşürüyor; burun uzunluğu mm olarak makul (40–60 mm).

## Görev 9 — Video (+5 bonus)

- OpenCV ile videodan 30 kare örnekle; yaw çeşitliliği ve keskinliğe göre 6–8 kare seç; fitting ve dokuya ek görünüm olarak ver.

## Görev 10 — Hız (< 60 sn hedefi, +20 bonus)

- Her aşamanın süresini `timings`'e yaz. Ayarlar ortam değişkeni ile: render çözünürlüğü (512/1024), iterasyonlar,
  doku boyutu (1024/2048). Modelleri sunucu açılışında bir kez yükle (her istekte değil).

## Görev 11 — Sağlamlık ve prova (6 Ara 11:30'a kadar)

- 4 ekip üyesi + organizasyonun geliştirme setindeki herkes için uçtan uca çalıştır; süreleri ve sorunları DURUM'a yaz.
- Hiçbir girişte çökmesin: her aşama try/except, en kötü durumda fast mod çıktısı.
- 12:30'dan önce `git tag v1.0` ve push.
