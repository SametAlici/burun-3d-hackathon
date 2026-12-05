# Çalıştırma Kuyruğu (Mac → GPU laptop)

Kodu Mac tarafı yazar; laptoptaki ajan buradaki işleri sırayla çalıştırır ve sonucu `docs/runs/is-<N>.md` dosyasına yazar.
Durumlar: `BEKLIYOR` → `TAMAM` / `HATA`. Laptop ajanı yalnızca durum kelimesini değiştirir.

Ortak hazırlık (her işten önce):
```bash
cd ~/nose && git pull --rebase && source ~/miniforge3/etc/profile.d/conda.sh && conda activate nose
```

---

## İş 1 — Ortam doğrulaması ve envanter · TAMAM

```bash
python setup/check_gpu.py
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import torch, nvdiffrast, mediapipe, cv2, trimesh, fastapi; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('mediapipe', mediapipe.__version__); print('cv2', cv2.__version__)"
ls -la backend/assets/flame/ 2>/dev/null || echo "FLAME klasoru yok"
ls samples/ 2>/dev/null || echo "samples yok"
```
Kayda yaz: tüm çıktılar. Ayrıca `docs/LAPTOP_DURUM.md` "Bağlantı bilgisi" kısmını doldur (GPU, sürücü, PyTorch, CUDA, nvdiffrast ms/kare) ve tabloya "Kurulum tamam" satırı ekle.

---

## İş 2 — Backend testleri (GPU'da) · TAMAM

```bash
cd ~/nose/backend
pip install -r requirements.txt
python -m pytest -q tests
```
Beklenen: `6 passed`. İlk çalıştırmada MediaPipe modeli `backend/assets/weights/` altına indirilir (commit edilmez).
Kayda yaz: pytest çıktısının tamamı.

## İş 3 — FLAME dosyalarını doğrula, şablon GLB · TAMAM

Ön koşul: FLAME dosyaları `backend/assets/flame/` içinde. Yoksa bu işi HATA yap ve "FLAME dosyaları eksik" yaz.
```bash
cd ~/nose/backend
ls -la assets/flame/
python -m nose3d.flame
python scripts/export_template.py
```
Kayda yaz: üç komutun tüm çıktısı (özellikle boyutlar, maske adları, MediaPipe gömmesi nokta sayısı, UV bilgisi).
`out/template.glb` yüz içermez; onu **commit etme** ama kullanıcıya https://gltf-viewer.donmccurdy.com/ ile açıp
bakmasını söyle (kafa düzgün görünüyor mu, burun önde mi).

## İş 4 — Landmark ve kalite kontrolü (ekip fotoğrafları) · BEKLIYOR

Ön koşul: `~/nose/samples/kisiN/` klasörlerinde `front.jpg`, `right45.jpg`, `left45.jpg` (varsa profiller).
```bash
cd ~/nose/backend
for d in ../samples/*/; do echo "== $d"; python -m nose3d.landmarks "$d"; done
```
Kayda yaz: her kişinin tablosu (yaw, pitch, yüz%, netlik) ve uyarılar. Overlay'ler `out/landmarks/` altında —
commit etme; kullanıcıya bakmasını söyle (turuncu noktalar yüze oturuyor mu).

## İş 5 — Uçtan uca hızlı mod (gri kafa) · BEKLIYOR

```bash
cd ~/nose/backend
for d in ../samples/*/; do echo "== $d"; python scripts/run_folder.py "$d" --mode fast; done
```
Kayda yaz: her kişi için çıktıdaki JSON özeti (timings, errors_px, yaw, warnings). Beklenen: `fit` < 15 sn, errors_px < 8.
Kullanıcıya `out/run/<kişi>/overlays/` görüntülerine (mavi mesh çizgileri yüze oturuyor mu) ve
`out/run/<kişi>/head.glb` dosyasına bakmasını söyle. Hiçbirini commit etme.

## İş 6 — API sunucusu (Mac arayüzü buna bağlanacak) · TAMAM

```bash
cd ~/nose/backend
nohup uvicorn app:app --host 0.0.0.0 --port 8000 > ../out/server.log 2>&1 &
sleep 25 && curl -s localhost:8000/health
d=$(ls -d ../samples/*/ | head -1)
curl -s -F front=@${d}front.jpg -F right45=@${d}right45.jpg -F left45=@${d}left45.jpg "localhost:8000/reconstruct?mode=fast"
hostname -I
ipconfig.exe | grep -a IPv4
```
Sunucuyu AÇIK BIRAK. Arayüz de aynı sunucudan sunulur: laptopta tarayıcıda `http://localhost:8000` açılınca yükleme ekranı görünmeli ("Demo kafayla dene" ile araçlar denenebilir). Kayda yaz: /health ve /reconstruct yanıtları, IP adresleri, `out/server.log` son 30 satırı.
`docs/LAPTOP_DURUM.md` "Bağlantı bilgisi"ne API adresini yaz: `http://<Windows Wi-Fi IPv4>:8000`.
Kullanıcıya söyle: Mac'in tarayıcısından `http://<o IP>:8000/health` açılıyor mu denesin; açılmıyorsa Windows'ta
yönetici PowerShell ile şu iki komutu çalıştırması gerekir:
`New-NetFirewallRule -DisplayName nose-api -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow` ve
`Set-NetFirewallHyperVVMSetting -Name '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -DefaultInboundAction Allow`.

---

## İş 7 — Sunucuyu yeni kodla yeniden başlat (doku + yeni arayüz) · TAMAM

```bash
cd ~/nose && git pull --rebase
# Sunucu nose-api.service olarak çalışıyorsa:
wsl_restart() { sudo -n systemctl restart nose-api 2>/dev/null || { pkill -f "uvicorn app:app"; cd ~/nose/backend && nohup uvicorn app:app --host 0.0.0.0 --port 8000 > ../out/server.log 2>&1 & }; }
wsl_restart; sleep 25
curl -s localhost:8000/health
curl -s localhost:8000/ | head -c 300
```
(sudo şifre isterse servisi root olarak yeniden başlat: Windows'ta `wsl -d Ubuntu-22.04 -u root -- systemctl restart nose-api`.)
Beklenen: `/health` içinde `"uv": true`, kök adres HTML döndürür (arayüz). Laptopta tarayıcıda `http://localhost:8000` açılıp
"Demo kafayla dene" ile araçlar, "Ölçüm çizgileri" ve "Pafta PNG" denenebilmeli — kullanıcıya söyle.
Fotoğraflar `samples/` altına geldiyse İş 4 ve İş 5'i (artık dokulu) de çalıştır; İş 5 özetinde `textured: true` ve
`texture_coverage` değerlerini kaydet, kullanıcıya `out/run/<kişi>/texture.png` ve `head.glb` dosyalarına bakmasını söyle.

---

## İş 8 — Gerçek kişi: WhatsApp zip'inden uçtan uca (video dahil) · BEKLIYOR

Ön koşul: kullanıcı WhatsApp'tan gelen zip'i laptopta `C:\nose_foto\` klasörüne indirir (ör. `C:\nose_foto\kisi1.zip`).
Zip'te ön fotoğraf olmayabilir; pipeline ön kareyi videodan alır (video dik çevrilir — telefon dönme etiketi).
```bash
cd ~/nose && git pull --rebase && cd backend
z=$(ls /mnt/c/nose_foto/*.zip | head -1); echo "$z"
python scripts/prepare_samples.py "$z" ../samples/kisi1
python scripts/run_folder.py ../samples/kisi1 --mode full
```
Sonra sunucuyu yeni kodla yeniden başlat (İş 7'deki gibi) ve API'yi dene:
```bash
d=../samples/kisi1/
curl -s -F right45=@${d}right45.jpg -F left45=@${d}left45.jpg -F video=@$(ls ${d}video.* | head -1) "localhost:8000/reconstruct?mode=full"
```
Kayda yaz: prepare_samples tablosu, run_folder JSON özeti (timings, errors_px, yaw, video_views, textured, texture_coverage),
curl yanıtı. Beklenen: `textured: true`, `video_views` ≥ 3, errors_px çoğunlukla < 10, toplam süre < 60 sn.
Görselleri COMMIT ETME. Kullanıcıya şunlara bakmasını söyle: `out/run/kisi1/overlays/*.jpg` (mavi mesh çizgileri yüze
oturuyor mu), `out/run/kisi1/texture.png` (doku), ve laptop tarayıcısında `http://localhost:8000` → yükleme ekranı yerine
doğrudan sonucu görmek için sunucunun döndürdüğü `job_id` ile `http://localhost:8000/?job=<job_id>` adresi.
