# Devir Notu — 6 Aralık 2026, 09:05 (Claude oturumu → yeni hesap)

Bu dosya, bu sabahki Claude oturumunda yapılan her şeyi, projenin şu anki halini ve **kaldığın yerden devam etmek için
gereken her bilgiyi** (makineler, IP'ler, servisler, iş akışı, açık işler) içerir. Yeni oturuma ilk mesaj olarak:
"`docs/DEVIR_NOTU.md` ve `CLAUDE.md`'yi oku, kaldığımız yerden devam edelim" demen yeterli.

> **Takvim:** Kod dondurma **6 Aralık 12:30**. Test üretimi 12:30–13:00 (gizli set, **Kişi 1 zorunlu**, model 10 dk
> içinde çıkmalı; Kişi 1 modeli yoksa toplam puan 0). Puan: benzerlik 40, araçlar 30, karşılaştırma 20, sunum 10,
> hız bonusu +5/+10/+20, video +5, ek kişi +5/kişi.

---

## 1. Makineler, ağ ve adresler

### Mac (bu bilgisayar — kod buradan yazılıyor)
- Repo: **`/Volumes/DevSSD/3d`** (harici SSD "DevSSD"), dal **`main`**.
- GitHub: **https://github.com/SametAlici/burun-3d-hackathon** — `gh` CLI bu Mac'te **SametAlici** hesabıyla
  giriş yapmış (`repo` yetkisi var). Push/PR doğrudan yapılabiliyor, ekstra giriş gerekmiyor.
- Mac'in hotspot IP'si: `192.168.137.61`.
- Frontend: `frontend/` (React + Vite + Three.js). Node bağımlılıkları kurulu.
  - Test: `cd frontend && npx vitest run` (şu an **11 dosya, 127 test geçiyor**), tip: `npx tsc --noEmit -p .`
  - Laptoptaki sunucunun sunduğu arayüzü güncellemek için: `npm run build:backend` (→ `backend/static/`), sonra commit+push.
  - Yerel geliştirme sunucusu: `.claude/launch.json` içinde "frontend" (`npm run dev`, port 5173). **Not:** 5173 yalnız
    geçici test adresidir; kapatılınca açık sekmede resimler yüklenmez. Normal kullanım için 8080 adresini kullan.
- Mac'te Python ortamında numpy/torch yok (backend Mac'te çalıştırılamaz). Değerlendirme araçları için ayrı venv gerekir (§7).

### GPU laptop (Windows + WSL2 Ubuntu-22.04, RTX 5060 Laptop 8 GB)
- Repo laptopta: **`~/nose`** (WSL içinde). FLAME dosyaları `~/nose/backend/assets/flame/`, ağırlıklar
  `~/nose/backend/assets/weights/` (git'te yok). İş çıktıları **`~/nose/jobs/<job_id>/`** (24 saatten eskiler sunucu
  açılışında silinir: `NOSE_JOB_TTL_H`).
- Ağ: Windows Mobil Etkin Nokta (hotspot) **SSID `YAREN 7374`** (şifre sende/laptopta; bu dosyaya yazılmadı).
  Mac bu ağa bağlı olmalı.
- **Laptop IP (hotspot): `192.168.137.1`**. Eski ağ IP'si `10.7.216.117` artık geçersiz.
- **API / arayüz adresi (Mac'ten): `http://192.168.137.1:8080`**
  - 8000 portu hotspot'ta WSL'e aynalanmıyor (bağlantı reddedilir). Windows'ta `netsh portproxy 0.0.0.0:8080 →
    127.0.0.1:8000` kuralı var, güvenlik duvarı kuralları (`nose-api` 8000, `nose-api-8080` 8080, Profile Any) var.
  - Sağlık: `curl http://192.168.137.1:8080/health`
  - Bir modeli açmak: `http://192.168.137.1:8080/?job=<job_id>`
- **Servisler (WSL systemd):**
  | Servis | Durum | Ne yapar |
  | --- | --- | --- |
  | `nose-autopull` | **açık** | `~/nose`'da her 20 sn `git pull -q --rebase` (log `~/nose/out/autopull.log`) |
  | `nose-dev-api` | **açık** | `uvicorn app:app --host 0.0.0.0 --port 8000 --reload --reload-dir nose3d --reload-include app.py` (log `~/nose/out/server.log`) |
  | `nose-api` | **kapalı** | normal (reload'suz) sunucu — **12:30 öncesi bu açılmalı** |
  | `nose-dal-api` (8001) | kapalı | dal testi için kurulmuştu, artık gerekmiyor; `~/nose-dal` worktree duruyor |
  - WSL'in kapanmaması için arka planda `wsl -d Ubuntu-22.04 -- sleep infinity` keepalive çalışıyor.
  - **Dikkat:** `--reload-dir nose3d` yüzünden yalnız `backend/nose3d/` değişince sunucu yeniden yüklenir. Sadece
    `backend/app.py` değişirse yeniden yüklenmez → `nose3d/` içinde zararsız bir değişiklik de gönder (bkz. `config.py`
    başındaki not) ya da laptop ajanına `sudo systemctl restart nose-dev-api` dedirt. `backend/static/` (arayüz)
    değişiklikleri her istekte diskten okunduğu için anında canlıdır.
- Laptopa **SSH yok**. Komut gerekiyorsa laptoptaki Claude (laptop ajanı) aracılığıyla: kullanıcı mesajı oraya yapıştırır.
  (Mac'te `~/.ssh/nose_laptop` anahtarı var; laptopta SSH kurmak istenirse açık anahtar `nose-hackathon-mac` adıyla
  `~/.ssh/nose_laptop.pub`'da. Kullanıcı bunu istemedi.)

### Yayına alma akışı (çok önemli)
1. Mac'te değiştir → test → `git pull --rebase` → `git push origin main`.
2. Laptop ~20 sn içinde çeker; `nose3d/` değiştiyse sunucu kendini yeniden yükler (~5–10 sn).
3. **Test etmeden önce en az 30–40 sn bekle.** (Bu sabah bir ölçüm, kod laptopa inmeden alınıp yanlış raporlandı; bkz. §5.)
4. Denemeler için davranışı değiştirmeden **istek başına ayar**: `POST /reconstruct?mode=full&debug=1&cfg=ANAHTAR:DEĞER,...`
   - 0/1 anahtarlar: `FACE_SIL, EAR_FIT, HAIR, UV_ALIGN, PHOTOMETRIC, NECK_TAPER, NOSTRIL_DEEPEN, NOSE_SIL, NOSTRIL_FROM_BOTTOM`
   - Sayısal: `W_NOSE_SIL, NOSE_SIL_BASE_FRAC, NOSE_SIL_TOP_MM` (0–100)
   - `debug=1` → `/files/<job>/overlays/<görünüm>.jpg` (fotoğraf üstüne mesh) üretilir.

---

## 2. Bu oturumda yapılanlar (kronolojik)

| Saat | Commit | Ne yapıldı |
| --- | --- | --- |
| 06:26 | `31bc5c3`, `1f001d0` | Önceki hesaptan yarım kalan iş: burun araçları denetimi düzeltmeleri (kök alına atlamaz, glabella/üst dudak sızıntısı) + `docs/ARAC_DENETIM.md` + `frontend/scripts/audit_tools.ts` (sabit kişisel yol → `JOBS_DIR` ortam değişkeni). |
| 06:48 | `4e2b3da`, `fc975dc` | **Süre bütçesi** (`TIME_BUDGET_S`=420 sn): tam mod yavaşlarsa hızlı moda **düşmez**; profil ince ayarı %55'te kesilir, fotometrik %60'tan sonra başlamaz, doku her zaman yapılır, `meta.budget` + Türkçe uyarı. **Göz dokusu kuralı** (`TEX_EYE_MAX_ERR_PX`=5): kötü oturan ek/video karesi göz bölgesine katılmaz. Belgeler (assets/regions yok, hotspot adresi). |
| 07:07 | `b78bc92` | `W_NOSE_BOTTOM` (alttan fotoğrafta burun ağırlığı) ölçümle kötüleştirdi → varsayılan kapalı. Test düzeltmeleri. |
| 07:20–07:28 | `d3b9f4d`, `5ebd5a1`, `456ccaa`, `6f3327c` | **Burun silueti (`NOSE_SIL`)**: burun ofseti adımında burnun 45° fotoğraflardaki dış hattı kişi sınırına çekilir (önceden yüz siluet adımı burnu hiç kullanmıyordu). Kolumella tabanı/subnasale hariç (burun–dudak çukuru dolmasın). Varsayılan açık. |
| 07:46 | `e80ce07` | Burun silueti yalnız uç/alt burunda (**uçtan 12 mm yukarısı hariç**): kök hattı göz çukuruyla karışıp Kişi 1'de sırtı bozuyordu. |
| 07:56–07:59 | `9806d6c`, `48da9d4` | **Burun deliği fotoğraf modu (`NOSTRIL_FROM_BOTTOM`, varsayılan KAPALI)**: alttan fotoğraf varsa delik ağzı gerçek koyu alandan seçilir, delik içi dokusu alttan fotoğraftan. Ali'de delik örtüşmesi 0,58→0,75. Yalnız 1 kişide sınandığı ve kullanıcı "eski delik" dediği için kapalı. Analiz: agy (Gemini 4 Neon). |
| 08:10 | `c1afe2a` | `docs/BURUN_DOGRULAMA.md` + `tools/burun_degerlendirme/` (değerlendirme araçları). |
| 08:19–08:20 | `525f00b`, `0b56b6b`, `8b925b9` | **Yalnız videodan model**: eksik ön/sağ/sol çapraz videodan seçilir (≈0°, −40°, +40°); arayüzde video varsa fotoğraflar isteğe bağlı (alt ajan yaptı). `8b925b9`: VideoPick alan sırası hatası düzeltildi (~5 dk boyunca video yok sayılmıştı). |
| 08:31–08:36 | `cf25b92`, `db2a5dd`, `7190bba`, `6a5ce64` | **Arkadaşın PR'ları birleştirildi.** PR #4 (göz parıltısı, bölgesel yüzey parlaklığı, Yüzey ışığı anahtarı, kapalı boyun tabanı `close_neck`, `region_mat.png`) — alt ajan inceledi, canlıda sınandı. PR #3 (burun şablon kataloğu) — `Editor.tsx` çakışması çözüldü, katalog düğmesi "Süre detayı" ile üst üste biniyordu (düzeltildi), şablon seçimi modele bağlandı. GitHub'da #3 ve #4 "Merged". |
| 08:42 | `21b5310` | Burun doğrulama düzeltmesi (Ali gerçek değeri 0,98 mm), 18 mm kök kesmesi denemesi Kişi 1'i bozdu → 12 mm kaldı. |
| 08:55 | `1d3fdb4` | **Burun şablonları resimlere uyduruldu** (`frontend/src/lib/templateFit.ts`): sırt kemeri kişinin modelinde ölçülüp hedef aralığa çekilir; uç/uzunluk/genişlik resim tariflerine göre. Ali, Kişi 1, Kişi 3'te gri render ile şablon resimleriyle karşılaştırıldı. |
| 08:58–09:00 | `71064fc`, `a80ba36` | Şablon önizlemesi: `.webp` artık `image/webp` sunuluyor, resim yolu taban yola göre. Sunucu yeniden yüklemesi tetiklendi. |

Ayrıca: laptopta hotspot + otomatik dağıtım kuruldu (laptop ajanı yaptı), Windows güvenlik duvarı/portproxy ayarlandı.

---

## 3. Şu anki özellikler ve varsayılanlar (`backend/nose3d/config.py`)

| Ayar | Varsayılan | Not |
| --- | --- | --- |
| `NOSE_SIL` | **1** | 45° burun silueti. 3 kişide burnu gerçeğe yaklaştırdı (§5). |
| `W_NOSE_SIL` | 1.0 | 2.0 Ali'de biraz daha iyi ama tek kişiye uydurma riski. |
| `NOSE_SIL_BASE_FRAC` | 0.45 | Kolumella tabanı hariç oranı. |
| `NOSE_SIL_TOP_MM` | 12 | Uçtan bu kadar yukarısı (kök) hariç. 18 Kişi 1'i bozdu. |
| `NOSTRIL_FROM_BOTTOM` | **0** | Delik fotoğraf modu (yalnız Ali'de sınandı). |
| `W_NOSE_BOTTOM` | 1.0 (kapalı) | 2.0 kötüleştirdi. |
| `TEX_EYE_MAX_ERR_PX` | 5.0 | Kötü ek/video karesi göz dokusuna girmez. |
| `TIME_BUDGET_S` | 420 | Hızlı moda düşmeden ince ayarları kısaltır. |
| `PHOTOMETRIC` | 1 | (önceden vardı) |

Arayüz (frontend):
- **Burun şablonları** (sol altta "Burun şablonları" düğmesi): 6 stil (Dengeli, Düz profil, Yumuşak kavis, Kalkık uç,
  Belirgin sırt, İnce hat). Seçilince `fitTemplate` kişiye göre değer hesaplar → `applyPreset` (Geri al çalışır).
  Tanımlar: `frontend/src/ui/noseTemplates.ts`; çözücü: `frontend/src/lib/templateFit.ts`.
- **Yüzey ışığı anahtarı** (sağ altta, güneş simgesi / "Işık açık"): yalnız PR #4 sonrası üretilen modellerde etkin
  (`region_mat.png` gerekli). Eski modellerde pasif — beklenen davranış.
- **Yalnız video yükleme** destekleniyor.
- Klinik uyarı "Cerrahi sınırları zorluyor" burun–dudak açısı > 118° vb. olunca çıkar. **Not:** burun–dudak açısı ve
  Goode oranı ölçümleri gerçek FLAME kafalarda güvenilir değil (Kişi 3'te 60°, Kişi 1'de 133°). Kullanıcı bunun
  düzeltilmesini **istemedi** ("gerek yok").

Süreler (RTX 5060): 3 foto 20–25 sn, 6 foto ~52 sn, tüm foto + video 62–66 sn (60 sn hız hedefinin hemen üstü),
yalnız video ~35 sn.

---

## 4. Test verisi ve hazır modeller

Yüz fotoğrafları **git'e girmez** (`samples/`, `out/`, `jobs/` .gitignore'da). Mac'te:
- `samples/ali_raw/`: `z5` ön, `z1` sağ45, `z4` sol45, `tek` alttan, `z3`/`z6` profil, `z2` ense (kullanılmaz).
- `samples/kisi1_raw/` (Kişi 1, zorunlu kişi): `k2` ön, `k3` sağ45, `k11` sol45, `k6`/`k10` profil, `k4`,`k5`,`k1`,`k9` ek, `k7`,`k8` arka (kullanılmaz). Video yok.
- `samples/kisi3_raw/`: `p1` ön, `p5` sağ45, `p6` sol45, `p2`/`p4` profil, `p3` ense, `p7.mp4` video.
- Laptopta ayrıca `~/nose/samples/kisi1/` (video dahil eski set).
- `out/burun/`, `out/karsilastirma/`: karşılaştırma görselleri; `out/jobs/<id>/`: indirilmiş model geometrileri.
- **Hackathon bitince `samples/`, `out/` silinmeli** (gizlilik).

Faydalı modeller (24 saat saklanır; `http://192.168.137.1:8080/?job=<id>`):
| job_id | Ne |
| --- | --- |
| `6f438b9c80d8` | Ali, 6 foto, **güncel kod** (PR #4 sonrası, malzeme haritalı) — test için kullan |
| `4cafe0c26ebb` / `f6fe18bc8278` | Ali burun silueti kapalı / kök kesmesiz açık |
| `31001bd922d0` / `210ae9266c1f` | Kişi 1, 3 foto, siluet kapalı / açık (12 mm) |
| `eb16c2c39d6a` / `009e78e8ab17` | Kişi 1, tüm foto, kapalı / açık |
| `5a5d5a75488d` / `09d5415836ac` | Kişi 3, 3 foto, kapalı / açık |
| `5ba8fd05ed2b` / `95234f174d5d` | Kişi 3, foto+video / **yalnız video** |
| `883df40bfed5` / `c2719921459d` | Ali delik eski / delik fotoğraf modu |

---

## 5. Burun doğrulama sonuçları (özet — ayrıntı `docs/BURUN_DOGRULAMA.md`)

Yöntem: model fotoğrafın kendi kamerasından çizilip fotoğrafa bindirilir; burun dış hattı farkı mm (45°+90°).

| Kişi | Eski → yeni |
| --- | --- |
| Ali (6 foto) | 1,43 → **0,98 mm** |
| Kişi 1 (3 foto) | 0,66 → 0,64 mm; 3B'de uç −1,8 → −1,0 mm, kök/sırt korunuyor |
| Kişi 3 (3 foto) | 2,76 → **1,50 mm** (sol 45° 5,0 → 2,4) |
| Kişi 3 (tüm foto+video) | 1,44 → 1,21 mm |

Ders: **ölçmeden önce deploy'u bekle.** Ali için önce raporlanan 0,86 mm, kök kesmesi laptopa inmeden üretilmiş işe
aitti; doğrusu 0,98. GPU çalıştırmaları arası doğal gürültü ~0,07–0,09 mm (burun 3B).

---

## 6. Alt ajanlar / yardımcılar

- **Claude alt ajanları** (Agent aracı): frontend video-only (Sonnet), PR #4 backend incelemesi (Opus) bu oturumda kullanıldı.
- **agy CLI** (Antigravity) Mac'te kurulu: `agy -p "<istem>" --model gemini-4-neon-high --mode plan` (salt okuma için
  `--mode plan`). Modeller: `agy models` (gemini-4-neon-*, carbon, hydrogen, claude-opus/sonnet-5-5 …).
  **Gizlilik kuralı:** agy'ye (üçüncü taraf) **yüz fotoğrafı verilmez**; yalnız kod + yazılı tarif. Örnek rapor:
  `out/agy_burun_deligi.md`.

---

## 7. Değerlendirme araçları (`tools/burun_degerlendirme/`)

Kurulum (bir kez; venv'i repo dışında tutmak iyi olur):
```bash
python3 -m venv ~/burun_venv && ~/burun_venv/bin/pip install numpy pillow scipy
cd /Volumes/DevSSD/3d/tools/burun_degerlendirme
API=http://192.168.137.1:8080
~/burun_venv/bin/python -I nose_eval.py $API <job> /Volumes/DevSSD/3d/samples/ali_raw /Volumes/DevSSD/3d/out/burun front=z5.jpeg right45=z1.jpeg left45=z4.jpeg right90=z3.jpeg left90=z6.jpeg | python3 fmt.py
~/burun_venv/bin/python -I cmp_nose.py $API <eski> <yeni> <foto_klasörü> <çıktı.jpg> right45=... left45=...
~/burun_venv/bin/python -I nose3d_cmp.py $API <referans> <job1> <job2>     # aynı köşe sayısında
~/burun_venv/bin/python -I nostril_eval.py $API <alttan.jpg> <çıktı.jpg> <job1> <job2>
~/burun_venv/bin/python -I render_cmp.py $API <çıktı_klasörü> <etiket> <önce> <sonra>
```
Not: PR #4 sonrası boyun kapağı GLB köşe sayısını değiştirdi (20237 → 20265); eski/yeni modelleri 3B karşılaştırırken
yalnız ilk 5023 FLAME köşesini (vmap < 5023) kullan. Şablon görsel testi için frontend'den deformasyon dışa aktarma
yöntemi bu oturumda geçici betiklerle yapıldı (`frontend/scripts/audit_tools.ts` + `JOBS_DIR`).

---

## 8. Açık işler — öncelik sırasıyla

### 12:30 öncesi ZORUNLU
1. **Kişi 1 provası (güncel kodla):** laptopta `~/nose/samples/kisi1` (video dahil) veya Mac'teki `samples/kisi1_raw`
   ile tam mod; süre < 60 sn, model açılıyor, 12 burun aracı çalışıyor mu bak.
2. **Otomatik dağıtımı kapat** (test sırasında push gelirse Kişi 1 üretimi yarıda kesilir). Laptop ajanına:
   `sudo systemctl stop nose-autopull nose-dev-api && sudo systemctl start nose-api && curl -s localhost:8000/health`
   (8080 portproxy aynı kalır). Sonra Mac'ten `curl http://192.168.137.1:8080/health`.
3. **`git tag v1.0 && git push origin v1.0`** (son sağlam commit'te).
4. `docs/LAPTOP_DURUM.md` son durum satırı (laptop ajanı).

### İsteğe bağlı / sonra
- Tüm foto + video ile süre 62–66 sn → 60 sn altına (hız bonusu). Fikir: video kare sayısını 5 → 3, ya da video
  varken fotometrik iterasyonlarını azaltmak; önce ölç.
- `NOSTRIL_FROM_BOTTOM`: alttan fotoğraflı 2. bir kişide sınanırsa açılabilir (kullanıcı şimdilik eski delik istedi).
- PR #4 gözle kontrol (kornea parıltısı, Işık anahtarı aç/kapat, Pafta) — yeni üretilmiş modelde
  (`?job=6f438b9c80d8`). Yalnız dosya/geometri doğrulandı.
- Sunum (10 puan): hâlâ yok. Pro Sicht Deck bağlantısı mevcut (`create_presentation`). Bu belgedeki sayılar kullanılabilir.
- Hackathon sonrası: `samples/`, `out/` (yüz verisi) silinmeli; laptopta hotspot/portproxy/servisler eski haline.

### Kullanıcı tercihleri (bu oturumdan)
- Türkçe, sade anlatım; önce/sonra **görsel** karşılaştırma ister; değişiklikleri sayıyla kanıtlamayı sever.
- Genelleme önemli: tek kişiye göre ayar yapma, yeni ayar ≥2–3 kişide iyileştirmeden varsayılan olmasın.
- Kotayı verimli kullanmak için alt ajan (Claude veya agy) kullanılmasını ister.
- Burun ölçüm (burun–dudak açısı/Goode) düzeltmesi istemedi.
- Riskli işler önce ayrı dalda / `cfg` anahtarıyla, varsayılan kapalı denenir; ölçüm olumluysa açılır.

---

## 9. Hızlı başlangıç (yeni oturum için)

```bash
cd /Volumes/DevSSD/3d && git pull --rebase && git log --oneline -5
curl -s http://192.168.137.1:8080/health        # laptop sunucusu ayakta mı (Mac hotspot'a bağlı olmalı)
cd frontend && npx vitest run && npx tsc --noEmit -p .
```
Son commit bu dosya yazılırken: `a80ba36` (+ bu devir notu).
