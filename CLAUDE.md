# Fotoğraftan 3D Burun Simülasyonu — Hackathon Projesi

Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht), 5–6 Aralık 2026, 24 saat.
**Kod dondurma: 6 Aralık 12:30.** Test üretimi 12:30–13:00 (gizli set, Kişi 1 zorunlu, modeli 10 dk içinde çıkmalı).

Amaç: 3 telefon fotoğrafından (ön, sağ ~45°, sol ~45°) kişiye özgü, dokulu 3D kafa üretmek; burnu
12 araçla (6 temel + 6 ek) mm/derece cinsinden düzenlemek; öncesi/sonrasını 6 standart görünümde
karşılaştırmak; GLB + değişiklik JSON'u dışa aktarmak. Puanın %40'ı benzerlik (jüri gözle bakar).

## Mimari

```
frontend/  (Mac'ler)       React + Vite + Three.js (react-three-fiber). Yükleme, viewer, burun araçları,
                           karşılaştırma, ölçüm, pafta, dışa aktarma. Burun deformasyonu TAMAMEN tarayıcıda.
backend/   (GPU laptop)    Python 3.10 + PyTorch cu128 + nvdiffrast + MediaPipe + FastAPI. WSL2 Ubuntu,
                           RTX 5060 8 GB. Fotoğraftan dokulu FLAME kafa üretir.
                           (Burun bölgesi: sunucu her iş için regions.json → nose_mask gönderir; 12 aracın
                           ağırlıkları tarayıcıda frontend/src/lib/nose.ts içinde hesaplanır. assets/regions/ yok.)
backend/assets/flame/      FLAME dosyaları — LİSANS gereği git'e KONMAZ (.gitignore).
setup/                     Kurulum betikleri (wsl_setup.sh, check_gpu.py).
docs/                      Görev listeleri ve durum kayıtları.
```

Backend akışı (hedef toplam < 60 sn, RTX 5060):
1. Kalite kontrolü (MediaPipe, yaw, bulanıklık) → 2. 478 landmark + MediaPipe segmentasyon →
3. Çok-görüşlü FLAME landmark fitting → 4. Profil + tüm yüz siluet ince ayarı, kulak hizalama, saç hacmi →
5. Burun/göz kapağı vertex ofseti (Laplacian düzgünlük) → 6. UV doku izdüşümü + harmanlama → 7. GLB + regions.

İki mod: `mode=fast` (yalnız landmark fitting, render yok, < 15 sn — YEDEK, asla sıfır çıktı verme)
ve `mode=full`. full hata verirse otomatik fast'e düşer. Burun 45° siluetiyle de oturtulur (`NOSE_SIL`, varsayılan açık). Süre bütçesi (`NOSE_TIME_BUDGET_S`, varsayılan 420 sn)
aşılırsa fast'e düşülmez: profil ince ayarı kesilir, fotometrik ayar atlanır, doku yine üretilir.

**Arayüz şartnamesi:** `docs/ARAYUZ.md` (organizasyonun örnek sunumundaki "Araçlar" ekranı birebir referans).

## API sözleşmesi (backend ↔ frontend) — değiştirmeden önce iki taraf anlaşmalı

- `GET /health` → `{"ok": true, "gpu": "<ad>"}`
- `POST /reconstruct?mode=full|fast` (multipart): `front`, `right45`, `left45` zorunlu;
  `right90`, `left90`, `bottom`, `video` ve tekrarlı `extra` (0–12 ek fotoğraf) opsiyonel.
  Yanıt: `{"job_id", "mode_used", "glb_url", "regions_url", "vmap_url", "timings": {"<aşama>": sn, "total": sn},
  "warnings": ["Türkçe metin"], "errors_px": {"<görünüm>": px}}`.
  Kullanıcı hatası (yüz yok, eksik foto): HTTP 422 `{"error": "Türkçe mesaj", "warnings": [...]}`.
- `GET /files/{job_id}/vmap.json` → GLB vertex i'nin FLAME vertex indeksi (UV dikişleri yüzünden GLB'de vertex çoğalır;
  burun araçları FLAME indeksine göre hesaplanıp vmap ile dağıtılır). UV yoksa birim eşleme.
- `GET /files/{job_id}/head.glb` → doku gömülü GLB (kanonik çerçeve, metre birimi)
- `GET /files/{job_id}/regions.json` → burun bölge ağırlıkları (format aşağıda)
- CORS açık (frontend farklı makinede çalışır).

Koordinat çerçevesi: FLAME kanonik, **metre**; y yukarı, z ileri (yüzün baktığı yön), x yatay.
GLB'deki vertex sırası FLAME topolojisi ile aynı kalır (subdivision yapılırsa regions.json yeniden üretilir).

`regions.json`:
```json
{"dorsal_hump": {"indices": [..], "weights": [..], "dir": "anterior|lateral|vertical|rotate|length|symmetry",
                 "pivot": [x, y, z], "unit": "mm|deg|pct", "min": -4, "max": 2, "view": "profile|front|bottom"}}
```

## Kurallar

- Ücretli/kapalı 3D üretim API'leri YASAK. Açık modeller serbest; her modelin lisansı README tablosuna.
- Yüz fotoğrafları, FLAME dosyaları ve model ağırlıkları asla commit edilmez. İş bitince job klasörü silinir.
- Önce 12 "Must" (F1–F12) uçtan uca çalışsın, sonra bonus.
- Hata mesajları kullanıcıya Türkçe ve teknik olmayan dilde.

## Ekip ve koordinasyon (aynı repo, main dalı)

- **GPU laptop ajanı** yalnızca `backend/`, `setup/`, `docs/LAPTOP_DURUM.md` dosyalarına dokunur.
  Görev listesi: `docs/LAPTOP_GOREVLERI.md`.
- **Mac tarafı** `frontend/` üzerinde çalışır (backend kodunu da Mac yazar; laptop `docs/CALISTIR.md` kuyruğunu çalıştırır).
- Ortak dosyalar (bu dosya, README) için küçük ve ayrı commit.
- Her push'tan önce `git pull --rebase`. Küçük ve sık commit.
- Takıldığın yeri ve ölçtüğün süreleri `docs/LAPTOP_DURUM.md`'ye yaz ve push'la; diğer taraf oradan okur.
