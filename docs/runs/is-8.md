# İş 8 — Gerçek kişi: WhatsApp dosyalarından uçtan uca (video dahil)

- Tarih: 2026-12-05 17:27
- Durum: **TAMAM**

## `prepare_samples.py /mnt/c/nose_foto/kisi1_raw ../samples/kisi1`
*(Masaüstündeki 6 WhatsApp JPEG + 1 MP4 dosyası `C:\nose_foto\kisi1_raw\` klasörüne taşındı ve sınıflandırıldı.)*

```text
dosya                                          yüz     yaw  pitch  netlik
hatsApp Image 2026-12-05 at 17.24.37 (1).jpeg  YOK    +0.0   +0.0     0.0
hatsApp Image 2026-12-05 at 17.24.37 (2).jpeg  YOK    +0.0   +0.0     0.0
WhatsApp Image 2026-12-05 at 17.24.37.jpeg     var    +3.4  -49.2   246.2
hatsApp Image 2026-12-05 at 17.24.38 (1).jpeg  var   +32.7   +0.4   240.1
hatsApp Image 2026-12-05 at 17.24.38 (2).jpeg  var   -35.3   +1.6   305.1
WhatsApp Image 2026-12-05 at 17.24.38.jpeg     YOK    +0.0   +0.0     0.0
→ right45  = WhatsApp Image 2026-12-05 at 17.24.38 (2).jpeg
→ left45   = WhatsApp Image 2026-12-05 at 17.24.38 (1).jpeg
→ video    = WhatsApp Video 2026-12-05 at 17.24.37.mp4
atlanan (yüz yok / alttan / fazlalık): WhatsApp Image 2026-12-05 at 17.24.37 (1).jpeg, WhatsApp Image 2026-12-05 at 17.24.37 (2).jpeg, WhatsApp Image 2026-12-05 at 17.24.37.jpeg, WhatsApp Image 2026-12-05 at 17.24.38.jpeg
UYARI: front bulunamadı (video var: ön kare videodan alınacak)
hazır: ../samples/kisi1
```

## `python scripts/run_folder.py ../samples/kisi1 --mode full`
- Çalıştırma 1: `fit_fast 3.94 sn`, toplam `5.38 sn`
- Çalıştırma 2: `fit_fast 2.79 sn`, toplam `4.39 sn`
- Video'dan çıkarılan görünümler (`video_views`): **6** (`front` + 5 ek açı: `video_146`, `video_315`, `video_303`, `video_281`, `video_78`; toplam 8 görünüm)

```json
{
 "mode_used": "fast",
 "timings": {
  "load": 0.06,
  "landmarks": 0.019,
  "video": 0.699,
  "fit": 2.788,
  "texture": 0.266,
  "export": 0.512,
  "total": 4.392
 },
 "warnings": [
  "Ön fotoğraf videodan alındı."
 ],
 "errors_px": {
  "right45": 3.94,
  "left45": 3.08,
  "front": 2.72,
  "video_146": 4.34,
  "video_315": 4.96,
  "video_303": 3.94,
  "video_281": 3.06,
  "video_78": 2.45
 },
 "yaw": {
  "right45": -35.3,
  "left45": 32.7,
  "front": 0.6,
  "video_146": -59.5,
  "video_315": 55.3,
  "video_303": 39.9,
  "video_281": 18.0,
  "video_78": -12.3
 },
 "n_verts_glb": 5118,
 "textured": true,
 "texture_coverage": {
  "right45": 0.313,
  "left45": 0.314,
  "front": 0.285,
  "video_146": 0.298,
  "video_315": 0.296,
  "video_303": 0.314,
  "video_281": 0.321,
  "video_78": 0.295
 }
}
```

## API Sunucusu (`nose-api.service` yeniden başlatıldı + `/reconstruct?mode=full`)
```json
{"job_id":"cb74b97f9e29","mode_used":"fast","glb_url":"/files/cb74b97f9e29/head.glb","regions_url":"/files/cb74b97f9e29/regions.json","vmap_url":"/files/cb74b97f9e29/vmap.json","timings":{"load":0.071,"landmarks":0.028,"video":0.718,"fit":5.027,"texture":0.408,"export":0.255,"total":6.506},"warnings":["Ön fotoğraf videodan alındı."],"errors_px":{"right45":3.94,"left45":3.08,"front":2.72,"video_146":4.34,"video_315":4.96,"video_303":3.94,"video_281":3.06,"video_78":2.45}}
```

## Doğrulama Özeti
- `textured`: `true` (`out/run/kisi1/texture.png` 1016 KB, `head.glb` 1.3 MB)
- `video_views`: 6 (`>= 3`)
- `errors_px`: `2.45–4.96 px` (`< 10 px`)
- Toplam süre: `4.39 sn` (`run_folder`), `6.51 sn` (API `/reconstruct`) (`< 60 sn`)
- Canlı önizleme URL'si: `http://127.0.0.1:8000/?job=cb74b97f9e29` (veya `http://localhost:8000/?job=cb74b97f9e29`)
