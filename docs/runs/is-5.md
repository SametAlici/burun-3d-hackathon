# İş 5 — Uçtan uca hızlı mod (dokulu)

- Tarih: 2026-12-05 17:27
- Durum: **TAMAM**

## `python scripts/run_folder.py ../samples/kisi1 --mode fast`
- Çalıştırma 1: `fit_fast 4.95 sn`, toplam `6.92 sn`
- Çalıştırma 2: `fit_fast 2.89 sn`, toplam `5.44 sn`

```json
{
 "mode_used": "fast",
 "timings": {
  "load": 0.057,
  "landmarks": 0.018,
  "video": 0.698,
  "fit": 2.889,
  "texture": 0.245,
  "export": 1.483,
  "total": 5.44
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

## Not
- Beklenen eşikler sağlandı (`fit = 2.89 sn < 15 sn`, tüm `errors_px` `2.45–4.96 px < 8 px`, `textured: true`).
- Çıktılar `/home/yaren/nose/out/run/kisi1/` altında (`overlays/`, `texture.png`, `head.glb` — commit edilmedi).
