# Burun Gerçeklik Doğrulaması (6 Aralık 2026, sabah)

Yöntem: Model her fotoğrafın **kendi kamerasından** (meta.json `cameras`) yazılımsal olarak çizilip fotoğrafın üstüne
bindirildi; burun bölgesinin satırlarında modelin dış hattı ile fotoğraftaki kişi sınırı arasındaki fark **mm** olarak
ölçüldü (45° ve 90° görünümler). Ek olarak aynı topolojili modeller burun çevresine katı hizalanıp burun noktaları 3B
karşılaştırıldı. Araçlar: `tools/burun_degerlendirme/` (yüz fotoğrafı repoya girmez; fotoğraflar `samples/` altında).

## Bulgu

- Profil (90°) burun hattı zaten iyiydi (0,5–1 mm), ama **45°'de burun ucu ve alt kısmı 1,5–5 mm geride** kalıyordu
  (burun basık/az çıkık görünüyordu).
- Neden: yüz siluet adımı (`FACE_SIL`) burun noktalarını bilerek dışarıda bırakıyordu; burun biçimi yalnız landmark +
  profil orta çizgisinden geliyordu, 45° fotoğraftaki burun dış hattı hiç kullanılmıyordu.

## Çözüm: `NOSE_SIL` (varsayılan AÇIK)

`fit_profile.refine_with_profiles` 3. aşamasında (burun ofseti D serbest) burnun 45° fotoğraflardaki dış hattı kişi
sınırına çekilir (`contour_loss`, |yaw| 20–75° görünümler). İki sınır:
- Kolumella tabanı/subnasale (orta hat, alt %45) hariç → burun–dudak çukuru dolmasın (ilk denemede 3–5 mm doluyordu).
- Uçtan 12 mm yukarısı (kök/üst sırt) hariç → 45°'de kök hattı göz çukuruyla karışıp sırtı bozuyordu (Kişi 1'de 2,1→3,4 mm).

Ayarlar: `NOSE_SIL`, `W_NOSE_SIL` (1,0), `NOSE_SIL_BASE_FRAC` (0,45), `NOSE_SIL_TOP_MM` (12); hepsi istek başına
`?cfg=NOSE_SIL:0,W_NOSE_SIL:2` gibi denenebilir.

| Kişi / çekim | Burun hattı sapması (ort., 45°+90°) eski → yeni | Not |
| --- | --- | --- |
| Ali, 6 foto (ön, 2×45°, 2×profil, alttan) | 1,43 → **0,98 mm** | profil 0,56/0,70 → 0,41/0,62 (kök kesmesi olmadan 0,86) |
| Kişi 1, 3 foto (ön + 2×45°) | 0,66 → **0,64 mm** | 3B: uç −1,8 → −1,0 mm, kök/sırt değişmedi |
| Kişi 3, 3 foto (WhatsApp, 900×1600) | 2,76 → **1,50 mm** | sol 45° 5,0 → 2,4 mm |
| Kişi 3, tüm foto + video | 1,44 → **1,21 mm** | 3B (3 foto vs en iyi): 2,43 → 1,71 mm |

Süre etkisi: +1–3 sn. Hizalama (errors_px) değişimi ±0,3 px.

## Denenip varsayılan yapılmayanlar

- `NOSE_SIL_TOP_MM=18` (kök kesmesi daha yukarıda): Ali 0,98 → 0,91 mm ama Kişi 1'de kök/sırt 2,25 → 2,65–2,83 mm
  kötüleşti (test günü zorunlu kişi) → 12 mm kaldı. Not: ilk raporlanan Ali 0,86 mm, kök kesmesi laptopa inmeden
  üretilmiş bir işe aitti; doğru değer 0,98 mm.

- `W_NOSE_BOTTOM=2` (alttan fotoğrafta burun landmark ağırlığı): Ali'de tüm görünümleri 0,1–0,4 px kötüleştirdi → kapalı.
- `W_NOSE_SIL=2`: Ali'de ortalama 0,06 mm daha iyi ama profil yerel sapması arttı; tek kişiye uydurma riski → 1,0.
- `NOSTRIL_FROM_BOTTOM` (delik ağzı + delik içi dokusu alttan fotoğraftan): Ali'de delik örtüşmesi (IoU) 0,58 → 0,75,
  delikler halka yerine gerçek koyu açıklık. **Yalnız 1 kişide sınandı → kapalı** (alttan fotoğraflı ikinci kişide
  doğrulanınca açılabilir; `?cfg=NOSTRIL_FROM_BOTTOM:1`). Analiz: agy (Gemini 4 Neon) raporu.

## Açık kalanlar

- Kişi 3'te 45° burun hattı hâlâ ~2,4 mm (kök/sırt bölgesi; NOSE_SIL bilerek dokunmuyor).
- Tüm foto + video ile Kişi 3 süresi 62 sn (60 sn hız hedefinin hemen üstü).
