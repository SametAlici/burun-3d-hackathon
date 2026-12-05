# 3B Kafa Rekonstrüksiyon İncelemesi (Kod Dondurma Öncesi)

**İncelenen işler (5 kişi):** Kişi 1 (`41e0db3e61eb`), Kişi 2 (`1157f2734ae9`), Kişi 3 (`2be574d78bfd`), Kişi 4 (`b971463b8df7`), Kişi 5 (`34a5adfb4176`).
Her model, fotoğraf kameralarından `[gerçek | model | %50 bindirme + siluet]` ve sabit kamera (`prof_right/left`, `low34_right/left`, `bottom_fix`; dokulu + kil) olarak CPU z-buffer rasterizer ile üretilip gözle incelendi. **Not:** Burun sırtı çökmesi düzeltmesi başarılı; 5 kişide de ±90° burun sırtı profili **2,56–3,02 px (~1,0–1,5 mm)** içinde (Kişi 5 `left90` 3,93 px). Aşağıdaki sorunlar **görsel etkiye göre** sıralanmıştır.

---

## 1. [KRİTİK] Çene Altı "Gıdı" (Submental Sarkma + Çift Gölge)

**Gözlem ve ölçümler:** Sabit kamera kil (`clay`) renderları sorunun öncelikle **geometrik** olduğunu kanıtlıyor (FLAME şablonunun çene–boğaz arası dışbükey kesesi aynen kalmış).
- **Kişi 3:** Gerçek çene altı düz ve keskin; model silueti `right90`'da **14,8 px (6,6 mm)** dikey / **48 px (21,4 mm)** yatay, `left90`'da **12,6 px (5,7 mm)** aşağı/öne taşıyor.
- **Kişi 5:** `right90`'da **9,2 px (4,8 mm)** dikey / **16 px (8,4 mm)** yatay taşma; 3B orta hatta burun ucundan `-90..-100 mm` aşağıda boğaza göre **+18,5 mm** öne çıkan "gıdı rafı" belirgin.
- **Kişi 1 / 2 / 4:** `kisi1/right90` **16,2 px (7,0 mm)**, `kisi2/left90` **15,6 px (6,6 mm)**, `kisi4/right90` **6,4 px (3,2 mm)** taşma; tümünde düşük 3/4 bakışta yuvarlak çene altı kesesi oluşuyor.

**Kök nedenler (boru hattımızda):**
1. `backend/nose3d/segment.py:profile_edge` (st. 206–216): Her `y` satırında yalnız en ön tek `x` alınır ve `face_bottom`'da kesilir → çene altındaki **yatay** submental çizgi hiç örneklenmez.
2. `backend/nose3d/fit_profile.py:face_offset_weights` (st. 224–237): `neck` maskesi `outer` sayılıp `falloff_hops=3` ile sıfırlanır → çene altı / submental köşelerin ofset ağırlığı `0–0,3`'e kilitlenir; `contour_loss` üst boynu hiç çekmez.
3. `backend/nose3d/neck.py:taper_neck` (st. 36–41, 521, 648–680): `BLEND_START_M = 0.030` yüzünden çeneden ilk **3 cm'ye hiç dokunmaz**, `y`'yi asla yukarı çekmez ve `_measure_front_neck_rx` (st. 521) iki yanda saf `BG` aradığı için yaka/saç değen **5/5 kişide `used_photo=False`** dönmüş (FLAME'in 78–83 mm kalın boyun yarıçapı korunmuş).
4. `frontend/src/lib/head.ts:photoMaterial` (st. 141–155): Üstten gelen ışık `pl = normalize(vec3(-0.45, 0.55, 0.70))` aşağı bakan submental yüzeyi (`pn.y < 0`) ekstra karartıp dokudaki gerçek gölgeyle **çift gölge** ("çift çene" bandı) oluşturur.

**Düşük riskli düzeltme (< 45 dk):**
- **Backend (`neck.py`):** Profil (`right90`/`left90`) `seg == BG` maskesiyle çene ucu arkasındaki (`z < chin_z - 6mm`, `y < chin_y + 5mm`, `lips`/`nose` hariç) dışarı taşan submental + ön boyun köşelerini arka plan sınırına kadar `+y` ve `-z` yönünde çek (maks 10 mm, 4 halka Laplacian yumuşatma). Ayrıca `BLEND_START_M = 0.015` yap ve st. 521'de komşu sınıf olarak `BG` yanında `CLOTHES`'a da izin ver.
- **Frontend (`frontend/src/lib/head.ts:photoMaterial`):** Aşağı bakan normalde yapay gölgeyi frenle:
```glsl
// head.ts photoMaterial (ndl hesabından hemen sonra)
float underChin = smoothstep(-0.15, -0.55, pn.y);
ndl = mix(ndl, max(ndl, -0.10), underChin * 0.75);
```
```python
# neck.py — trim_submental_from_profiles(verts, faces, masks, views, cameras)
sub_zone = (verts[:, 1] < chin_y + 0.005) & (verts[:, 2] < chin_z - 0.006) & ~protect_lips_nose
for v_prof in profile_views:                          # right90, left90 (seg == BG net)
    bg = (v_prof.seg == BG)
    dt_in = cv2.distanceTransform(bg.astype(np.uint8), cv2.DIST_L2, 5)
    uv = project_points(verts[sub_zone], cameras[v_prof.slot])
    over_px = dt_in[v_i, u_i]                         # >0 ise model arka plana taşmış
    # Görüntüde içe doğru (-facing, -v_img) yönünü 3B (+y, -z)'ye projekte et, maks 10 mm
    pull_m = np.clip(over_px / px_per_m, 0.0, 0.010)
    disp[sub_zone] += pull_m[:, None] * dir_up_back   # iki profilin min/medyanı + 5x Laplacian
```

---

## 2. [KRİTİK] Kulaklar: Asimetri, Yanlış Yükseklik, Çift Kulak Hayaleti ve Yapışıklık

**Gözlem ve ölçümler:**
- **Sağ–sol asimetri:** Kişi 5 sol `[0, -2,14, 0]` vs sağ `[-0,12, -6,14, -9,37] mm` (**9,4 mm Z, 4,0 mm Y fark**); Kişi 4 sol `[-0,62, -5,47, +1,75]` vs sağ `[+4,87, -9,47, +8,54] mm` (**6,8 mm Z, 4,0 mm Y fark**, önden/alttan yalnız sol kulak görünür); Kişi 1 **8,7 mm Z, 4,0 mm Y fark**.
- **Aşırı yukarı kayma:** Kişi 3 sol `+10,0 mm`, sağ `+14,0 mm` yukarı fırlamış → `front_cmp.jpg`'de kulak silueti gerçek kulağın **~25–30 px (~12 mm)** üstünde beyaz duvara taşıyor.
- **Algılama başarısızlığı ve yapışıklık:** Kişi 2 her iki 90° profilde `kulak-bulunamadi` (`shift=[0,0,0]`, `rot=1,4°/2,6°`); Kişi 5 `bottom`'da gerçek kulaklar modelin **73–88 px (23–28 mm)** dışında kalıyor. Tüm profillerde 3B kulak arkasında **çift kulak çizgisi** (Kişi 2 `left90` kulak üstünde zikzak cilt yaması) var.

**Kök nedenler:**
1. `backend/nose3d/ear_fit.py:_fit_ears_raw` (st. 1740) ve `_symmetrize_ears` (st. 1781–1795): Profil algılaması başarısız olup (`prof_ok=False`, `shift=[0,0,0]`) yalnız çıkıntı açısı çalıştığında bile `ok=True` yazılıyor! `_symmetrize_ears` iki kulağı da bulunmuş sanıp **aynalamıyor** (Kişi 5'teki 9,4 mm Z farkı). Ayrıca simetri yalnız `dy`'yi kısıtlıyor; `dz`, `scale` ve `rot` tamamen serbest.
2. `backend/nose3d/ear_fit.py:_detect_ear_behind_sideburn` (st. 913): `band = (sb > b_hi + 0.45*h) & (sb < b_hi + 1.1*h)` → şakakta saç olan herkeste `< 30` cilt pikseli kalıp **`yan4` ile düşüyor** (5 kişide 6/10 profil kulağı kaçmış).
3. `front` görünümünde kulak yüksekliği (`y`) için doğrulama yok → Kişi 3'teki `+14 mm` yanlış yukarı kayma yakalanmıyor; `MAX_APPLY_SHIFT_MM = 15 mm` dikeyde çok geniş.

**Düşük riskli düzeltme (< 35 dk):**
```python
# ear_fit.py — 1) info[side]["prof_ok"] = bool(prof_ok) kaydet; _symmetrize_ears içinde:
sL = np.array(L["shift_mm"]) if L.get("prof_ok") else None
sR = np.array(R["shift_mm"]) if R.get("prof_ok") else None
# Tek taraf prof_ok ise (-x, y, z) + (scale_h, scale_w) karşı kulağa tam aynala.
# İki taraf da prof_ok ise: |dy| <= 3.0 mm VE |dz| <= 4.0 mm'ye orta noktaya çek;
# dikey kaymayı |shift_y| <= 7.0 mm ile sınırla (front seg'de üstü BG ise 0'a çek).
# 2) _detect_ear_behind_sideburn st. 913: band = (sb > b_hi + 0.20*h) & (sb < b_hi + 0.90*h), min_px=15
```
*Belirsizlik notu:* Kişi 2 `left90` kulak üstündeki zikzak yama, `ear_fit` başarısızlığı + `texture.py:EAR_WTA` geçiş sınırının saç/cilt kenarına denk gelmesinden kaynaklanıyor olabilir; kulak doğru oturunca büyük ölçüde azalacaktır, kalırsa `texture.py` st. 681'de kulak cilt maskesi erozyonunu `5×5 → 3×3` yapmak gerekir.

---

## 3. [YÜKSEK] Burun: Sırt Profili İyi, Alttan Bakışta Uç Projeksiyonu ve Burun Delikleri Zayıf

**Gözlem ve ölçümler:**
- **Başarı:** ±90° profillerde burun sırtı ve ucu 5 kişide de gerçeğe çok yakın (`profile_err_px`: **2,56–3,02 px**).
- **Eksikler (`bottom_cmp.jpg`):**
  - `bottom` landmark hatası tüm slotların en kötüsü: **Kişi 2: 6,88 px**, **Kişi 5: 6,85 px**, **Kişi 3: 6,42 px** (`front`: 1,5–2,3 px). Kişi 5 ve Kişi 3'te gerçek burun ucu alttan bakışta modelden **~8–14 px (~3–4 mm)** daha sivri/çıkıntılı.
  - **Burun delikleri:** Kişi 5, 3, 2'de gerçek uzun/damla biçimli delikler yerine modelde **küçük, yuvarlak/sıkışmış koyu lekeler** ve etrafında ten rengi silinme izi (Kişi 5 `bottom_cmp.jpg`, `right45_cmp.jpg` sağ kanatta halka artefaktı) var.

**Kök nedenler:**
1. `backend/nose3d/texture.py:clean_nostril_blobs` (st. 310–405, 851–869): Gerçek kişinin burun delikleri FLAME'in sığ şablon çukurundan (`ao < 0.75`) daha büyük; `clean_nostril_blobs` **gerçek burun deliğini "açık yüzeydeki koyu leke" sanıp ten rengiyle siliyor**, sonra `NOSE_AO` yalnız FLAME'in minik geometrik çukurunu koyulaştırıyor!
2. `backend/nose3d/nostril.py:deepen_nostrils` (st. 14, 122–127): FLAME delik çukuru 1–2 halka derin olduğu için `t = hops / 2.0 → w = 0.5`; **5/5 kişide derinlik `1,75 mm`'de takılmış** (hedef 3,5 mm'nin yarısı).
3. `fit_fast.py` / `fit_profile.py`: FLAME embedding'de yalnız **12 burun landmark'ı** var (`nose_landmarks=12`) ve `bottom` görünümüne burun için ek ağırlık verilmiyor (`W_NOSE=3.0` tüm açılarda eşit).

**Düşük riskli düzeltme (< 20 dk):**
```python
# 1) texture.py st. 851: alttan fotoğraf varsa gerçek delikleri silme!
if NOSTRIL_CLEAN and tip_y is not None and ("bottom" not in slots):
    tex = clean_nostril_blobs(...)
# Alttan fotoğraf varken NOSE_AO karartmasını yumuşat (a = 0.50 * k yerine 0.92 * k)
# 2) nostril.py st. 122: t = np.clip(hops / 1.0, 0, 1)  # kenar (hops=0) sabit, içte tam 3.5 mm
# 3) fit_profile.py lm_loss: bottom slotu için NOSE_MP_IDX ağırlığını 2.0x çarp (yalnız burun)
```

---

## 4. [ORTA] Diğer Gerçekçilik Sorunları

1. **Kafatası arkası taşması ve saç tepesi kesilmesi (`backend/nose3d/hair.py`, st. 21–24):**
   - Kişi 3 (kısa saç) `right90`'da model kafatası gerçek başın **60 px (26,8 mm)** arkasına taşıyor (Kişi 4 `right90`: **55 px / 27,1 mm**), çünkü `MIN_HAIR = -0.006` (-6 mm) içeri çekmeyi sınırlıyor.
   - Kişi 5 `front`'ta saç tepesi **48 px (24,9 mm)** kısa kalıyor (`median=31,3 mm`), çünkü `CAP_TOP = 0.022` (22 mm).
   - **Düzeltme (5 dk):** `MIN_HAIR = -0.025`, `CAP_TOP = 0.032` (yan `CAP_SIDE = 0.008` aynen kalsın).
2. **Doku hayaletleri ve yaka/kolye sızıntısı (`backend/nose3d/texture.py` + `pipeline.py`):**
   - Kişi 3 `right45` sağ kaşta hafif çift kaş (`extra_1` 7,43 px hatayla dokuya katılmış); Kişi 1 göz akı/irisi video karelerinden grileşmiş; Kişi 4 boyunda kolye/siyah askı izi ve ense üstünde beyaz UV dikiş çizgisi.
   - **Düzeltme (15 dk):** `pipeline.py` st. 519'da `e > 5.5 px` olan `extra`/`video` karelerinin göz/kaş doku ağırlığını `0` (veya `0.2×`) yap; `texture.py` st. 687'de `CLOTHES` dışlama erozyonunu `9×9`'a çıkar.
3. **Açık ağızın diğer açılara sızması (Kişi 1 `front.jpg` → `fit_fast.py`):**
   - Kişi 1'in `front.jpg`'sinde ağız hafif aralık olduğu için ortak `jaw` (`[0,025, -0,006, 0,027]`) kapalı ağızlı `right45`'te de ağzı açık bırakıyor. *Düşük riskli önlem:* `config.W_JAW` (`20.0`) kalsın ama `front` dışı kapalı görünümlerde tutarlılık için dudak açılma medyanı küçükse `jaw[0]`'ı `0.015` ile sınırla (emin değiliz: bilinçli açık ağızlı tek testte gerekebilir, düşük öncelik).

---

## Uygulama Öncelik Sırası (12:30 Öncesi ~1,5 Saat Bütçe)

1. **`neck.py` submental profil kırpma + `head.ts` çene altı ışık yumuşatma** (~45 dk) → Kişi 5 & 3 "gıdı" şikayetini doğrudan çözer.
2. **`ear_fit.py` `prof_ok` simetri düzeltmesi + `yan4` bant gevşetme + `|dy|/|dz|` limiti** (~30 dk) → Kulak asimetrisi ve yukarı fırlamayı keser.
3. **`texture.py` `bottom` varsa `NOSTRIL_CLEAN` kapatma + `nostril.py` tam derinlik + `hair.py` 2 sabit** (~20 dk) → Alttan burun/delik ve kafa arkası silueti anında temizlenir.

---

## Üretilen Karşılaştırma Görselleri (36 dosya)

Kök dizin: `/private/tmp/claude-501/-Users-sametalici--claude-spares-spare-N8nG6z/8354cada-cf60-4260-b01a-7f475916f782/scratchpad/review/renders/`
- `kisi1/`: `front_cmp.jpg`, `right45_cmp.jpg`, `left45_cmp.jpg`, `right90_cmp.jpg`, `left90_cmp.jpg`, `fixed_views.jpg`
- `kisi2/`: `front_cmp.jpg`, `right45_cmp.jpg`, `left45_cmp.jpg`, `right90_cmp.jpg`, `left90_cmp.jpg`, `bottom_cmp.jpg`, `fixed_views.jpg`
- `kisi3/`: `front_cmp.jpg`, `right45_cmp.jpg`, `left45_cmp.jpg`, `right90_cmp.jpg`, `left90_cmp.jpg`, `bottom_cmp.jpg`, `extra_1_cmp.jpg`, `fixed_views.jpg`
- `kisi4/`: `front_cmp.jpg`, `right45_cmp.jpg`, `left45_cmp.jpg`, `right90_cmp.jpg`, `left90_cmp.jpg`, `bottom_cmp.jpg`, `extra_1_cmp.jpg`, `fixed_views.jpg`
- `kisi5/`: `front_cmp.jpg`, `right45_cmp.jpg`, `left45_cmp.jpg`, `right90_cmp.jpg`, `left90_cmp.jpg`, `bottom_cmp.jpg`, `fixed_views.jpg`
- Yardımcı betikler/ölçümler: `../render_review.py`, `../measure.py`, `../measurements.json`, `manifest.json`
