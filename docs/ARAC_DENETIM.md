# 12 Burun Düzenleme Aracının Sayısal Denetimi ve Raporu

**Tarih:** 6 Aralık 2026  
**Kapsam:** Tarayıcı içi burun deformasyon motoru (`frontend/src/lib/nose.ts`, `frontend/src/lib/head.ts`, `frontend/src/lib/measure.ts`) ve sunucudan gelen `regions.json` / `vmap.json` / `subdiv.json` akışı.  
**Test edilen gerçek modeller (5 kişi, 404 yok):**

| Kişi | İş Kimliği (`job_id`) | FLAME Taban Noktası | Alt Bölümlenmiş Nokta | GLB Noktası | `nose_mask` Noktası |
| --- | --- | ---: | ---: | ---: | ---: |
| Kişi 1 | `638f6adcee9a` | 5.023 | 20.047 | 20.237 | 379 |
| Kişi 2 | `a9c023f175cc` | 5.023 | 20.047 | 20.237 | 379 |
| Kişi 3 | `7edb499171e6` | 5.023 | 20.047 | 20.237 | 379 |
| Kişi 7 | `9c90b7354bda` | 5.023 | 20.047 | 20.237 | 379 |
| Kişi 8 | `6fedd6a3f57b` | 5.023 | 20.047 | 20.237 | 379 |

---

## 1. Teknik Olmayan Özet

Kullanıcı şikâyeti **%100 haklı ve gerçek bir yazılım hatasından kaynaklanıyordu**:

1. **Burun kökü (`radix`) +3 mm yapıldığında neden alın öne çıkıyordu?**  
   Anatomik olarak burun kökü (**nasion**), iki gözün tam arasındaki en derin çukurdur; bu aracı oynatırken **alın kesinlikle hareket etmemeli**, kaşlar arası (**glabella**) ise sabit kalmalı (en fazla ihmal edilebilir geçiş).  
   Gerçek 5 kafa üzerinde yaptığımız ölçümlerde iki ayrı hata saptandı:
   - **Kritik hata (5 kişiden 2'sinde — Kişi 3 ve Kişi 8):** Kod, burun kökünü ararken ucun 25–60 mm yukarısındaki **en gerideki** noktayı alıyordu. Alnı geriye eğimli kişilerde kaşların üstündeki alın noktası (`v3786`, ucun 57–59 mm üstü) burun kökünden daha geride kaldığı için araç **burun kökünü bırakıp doğrudan alnı +3,00 mm öne itiyordu**; gerçek burun kökü ise **0,00 mm** (hiç) kıpırdamıyordu.
   - **Yayılma (falloff) hatası (diğer 3 kişide — Kişi 1, 2, 7):** Burun kökü doğru bulunsa bile etki alanı yukarıya (kaş arasına) doğru 12–13 mm küresel yayıldığı için **glabella 0,67–0,88 mm** öne şişiyordu.
2. **Aynı tür hata ve sızıntılar başka araçlarda da var mıydı?**  
   Evet, 3 kesin hata daha yakalandı:
   - **Burun uzunluğu (`length` ±5 mm):** Tüm 5 kişide **üst dudağa 0,60–0,98 mm** sızıyordu (çünkü üst dudak koruması yoktu ve maske dışına 8 mm taşan geniş yumuşatma kullanılıyordu).
   - **Eğrilik düzeltme (`deviation` %100), Kemer (`hump`) ve Uç üstü çukurluğu (`supratip`):** Kişi 3 ve Kişi 8'de burun kökünün alına zıplaması sırt araçlarını yukarı kaydırıyor; ayrıca sırt noktalarının ham `z` ile aranması Kişi 1'de `rhinion`'u, Kişi 3'te `supratip`'i **orta hattan 3–4 mm yana** kaydırıyordu. Bunun yüzünden `deviation`, **düz burunları 3,52–4,54 mm yana çekiyordu**.
   - **Delikler arası köprü (`columella` ±3 mm):** Kişi 1 ve Kişi 8'de çapa noktası orta hattan 3–3,5 mm yana kaydığı için araç burun deliklerinin yan kenarına (kanatlara) **1,15–2,03 mm** asimetrik çekme yapıyordu.
3. **Kesin hatalar düzeltildi ve doğrulandı:**  
   `frontend/src/lib/nose.ts` içinde 4 küçük ve kesin düzeltme uygulandı. Düzeltme sonrasında **5 gerçek kişinin tamamında ve 12 aracın tamamında burun dışına (> 0,3 mm) sızıntı SIFIRA indi**:
   - Alın hareketi (tüm araçlar): **0,00 mm**
   - Glabella hareketi (tüm araçlar): **≤ 0,23 mm**
   - Gözler / göz kapakları hareketi (tüm araçlar): **0,00 mm**
   - Yanaklar hareketi (tüm araçlar): **0,00 mm**
   - Üst dudak hareketi (tüm araçlar): **≤ 0,24 mm** (uzunlukta **0,98 mm → 0,14 mm**)
   - TypeScript derleme ve tüm birim/heykel testleri (`10 dosya, 116 test`) hatasız geçti.

---

## 2. Sistem Nasıl Çalışıyor? (Bölgeler, Deformasyon ve GLB Dağıtımı)

- **Bölge kaynağı:** Repoda `assets/regions/` klasörü bulunmuyor. Sunucudan her iş için gelen `regions.json` yalnızca 379 FLAME vertex indeksinden oluşan `nose_mask` listesini taşır (`frontend/src/lib/head.ts:547,573`).
- **12 aracın hesabı:** Tüm araçların çapa noktaları (`computeAnchors`), ağırlık alanları (`buildRig`) ve yer değiştirme matematiği (`applyTools`) tamamen tarayıcıda `frontend/src/lib/nose.ts` içinde 5.023 FLAME taban noktası üzerinde çalışır:
  - Öteleme (`translate` / `length`): `Δp = s · w(p) · dir`
  - Genişlik (`lateral`): `Δx = (s/2) · w(p) · clamp((x − midX) / halfWidth, −1, 1)` (her yan `s/2`, toplam genişlik değişimi `s`)
  - Dönme (`rotate`): `pivot` (subnasale) etrafında X ekseninde `θ = deg · w(p)` açısı
  - Simetri (`symmetry`): burun sırtı orta çizgisini yüz orta düzlemine (`midX`) çeker + ayna vertex ortalaması alır
  - Son işlem: Yalnız `maskSoft > 0` bölgesinde 2 yinelemeli Taubin yumuşatma (`λ = 0,3`, `μ = −0,31`) uygulanır; `buildRig` sırasında her araç için doğrusal kazanç telafisi (`[0,85, 1,20]`) hesaplanarak çekirdekte ölçülen etkinin kaydırıcı değerine birebir eşit kalması sağlanır.
- **Öncesi / sonrası ve GLB dağıtımı (`frontend/src/lib/head.ts`):**
  - `Editor.tsx`, `head.geometry`'yi `before` (sabit) ve `after` (canlı) olarak ikiye klonlar.
  - `applyTools` 5.023 taban noktasını hesaplar → `subPositions` alt bölümlenmiş 20.047 noktanın kenar ortalarını iki ebeveynin (`subdiv.json` → `parents`) ortalamasıyla günceller → `writeToGeometry` bunu `vmap.json` ile 20.237 GLB noktasına dağıtır ve normalleri yeniden hesaplar.
  - Sayısal doğrulama (Kişi 1, `tipProjection +4 mm`): taban uç hareketi `4,000 mm`, alt bölümlenmiş mesh maksimum hareketi `4,000 mm` — `vmap`/`parents` aktarımında kayıp yok.
- **Arayüz sekmeleri (`frontend/src/ui/Editor.tsx:699-703`):**
  - **Burun sırtı:** Kemer (`hump`), Sırt genişliği (`dorsumWidth`), Burun kökü (`radix`)
  - **Burun ucu:** Uç çıkıklığı (`tipProjection`), Uç kalkıklığı (`tipRotation`), Uç genişliği (`tipWidth`)
  - **Kanatlar:** Kanat tabanı (`alarBase`), Kanat açıklığı (`alarFlare`), Delikler arası köprü (`columella`)
  - **Tüm araçlar (12 araç):** Yukarıdaki 9 araca ek olarak Burun uzunluğu (`length`), Eğrilik düzeltme (`deviation`), Uç üstü çukurluğu (`supratip`). *(Not: 6 temel + 6 ek ayrımı `TOOLS` içindeki `basic` alanında tutulur.)*

---

## 3. 12 Aracın Denetim Özeti Tablosu

*Sızıntı eşiği: beklenmeyen bölgede `> 0,30 mm` hareket. Ölçümler 5 gerçek kafa (Kişi 1, 2, 3, 7, 8) üzerinde min ve max uç değerlerde yapılmıştır.*

| # | Araç (ID) | Tür / Birim / Aralık | Anatomik Hedef | İstenen → Ölçülen (5 kişi) | Denetim Öncesi Sızıntı / Sorun | Düzeltme Sonrası Sızıntı (> 0,3 mm) | İlk Durum → Son Durum | Önerilen / Yapılan Düzeltme |
| :-: | --- | --- | --- | --- | --- | --- | :---: | --- |
| 1 | **Kemer** (`hump`) | Öteleme (`+Z`) · mm · `−4..+2` | Burun sırtı orta noktası (rhinion) | `−4,00` / `+2,00` mm (gerçek rhinion `4,00–4,15 mm`) | Kişi 3, 8'de nasion alına kaçtığı için etki üst köke kayıyordu (`nasion 2,98 mm`); Kişi 1'de `rhinion` +3,2 mm yana kayıktı. | **Yok** (burun dışı `0,00 mm`, kanat `≤ 0,23 mm`, uç `≤ 0,26 mm`) | ❌ → ✅ | **Yapıldı:** `findNasion` + sırt normali ile `dorsalAt`. *(İsteğe bağlı: yön `+Z` yerine sırt normali yapılabilir.)* |
| 2 | **Uç çıkıklığı** (`tipProjection`) | Öteleme (`+Z`) · mm · `−4..+4` | Burun ucu projeksiyonu (pronasale) | `−4,00` / `+4,00` mm | Yok (burun dışı `0,00 mm`; uç `4,00 mm`, kolumella geçişi `3,88 mm`). | **Yok** (burun dışı `0,00 mm`) | ✅ → ✅ | Değişiklik gerekmiyor. |
| 3 | **Uç kalkıklığı** (`tipRotation`) | Dönme (X, pivot: subnasale) · `°` · `−15..+15` | Burun ucu ve kolumella rotasyonu (nazolabial açı) | `±14,98..15,00°` (gerçek ΔNL `14,2–15,2°`) | Yok (üst dudak `≤ 0,19 mm`, diğer yüz bölgeleri `0,00 mm`). | **Yok** (üst dudak `≤ 0,19 mm`) | ✅ → ✅ | Değişiklik gerekmiyor *(koddaki "4 mm geride pivot" yorumu metin olarak güncellenebilir; subnasale pivotu ΔNL için doğru çalışıyor)*. |
| 4 | **Uç genişliği** (`tipWidth`) | Yanal (`±X`) · mm · `−3..+1` | Burun ucu lobülü genişliği | `−3,00` / `+1,00` mm (her yan `1,55–1,62 mm`) | Yok (burun dışı `0,00 mm`, uç simetrik). | **Yok** (burun dışı `0,00 mm`) | ✅ → ✅ | Değişiklik gerekmiyor. |
| 5 | **Kanat tabanı** (`alarBase`) | Yanal (`±X`) · mm · `−4..+2` | Alar taban (kanatların yüze birleştiği yer) | `−3,99..−4,00` / `+2,00` mm (her yan `2,01–2,09 mm`) | Burun dışı `≤ 0,24 mm` (üst dudak kenarı). Ancak Kişi 1 ve 2'de `alarFlare` ile %73–77 örtüşüyor. | **Yok** (burun dışı `≤ 0,24 mm`) | ⚠️ → ⚠️ | **Öneri:** `alarBase` arka alar-yüz birleşimine (`z < S.z + 2 mm`), `alarFlare` ön kanat bombesine ayrılmalı. |
| 6 | **Sırt genişliği** (`dorsumWidth`) | Yanal (`±X`) · mm · `−2..+2` | Burun sırtı ve üst yan duvarlar | `−2,00` / `+2,00` mm (her yan `1,01–1,07 mm`) | Kişi 3, 8'de nasion yüzünden yukarı kayıyordu (`nasion 0,72 mm`). Derinlik filtresi olmadığı için burun içi alt yan duvara/kanat oluğuna `0,31–0,61 mm` ulaşıyor. | Burun dışı **`0,00 mm`**; burun içi alt kanat oluğu `0,31–0,61 mm` | ⚠️ → ⚠️ | **Kısmen yapıldı** (konum düzeltildi). **Öneri:** `hump`taki gibi derinlik (`front`) filtresi eklenerek alt kanat oluğu ayrıştırılmalı. |
| 7 | **Burun kökü** (`radix`) | Öteleme (`+Z`) · mm · `−3..+3` | Nasion (iki göz arası çukur) | Önce: Kişi 3, 8'de gerçek nasion **`0,00 mm`**, alın **`3,00 mm`**! Sonra: 5/5 kişide nasion **`3,00 mm`** | **Alın `3,00 mm`** (Kişi 3, 8) + **Glabella `0,67–0,88 mm`** (Kişi 1, 2, 7). 5/5 kişide hatalı! | **Yok** (alın **`0,00 mm`**, glabella **`0,00–0,23 mm`**, gözler **`0,00 mm`**) | ❌ → ✅ | **Yapıldı:** `findNasion` ilk yerel çukuru (glabella öncesi) bulur + yukarıda dar (`6,2 mm`), aşağıda yumuşak (`12 mm`) anizotropik azalma. |
| 8 | **Burun uzunluğu** (`length`) | Öteleme (`N→T`) · mm · `−5..+5` | Burnun alt yarısını kök→uç doğrultusunda uzat/kısalt | `±5,01..5,02` mm (gerçek Δuzunluk `5,01–5,02 mm`) | **Üst dudak `0,60–0,98 mm`** (5/5 kişide `v3556` ve 5–12 nokta maske dışı sızıntı). | **Yok** (üst dudak **`0,00–0,14 mm`**, max gerinim `0,649`) | ❌ → ✅ | **Yapıldı:** `wideSoft` yerine `maskSoft` + `aboveLip` (9 mm yumuşak geçiş) eklendi. |
| 9 | **Delikler arası köprü** (`columella`) | Öteleme (`−Y`) · mm · `−3..+3` | Kolumellanın aşağı görünürlüğü | `−3,00` / `+3,00` mm | Kişi 1 (`+4,4 mm`) ve Kişi 8'de (`−3,5 mm`) çapa yana kayıp kanat kenarını **`1,15–2,03 mm`** asimetrik çekiyordu. | Burun dışı **`≤ 0,15 mm`**; kanat kenarı Kişi 1/2/3/7'de `0,00 mm`, Kişi 8'de `0,50 mm` | ❌ → ✅ | **Yapıldı:** Kolumella çapası önce `±2 mm` dar orta hat bandında aranır. |
| 10 | **Kanat açıklığı** (`alarFlare`) | Yanal (`±X`) · mm · `−2..+2` | Burun kanadı dış bombesi (alar lobül) | `−2,00` / `+2,00` mm (her yan `1,00–1,02 mm`) | Burun dışı `≤ 0,01 mm`. Kişi 1, 2'de `alarBase` ile örtüşme yüksek (%73–77); Kişi 3'te çapa uca yakın (`y = −7,6 mm`) seçiliyor. | **Yok** (burun dışı `≤ 0,01 mm`) | ⚠️ → ⚠️ | **Öneri:** `alarRim` yüksekliği ve önlük (`z`) bandı `alarBase`ten net ayrılmalı. |
| 11 | **Eğrilik düzeltme** (`deviation`) | Simetri (`X→midX` + ayna) · `%` · `0..100` | Eğri burnu yüz orta çizgisine getirme | %100'de eksen hizalama | Kişi 1 (`rhinion` sapık) ve Kişi 3'te (`supratip` sapık) düz burnu **`3,52–4,54 mm`** yana çekiyordu! | **Yok** (burun dışı `≤ 0,22 mm`, Kişi 1–8 arası `0,37–1,17 mm` doğal hizalama) | ❌ → ⚠️ | **Yapıldı:** `dorsalAt` düzeltmesiyle büyük kayma giderildi. **Öneri:** Kişi 1'de `maxStrain = 1,03` (burun içi ayna eşleme), ayna eşlemede yumuşatma artırılabilir. |
| 12 | **Uç üstü çukurluğu** (`supratip`) | Öteleme (`−Z`) · mm · `−2..+2` | Burun ucunun hemen üstündeki kırılım (supratip) | `−2,00` / `+2,00` mm | Kişi 3'te çapa `x = −4,0 mm` yana, Kişi 8'de sırtın ortasına (`y = +4,4 mm`) kayıyordu. | **Yok** (burun dışı `0,00 mm`, 5/5 kişide tam orta hat `v3508`) | ❌ → ✅ | **Yapıldı:** `findNasion` + sırt normali ile `dorsalAt`. |

---

## 4. Kullanıcı Şikâyetine Net Yanıt: Burun Kökü (`radix`) ve Alın/Glabella Hareketi

**Soru:** *"`Burun kökü +3 mm` yapınca bazı kişilerde alın noktası (kaşlar arası/glabella ve üstü) da öne çıkıyor. Doğru mu yoksa yanlış mı, kaç mm oynuyor, düzeltilmeli mi?"*

**Net cevap:** **Kesinlikle YANLIŞTI ve acilen düzeltilmeliydi (düzeltildi).**

Anatomik olarak burun kökü (**radix / nasion**), iki gözün iç köşeleri arasındaki en derin çukurdur (FLAME topolojisinde tüm 5 kişide tam olarak `v3542`, burun ucunun 34–40 mm yukarısı). Klinik rinoplastide burun kökü yükseltildiğinde yalnızca nasion çukuru ve hemen altındaki üst burun sırtı geçişi öne gelir; kaş çizgisinin üstündeki **alın kesinlikle sabit kalmalı**, kaşlar arası **glabella** ise belirgin şekilde (> 0,3 mm) öne itilmemelidir.

### Neden oluyordu? (İki ayrı kök neden)

1. **`findNasion` üst sınırı ve küresel `z`-minimum hatası (`nose.ts:173-176`):**  
   Eski kod, burun ucunun `25–60 mm` yukarısında `z` değeri **en küçük** olan orta hat noktasını arıyordu. Gerçek yüz profili yukarı çıkarken:
   - Önce burun sırtından inip **nasion** çukuruna ulaşır (`dy ≈ 34–40 mm`),
   - Sonra **glabella / kaş kemeri** ile öne kabarır (`dy ≈ 43–55 mm`),
   - Ardından **alın geriye eğildiği için** tekrar geriye gider (`dy ≈ 57–60 mm`).  
   Kişi 3 (`z_alın = 48,5 mm < z_nasion = 52,0 mm`) ve Kişi 8'de (`z_alın = 46,6 mm < z_nasion = 48,3 mm`) alın noktası `v3786`, 60 mm penceresinin içinde kaldığından **nasion yerine alın seçiliyordu**. Üstelik bu hata `hump`, `dorsumWidth`, `supratip`, `length` ve `measure.ts` nazofrontal açı ölçümünü de bozuyordu.
2. **Küresel ve yukarıya taşan ağırlık yarıçapı (`nose.ts:426, 503`):**  
   `rootSoft` (`R = 12 mm`) ve `radix` (`R = 13 mm`) her yönde simetrik olduğu için nasion doğru seçilen Kişi 1, 2 ve 7'de bile kaşlar arasındaki `v3572` noktası (nasion'un 6,3–6,7 mm üstü) **0,67–0,88 mm** öne çıkıyordu.

### Sayısal Karşılaştırma: `radix = +3,0 mm` (Öncesi → Düzeltme Sonrası)

| Kişi | Seçilen Nasion (Önce → Sonra) | Gerçek Nasion `v3542` (Önce → Sonra) | Glabella maks. (Önce → Sonra) | Alın maks. (Önce → Sonra) | Gözler maks. (Sonra) | Nazofrontal ΔAçı (Önce → Sonra) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Kişi 1 | `v3542` → `v3542` | `3,00` → **`3,00 mm`** | `0,67` → **`0,00 mm`** | `0,00` → **`0,00 mm`** | `0,00 mm` | `+20,1°` → `+20,2°` |
| Kişi 2 | `v3542` → `v3542` | `3,00` → **`3,00 mm`** | `0,84` → **`0,00 mm`** | `0,00` → **`0,00 mm`** | `0,00 mm` | `+11,9°` → `+11,9°` |
| **Kişi 3** | **`v3786` (alın!)** → `v3542` | **`0,00`** → **`3,00 mm`** | `0,00` → **`0,23 mm`** | **`3,00`** → **`0,00 mm`** | `0,00 mm` | **`−10,3°`** → **`+23,6°`** |
| Kişi 7 | `v3542` → `v3542` | `3,00` → **`3,00 mm`** | `0,88` → **`0,00 mm`** | `0,00` → **`0,00 mm`** | `0,00 mm` | `+15,1°` → `+15,1°` |
| **Kişi 8** | **`v3786` (alın!)** → `v3542` | **`0,00`** → **`3,00 mm`** | `0,01` → **`0,15 mm`** | **`3,00`** → **`0,00 mm`** | `0,00 mm` | **`−11,6°`** → **`+16,8°`** |

*(Düzeltme sonrası `radix` için en yüksek kenar gerinimi 5 kişide `0,718` < `0,9` — yüzeyde katlanma veya basamak oluşmuyor. Kişi 8'in düzeltme sonrası model ısı haritası: `docs/arac_denetim/radix_plus3.png`.)*

---

## 5. Araç Bazında Ayrıntılı Bulgular (Düzeltme Sonrası 5 Kişi En Kötü Değerler)

Aşağıdaki değerler her aracın en büyük genlikli ucunda 5 gerçek kafa arasında gözlenen **en büyük (maks)** yer değiştirmeleri (mm) ve en büyük kenar gerinimini (`maxStrain`) verir; belirtilmeyen bölgeler `0,00 mm`'dir:

1. **Kemer (`hump`, −4 / +2 mm, `right90`):**  
   - **Kod:** `N→T` ekseni boyunca `t = 0,5 ± 0,36`, yanal `max(2,6·halfW, 9 mm)`, sırt önü derinlik filtresi `14 mm`, `maskSoft`, yön `[0, 0, +1]`.  
   - **Ölçüm (`−4 mm`):** İstenen `−4,00 mm` → Ölçülen `−4,00 mm` (gerçek rhinion `v3548`: `4,00–4,15 mm`). Bölgeler: sırt `4,15 mm`, uç `0,26 mm`, kanat `0,23 mm`; burun dışı `0,00 mm`. `maxStrain = 0,437`.  
   - **Görsel:** `docs/arac_denetim/hump_minus4.png`.
2. **Uç çıkıklığı (`tipProjection`, −4 / +4 mm, `right90`):**  
   - **Kod:** `tip` etrafında küresel `R = 12 mm`, plato `Rc = 2 mm`, `maskSoft`, yön `[0, 0, +1]`.  
   - **Ölçüm (`+4 mm`):** İstenen `4,00 mm` → Ölçülen `4,00 mm`. Bölgeler: uç `4,00 mm`, kolumella `3,88 mm`, alt sırt/supratip `1,82 mm`, kanat uç birleşimi `1,41 mm`; burun dışı `0,00 mm`. `maxStrain = 0,552`.  
   - **Görsel:** `docs/arac_denetim/tipProjection_plus4.png`.
3. **Uç kalkıklığı (`tipRotation`, −15 / +15°, `right90`):**  
   - **Kod:** `tip` (`R = 28 mm, Rc = 3 mm`) ∪ `columella` (`R = 15 mm, Rc = 2 mm`) × `aboveLip` (5 mm bant) × `wideSoft`, pivot `[midX, S.y, S.z]`.  
   - **Ölçüm (`+15°`):** İstenen `15,0°` → Ölçülen `14,98–15,00°`, gerçek nazolabial açı değişimi `ΔNL = 14,2–15,2°`. Bölgeler: uç `6,49 mm`, alt sırt `6,53 mm`, kolumella `5,29 mm`, kanat `4,04 mm`, üst dudak `0,19 mm`; diğer yüz bölgeleri `0,00 mm`. `maxStrain = 0,429`.  
   - **Görsel:** `docs/arac_denetim/tipRotation_plus15.png`.
4. **Uç genişliği (`tipWidth`, −3 / +1 mm, `front`):**  
   - **Kod:** `tip` etrafında `R = 12 mm, Rc = 5,5 mm`, `maskSoft`, yanal ölçek.  
   - **Ölçüm (`−3 mm`):** İstenen `−3,00 mm` → Ölçülen `−3,00 mm` (her yan `1,55–1,62 mm`). Bölgeler: uç `1,62 mm`, kolumella üstü `1,61 mm`, kanat önü `1,13 mm`, alt sırt `0,50 mm`; burun dışı `0,00 mm`. `maxStrain = 0,402`.  
   - **Görsel:** `docs/arac_denetim/tipWidth_minus3.png`.
5. **Kanat tabanı (`alarBase`, −4 / +2 mm, `bottom`):**  
   - **Kod:** `alarBaseL/R` etrafında çift küre `R = 9 mm, Rc = 3 mm`, `maskSoft`, yanal ölçek.  
   - **Ölçüm (`−4 mm`):** İstenen `−4,00 mm` → Ölçülen `−3,99..−4,00 mm` (her yan `2,01–2,09 mm`). Bölgeler: kanatlar `2,09 mm`, üst dudak köşesi `0,24 mm`; yanaklar `0,00 mm`. `maxStrain = 0,844`.  
   - **Not:** Kişi 1 ve 2'de `alarFlare` ile ağırlık kosinüs benzerliği `0,73–0,77` (çapalar yalnız 3–5,8 mm ayrı).  
   - **Görsel:** `docs/arac_denetim/alarBase_minus4.png`.
6. **Sırt genişliği (`dorsumWidth`, −2 / +2 mm, `front`):**  
   - **Kod:** `t = 0,5` boyunca `R = 0,32, Rc = 0,10` × yanal `[half, 3,5·half]`, `maskSoft`.  
   - **Ölçüm (`±2 mm`):** İstenen `±2,00 mm` → Ölçülen `±2,00 mm` (her yan `1,01–1,07 mm`). Bölgeler: sırt `1,07 mm`, burun içi alt kanat oluğu (`v2163`/`v3094`/`v3175`) `0,31–0,61 mm`, burun dışı `0,00 mm`. `maxStrain = 0,248`.  
   - **Görsel:** `docs/arac_denetim/dorsumWidth_plus2.png`.
7. **Burun kökü (`radix`, −3 / +3 mm, `right90`):**  
   - **Kod (düzeltilmiş):** `nasion` (`v3542`) merkezli anizotropik elipsoid (`Rx = 10 mm`, `Ry_yukarı = 6,2 mm`, `Ry_aşağı = 12 mm`, `Rz = 12 mm`, plato `u ≤ 0,12`), yön `[0, 0, +1]`.  
   - **Ölçüm (`±3 mm`):** İstenen `±3,00 mm` → Ölçülen `±3,00 mm` (5/5 kişide gerçek `v3542`). Bölgeler: nasion `3,00 mm`, üst sırt geçişi `0,89 mm`, glabella `≤ 0,23 mm`, alın `0,00 mm`, gözler `0,00 mm`. `maxStrain = 0,718`.  
   - **Görsel:** `docs/arac_denetim/radix_plus3.png`.
8. **Burun uzunluğu (`length`, −5 / +5 mm, `right90`):**  
   - **Kod (düzeltilmiş):** `t` boyunca `smooth((t − 0,2) / 0,75)` × `tip` küresi (`R = 30 mm, Rc = 4 mm`) × `aboveLip` (`(y − S.y + 1,5 mm) / 9 mm`) × `maskSoft`, yön `norm(T − N)`.  
   - **Ölçüm (`±5 mm`):** İstenen `±5,00 mm` → Ölçülen `±5,01..5,02 mm` (`Δuzunluk = ±5,01..5,02 mm`). Bölgeler: uç `5,02 mm`, kolumella `5,01 mm`, kanat `4,68 mm`, alt sırt `4,50 mm`, üst dudak **`0,14 mm`** (öncesi `0,60–0,98 mm` idi!). `maxStrain = 0,649`.  
   - **Görsel:** `docs/arac_denetim/length_plus5.png`.
9. **Delikler arası köprü (`columella`, −3 / +3 mm, `right90`):**  
   - **Kod (düzeltilmiş):** Orta hatta kilitlenen `columella` çapası etrafında `R = 7 mm, Rc = 1,5 mm`, `maskSoft`, yön `[0, −1, 0]`.  
   - **Ölçüm (`±3 mm`):** İstenen `±3,00 mm` → Ölçülen `±3,00 mm`. Bölgeler: kolumella `3,00 mm`, kanat kenarı Kişi 1/2/3/7'de `0,00 mm` / Kişi 8'de `0,50 mm` (öncesi `2,03 mm`), üst dudak `≤ 0,15 mm`. `maxStrain = 0,860`.  
   - **Görsel:** `docs/arac_denetim/columella_plus3.png`.
10. **Kanat açıklığı (`alarFlare`, −2 / +2 mm, `bottom`):**  
    - **Kod:** `alarRimL/R` etrafında çift küre `R = 8 mm, Rc = 2,5 mm`, `maskSoft`, yanal ölçek.  
    - **Ölçüm (`±2 mm`):** İstenen `±2,00 mm` → Ölçülen `±2,00 mm` (her yan `1,00–1,02 mm`). Bölgeler: kanatlar `1,02 mm`, alt sırt kenarı `0,15 mm`; burun dışı `≤ 0,01 mm`. `maxStrain = 0,230`.  
    - **Görsel:** `docs/arac_denetim/alarFlare_plus2.png`.
11. **Eğrilik düzeltme (`deviation`, 0..100%, `front`):**  
    - **Kod:** `N–Rh–St–T–S` sırt çizgisinin `midX`'ten sapmasını yumuşak interpolasyonla sıfırlar + `maskSoft` içinde ayna vertex ortalaması alır.  
    - **Ölçüm (`%100`):** Düzeltme öncesi sapık `rhinion`/`supratip` yüzünden Kişi 1 `3,52 mm` ve Kişi 3 `4,54 mm` yana kayıyordu; düzeltme sonrası 5 kişide `0,37–1,17 mm` doğal simetrileştirme, üst dudak `≤ 0,22 mm`, yanaklar/alın/gözler `0,00 mm`. Not: Kişi 1'de `maxStrain = 1,033` (lokal ayna eşleme sınırı).  
    - **Görsel:** `docs/arac_denetim/deviation_plus100.png`.
12. **Uç üstü çukurluğu (`supratip`, −2 / +2 mm, `right90`):**  
    - **Kod (düzeltilmiş):** Sırt normali ile bulunan `supratip` (`v3508`, 5/5 kişide tam orta hat) etrafında `R = 7 mm, Rc = 1,5 mm`, `maskSoft`, yön `[0, 0, −1]`.  
    - **Ölçüm (`±2 mm`):** İstenen `±2,00 mm` → Ölçülen `±2,00 mm`. Bölgeler: supratip/alt sırt `2,00 mm`, uç üst kenarı `0,92–1,10 mm`; burun dışı `0,00 mm`. `maxStrain = 0,313`.  
    - **Görsel:** `docs/arac_denetim/supratip_plus2.png`.

---

## 6. Uygulanan Kesin Düzeltmeler, Test Sonuçları ve Değiştirilen Dosyalar

### Uygulanan Değişiklikler (Sadece `frontend/` ve `docs/` altında)
1. **[`frontend/src/lib/nose.ts`](../frontend/src/lib/nose.ts):**
   - `findNasion`: Küresel `z`-minimum yerine orta hat boyunca aşağıdan yukarı çıkarken glabellanın (`≥ 1 mm`) öne yükselmesinden önceki **ilk yerel çukuru** seçer; eğimli alına zıplamayı tamamen engeller.
   - `radix`: Küresel `rootSoft`/`radial` yerine yukarıda dar (`6,2 mm`), aşağıda yumuşak (`12 mm`), yanlarda göz pınarından uzak (`10 mm`) anizotropik azalma uygulanır.
   - `dorsalAt` (`rhinion`, `supratip`): Ham `z` yerine `N→T` sırt eğimine dik dış normal boyunca çıkıntı puanlanarak alt-yan noktalara sapma giderildi; `columella` çapası önce `±2 mm` dar orta hat bandında aranır.
   - `length`: `wideSoft` yerine `maskSoft` ve `aboveLip` (`9 mm` yumuşak üst dudak koruması) eklenerek üst dudak sızıntısı giderildi.
2. **[`frontend/src/lib/nose.test.ts`](../frontend/src/lib/nose.test.ts):**
   - Eğimli alın senaryosunda `findNasion` ve `radix +3 mm` glabella/alın sızıntı (< 0,3 mm) regresyon testi eklendi.
   - `length ±5 mm` üst dudak sızıntı (< 0,3 mm) regresyon testi eklendi.

### Denetim Betikleri ve Model Görselleri (Commit Edilmeyecek)
- `frontend/scripts/audit_tools.ts` — 5 gerçek kafa üzerinde 12 araç × 10 anatomik bölge sayısal ölçüm betiği.
- `frontend/scripts/render_heatmaps.ts` — Dokusuz 3D model fark ısı haritası (profil + ön) üreticisi.
- `docs/arac_denetim/*.png` — 12 aracın Kişi 8 (`6fedd6a3f57b`) üzerindeki dokusuz model ısı haritaları (yüz fotoğrafı içermez).
- `docs/ARAC_DENETIM.md` — Bu denetim raporu.
- *(Not: `backend/` ve `setup/` dosyalarına hiç dokunulmamış, indirilen geçici kafa dosyaları repo dışındaki çalışma dizininde tutulmuştur.)*

### Doğrulama Komutu ve Sonuç
```bash
cd frontend && npx tsc --noEmit -p . && npx vitest run
```
- **TypeScript (`tsc --noEmit`):** 0 hata.
- **Vitest (`vitest run`):** **10 test dosyası geçti, 116 / 116 test geçti** (David heykeli gerçek GLB testleri + 44 `nose.test.ts` testi dahil).

---

## 7. Öncelik Sıralı Düzeltme Listesi

### P0 — Kritik (Bu Denetimde Uygulandı ✅)
1. **`findNasion` alın zıplaması (`frontend/src/lib/nose.ts`)** — Kişi 3 ve Kişi 8'de alnı 3 mm öne iten ve 4 aracı daha bozan hata giderildi.
2. **`radix` glabella sızıntısı (`frontend/src/lib/nose.ts`)** — Anizotropik düşüşle glabella hareketi `0,67–0,88 mm → ≤ 0,23 mm`'ye indirildi.
3. **`dorsalAt` ve `columella` orta hat sapması (`frontend/src/lib/nose.ts`)** — `deviation`'ın düz burunları 3,5–4,5 mm yana çekmesi, `supratip`'in yana kayması ve `columella`'nın kanatları 2 mm çekmesi giderildi.
4. **`length` üst dudak sızıntısı (`frontend/src/lib/nose.ts`)** — Üst dudak hareketi `0,60–0,98 mm → ≤ 0,14 mm`'ye indirildi, kenar gerinimi `0,649`'a düştü.

### P1 — Orta Öncelikli İyileştirmeler (Önerilen, Henüz Uygulanmadı)
5. **`dorsumWidth` derinlik (`front`) filtresi ekleme:** `hump` aracındaki `smooth(1 - (tz - p[2]) / 0.014)` filtresinin benzeri `dorsumWidth` alanına eklenerek burun içi alt yan duvara / kanat oluğuna (`0,31–0,61 mm`) ulaşması engellenebilir.
6. **`alarBase` ve `alarFlare` çapa ayrımını netleştirme:** Kişi 1 ve 2'de iki aracın ağırlıkları %73–77 örtüşüyor, Kişi 3'te `alarRim` uca fazla yaklaşıyor. `alarBase` için arka-alt kanat-yüz birleşimi (`z ≤ S.z + 2 mm`), `alarFlare` için daha öndeki orta kanat bombesi (`z > S.z + 2 mm`, `y ∈ [S.y + 2 mm, (S.y + T.y) / 2 + 2 mm]`) ayrımı yapılabilir.

### P2 — Düşük Öncelikli İyileştirmeler (Önerilen)
7. **`findSubnasale` maske sınırı kontrolü:** Kişi 3 ve Kişi 7'de `subnasale` (`v3507`) `nose_mask` dışındaki üst dudak çukuruna (~3 mm aşağı) inebiliyor; `mask[i] === 1` önceliği veya daraltılmış alt sınır incelenebilir (ölçüm ve `tipRotation` etkisi ayrıca test edilerek).
8. **`deviation` ayna eşleme yumuşatması:** Kişi 1'de `maxStrain = 1,033` çıkan ayna geçişi için ayna bulunamayan (`mirror[i] < 0`) sınırlarda veya yüksek sapmalı kenarlarda kademeli zayıflatma eklenebilir.
9. **`hump` yön vektörü:** Şu an saf `+Z` (ön) yönü kullanıyor; anatomik olarak kemer indirilirken sırt eğimine dik normal yön (`[0, nyOut, nzOut]`) profil çizgisini daha doğal koruyabilir (ölçüm tanımıyla uyumu kontrol edilerek).
10. **`tipRotation` kod yorumu düzeltmesi:** `nose.ts:459` yorumu "subnasale'nin 4 mm gerisi" diyor ancak kod doğrudan `subnasale`'yi kullanıyor ve `ΔNL` ölçümü bununla tam uyuşuyor; yorum kodla hizalanabilir.
