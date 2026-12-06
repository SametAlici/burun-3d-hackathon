# Kafa yüzeyi gerçekçiliği

Üç değişiklik otomatik uygulanır: fotoğraf modunda iki kornea ışık noktası, UV bölgelerine göre yüzey parlaklığı ve yeni üretilen modellerin alt boyun sınırının kapatılması. Yeni yapay zekâ modeli veya ağırlığı eklenmez.

Görünümün sağ altındaki **Işık açık / Işık kapalı** anahtarı, göz parıltısını ve yeni bölgesel yüzey efektlerini birlikte yönetir. Başlangıçta açıktır; kapatılınca önceki fotoğraf gölgelemesi kullanılır. Model geometrisi, burun araçları ve geçmiş değişmez; Pafta PNG/PDF seçilen ışık durumunu kullanır. Anahtar tam ekranda da erişilir. Efekt haritası bulunmayan veya Fotoğraf modunda olmayan modellerde anahtar devre dışıdır ve ipucu gösterir. Açıp kapamak dokuyu yeniden indirmez veya dispose etmez; doku modelin ömrü boyunca korunur.

## Malzeme haritası ve eski işler

`Engine` başlangıcında CPU üzerinde bir kez 512 × 512 doğrusal RGB haritası ve PNG baytları hazırlanır. İstek sırasında rasterizasyon, bulanıklaştırma veya PNG kodlaması tekrarlanmaz; yalnızca hazır baytlar iş klasörüne yazılır. `R=roughness`, `G=specular`, `B=eyeCatch` kodlaması kullanılır. Öncelik varsayılan → scalp → face/forehead → nose → lips → left/right_eyeball sırasındadır. Göz kapağı/eye_region maskeleri kornea parıltısı açmaz. UV dikişleri altı piksel genişletilir; geçişlerde R/G için 1.7, B için 1.0 sigma kullanılır.

UV ve geometri indeksleri UV dikişlerinde farklıdır. `UVLayout.faces` isteğe bağlı alanı kaynak geometri üçgenlerini taşır; Engine harita oluştururken bunu mevcut FLAME üçgenleriyle doldurur. Eksik UV, maskeler veya uygun topoloji varsa harita devre dışı kalır.

- Dosya: `/files/{job_id}/region_mat.png`.
- Yeni yanıt alanı: `region_mat_url: string | null`.
- Meta alanı: `region_mat_file: boolean`.
- İstemci yalnızca URL verilmişse veya meta bayrağı **tam olarak true** ise dokuyu ister. Eski işlerde bu dosya tahmin edilerek istenmez.
- Yükleme hatası modeli açmayı engellemez. Veri dokusunda `flipY=false`, `NoColorSpace`, lineer filtre, kenara sıkıştırma ve kapalı mipmap kullanılır.
- Haritasız fotoğraf gölgelemesi korunur; normal ve Sadece yüz programlarının haritalı/haritasız önbellek anahtarları ayrıdır.
- Parlaklık üst ton sıkıştırmasından önce; iki küçük kornea noktası sonra eklenir. Boyun ve Sadece yüz geçişleri en sonda kalır. Pafta PNG/PDF aynı malzeme nesnesini kullanır.
- Sunucu modeli değiştiğinde veya stüdyo kapandığında bölge dokusu dispose edilir.

Backend GPU'sunda yeni tensor/model veya ek VRAM kullanılmaz. CPU'da sabit harita ve küçük PNG önbelleği vardır. Ek gecikme matematiksel olarak sıfır değildir: harita için iş başına bir dosya yazımı, boyun kapağı için CPU üzerinde sınır taraması kalır. Tarayıcıda 512 × 512 RGBA8 doku yaklaşık **1 MiB/WebGL renderer** ek bellek kullanır; karşılaştırmanın iki ayrı tuvali ve geçici pafta renderer'ı dokuyu ayrı ayrı yükleyebilir.

## Alt boyun kapağı

`close_mouth` sonrasında kapalı sınır halkaları incelenir. 6–250 noktası olan, varsa boundary maskesiyle örtüşen ve ortalama yüksekliği kafanın alt %20'sinde kalan en düşük halka ters sarımlı yelpazeyle kapatılır. Yeni vertex eklenmez; mevcut vertex ve UV indeksleri korunur. Ağız/göz açıklıkları alt boyun olarak seçilmez. İşlem tekrarlandığında yeni yüz eklemez. Ardından mevcut Loop alt bölümleme ve GLB/vmap dışa aktarma akışı kullanılır. Harita ve kapak hataları isteği düşürmez.

## Doğrulama

Backend: `python -m pytest -q` (`backend/` içinde). Yeni `test_region_material.py` UV/geometri indeks ayrımını, kanal önceliğini, göz kapağı ayrımını, dikiş dolgusunu ve eksik girişleri denetler. `test_close_neck.py` vertex sayısını, ağız halkasının korunmasını, sarımı, UV'yi, tekrar çalışmayı ve `loop_subdivide`/parents uyumunu kontrol eder.

Frontend: `npm test` ve `npm run build:backend`. Harita yüklemesinin açık onayı, eksik/eski meta, doku çözme hatası, UV/renk ayarları, dört shader anahtarı ve ışık/ton/boyun sırası test edilir. Sentetik yüzeyde eski ve yeni haritasız shader'ın pikselleri ayrıca karşılaştırılır; gerçek WebGL derlemesi ve haritalı ışık etkisi tarayıcıda kontrol edilir.

Gemini 4 Neon (High), yalnızca test senaryosu taslağı çıkarmak için kullanıldı. İncelediği kaynaklar: `CLAUDE.md`, verilen özellik tarifi, `backend/tests/test_mouth.py`, `backend/tests/test_subdivide.py`, `backend/tests/test_texture.py`, `backend/nose3d/mouth.py`, `backend/nose3d/texture.py`, `frontend/src/lib/head.ts` ve `head.test.ts`. Kanal önceliği, UV/geometri ayrımı, göz maskesi, alt bölümleme, eski işlerin ağ isteği ve doku ömrü önerileri Codex tarafından doğrulanıp testlere aktarıldı. Kod ve son denetim Codex tarafından yürütüldü.

### Bu dalda alınan sonuçlar

- Frontend: **124 test geçti**; `npm run build:backend` başarılı ve dağıtım dosyaları yenilendi.
- İlgili backend paketi: **28 test geçti** (`test_close_neck`, `test_region_material`, `test_mouth`, `test_subdivide`, `test_texture`). Yeni eklenen yedi test bu pakete dahildir.
- Güncel `main` (`8b925b9`) ile birleştirme sonrası tam backend: **127 geçti, 2 başarısız, 1 atlandı, 1 beklenen başarısızlık**. `test_bench_all_sends_non_slot_images_as_extra` Windows'un dosya adı sıralamasından, `test_performance_k8_t3m_under_budget` bu CPU ortamının 0.3 saniye eşiğini aşmasından etkilenir. Her iki hata başlangıç commit'i `1f001d0` kopyasında da yeniden üretilmiştir; testler veya eşikler bu özellik için değiştirilmemiştir.
- Gerçek WebGL sentetik yüzey kontrolü: eski/yeni haritasız shader arasında **0 değişen piksel kanalı**; kornea kontrolünde **iki ayrı ışık bölgesi** saptandı.
- Sentetik GLB/PNG ile gerçek istemci akışında 512px bölge dokusu `flipY=false` ve `NoColorSpace` ile yüklendi. Yeni fotoğraflara geçişte doku bir kez dispose edildi. Eski haritasız işte bölge dokusu için **0 ağ isteği** yapıldı.
- Standart ve gereksinim denetimleri: bulgu yok. Gerçek kişi/GPU sonucu aşağıdaki ekip kontrolüne bırakılmıştır.

### GPU erişimi olan ekip arkadaşı için

Gerçek kişi üzerinde GPU doğrulaması kullanıcının isteğiyle ekip arkadaşına bırakılmıştır; bu dalda yapılmış gibi raporlanmaz.

1. Yeni backend'i yeniden başlatın ve bir gerçek kişinin mevcut fotoğraflarından yeni bir iş üretin. Model/UV/maskeler yerelde kalmalı; fotoğraf veya lisanslı dosya commit etmeyin.
2. Yanıtta `region_mat_url`, metada `region_mat_file=true` ve iş klasöründe 512 × 512 RGB PNG olduğunu doğrulayın. Önbellek üretimi yalnız başlangıçta yapılmalı.
3. Fotoğraf modunda ön ve profil açılarında kamerayı yavaşça döndürün: korneada iki küçük ışık noktası hareket etmeli; göz kapakları ve saç parlamamalı, göz akı pembeleşmemeli. Dudak nemi ve burun ışık hattı abartılı/beyaza taşmış görünmemeli.
4. Alt görünümde boynun içi boş görünmemeli. Ağız açıklığı veya yüz silueti boyun kapağı yüzünden değişmemeli. Sadece yüz modu ve boyun yumuşak geçişi korunmalı.
5. Öncesi/sonrası, 12 burun aracı, Pafta PNG/PDF ve GLB/vmap eşleşmesini kontrol edin. Eski haritasız bir işi açarken ağ panelinde `region_mat.png` isteği olmamalı.
6. Başlangıç ve iş süreleriyle backend GPU belleğini önce/sonra aynı koşullarda kaydedin; tarayıcı doku belleğini backend VRAM ölçümüyle karıştırmayın.
