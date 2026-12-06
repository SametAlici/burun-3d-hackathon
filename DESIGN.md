---
name: Burun 3D — Anasayfa ve Stüdyo
description: Ferah mint zemin, bölünmüş heykel sahnesi ve okunabilir cam stüdyo.
colors:
  page: "#f6f8f8"
  ink: "#243b3b"
  muted: "#5b7068"
  accent: "#305e54"
  accent-hover: "#244c43"
  white: "#fff"
  heading-soft: "#789087"
  control-track: "#ffffffa3"
  control-text: "#546d60"
  caption: "#53695b"
  focus: "#527f70"
  mesh-surface: "#e8e4dc"
  mesh-wire: "#4f8e70"
  footer: "#edf2ee"
  navigation-surface: "#e9efecb3"
  navigation-text: "#536a60"
  header-action: "#ffffffc9"
  header-action-hover: "#e0ebe4"
  demo-link: "#527362"
  tools-surface: "#ffffffbc"
  category-track: "#eaf0eb"
  category-text: "#4b6c59"
  process-surface: "#e4eee7"
  view-surface: "#e8f0ea"
  orbit: "#a4cfc0"
  orbit-marker: "#3c956c"
  hotspot: "#4b9770"
  studio-muted: "#586e63"
  studio-glass: "rgba(255,255,255,.78)"
  slider-fill: "#658d76"
  slider-track: "#dce6df"
  studio-orb-green: "#afd6c0"
  studio-orb-blue: "#b8d8e7"
  studio-orb-sage: "#d4dec1"
  workbench-glass: "#ffffffcc"
  workbench-slider-track: "#d9e4dd"
typography:
  display:
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
    fontSize: "clamp(48px,5.15vw,82px)"
    fontWeight: 570
    lineHeight: 1.1
    letterSpacing: "-.04em"
  headline:
    fontSize: "clamp(32px,3.15vw,46px)"
    fontWeight: 550
    lineHeight: 1.15
    letterSpacing: "-.035em"
  title:
    fontSize: "18px"
    fontWeight: 550
    letterSpacing: "-.02em"
  body:
    fontSize: "20px"
    lineHeight: 1.8
    letterSpacing: "-.012em"
  label:
    fontSize: "13px"
    fontWeight: 550
rounded:
  card: "22px"
  card-mobile: "18px"
  pill: "30px"
  navigation-item: "25px"
  angle-item: "24px"
  tools-preview: "28px"
  tools-preview-mobile: "24px"
  header-action: "27px"
  process: "35px"
  closing: "35px"
  studio-header: "34px"
  workbench-drawer: "30px"
  workbench-drawer-mobile: "24px"
spacing:
  tools-preview: "28px"
  tools-preview-mobile: "21px"
  header-inline: "60px"
  mobile-section-gap: "32px"
  section: "100px 60px"
  section-mobile: "62px 24px"
  workbench-drawer: "24px 26px 13px"
  workbench-drawer-mobile: "20px 13px 12px"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.white}"
    rounded: "{rounded.pill}"
    padding: "0 27px"
    height: "54px"
  button-primary-hover:
    backgroundColor: "{colors.accent-hover}"
  button-secondary:
    backgroundColor: "{colors.header-action}"
    textColor: "{colors.ink}"
    rounded: "{rounded.header-action}"
    padding: "13px 22px"
    height: "46px"
  tools-preview:
    backgroundColor: "{colors.tools-surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.tools-preview}"
    padding: "{spacing.tools-preview}"
  angle-control:
    textColor: "{colors.control-text}"
    rounded: "{rounded.angle-item}"
  angle-control-selected:
    backgroundColor: "{colors.white}"
    textColor: "{colors.accent}"
  studio-panel:
    backgroundColor: "{colors.studio-glass}"
    textColor: "{colors.ink}"
    rounded: "{rounded.card}"
  workbench-drawer:
    backgroundColor: "{colors.workbench-glass}"
    textColor: "{colors.ink}"
    rounded: "{rounded.workbench-drawer}"
    padding: "{spacing.workbench-drawer}"
    height: "224px"
  workbench-drawer-mobile:
    rounded: "{rounded.workbench-drawer-mobile}"
    padding: "{spacing.workbench-drawer-mobile}"
    height: "284px"
---

# Design System: Burun 3D — Anasayfa ve Stüdyo

Tasarım kayıtları karşılaştırma görüntüsünün solunda kendi genişliğini ayıran dikey çubuktadır. **Tasarımı kaydet** düğmesi o anki görünümü kopyalar; kullanıcı erişilebilir isim iletişim kutusunda ad verip Kaydet'e basınca ayrı kayıt oluşur. Sonraki düzenlemeler bu kaydı değiştirmez; sabit A/B/C yuvaları yoktur. Sol listede Öncesi, Çalışma taslağı ve isimli kayıtlar gösterilir. Kalem yalnız kayıt adını değiştirir. Kayıtlar ve taslak job_id bazında tarayıcıda korunur. Çubuk masaüstünde172px, tablette128px, telefonda76px genişlik ayırır ve gerektiğinde kendi içinde kayar. Uzun adlar iki satırda kısalır, tam ad erişilebilir etikette/ipucundadır. Kontroller tam ekranda da çalışır. Ayrıntı: `docs/TASARIM_SLOTLARI.md`.

## Overview

**Creative North Star: "Yeni bir perspektif"**

Kullanıcının onayladığı A yönü; serin açık mint zemin, bol boşluk, sakin sistem yazısı ve solda mesaj / sağda gerçek heykel sahnesidir. Ana başlık “Yüzünüzü yeniden keşfedin.”, açıklama “Fotoğraflarınızdan size özel bir 3D model. Her açıdan, tüm detaylarıyla.” metnini taşır. Dolu yeşil stüdyo eylemine altı çizili demo bağlantısı eşlik eder.

Sağdaki fildişi David başının ekranın sağ yarısına yumuşakça yayılan yeşil tel kafesi, ince elips yörüngesi, üç açı noktası ve burun ucu işareti keşif hissini kurar. Yüksek ayrıntılı SMK taramasının kaidesi çıkarılır, boyun zemine doğru yumuşakça silinir; seçilen AI yön görselindeki omuz siluetiyle piksel eşitliği iddia edilmez. Alt bölümler üç fotoğraf rehberi, gerçek 12 araç aralıkları, altı görünüm bilgisi, SSS ve yeşil kapanış davetidir.

Kapsam `/` anasayfası ile Simülasyon Stüdyosu'nun yükleme ve düzenleme ekranlarıdır. `/#/studio` bağlantısı stüdyoyu açar; `/?demo=1#/studio` doğrudan demo düzenleyicisini açar. `/studio` ve eski `?job` girişleri korunur. Stüdyonun mevcut açık zemin, yeşil vurgu, cam yüzey, hesaplama ve dışa aktarma akışları korunur.

**Key Characteristics:**
- Serin mint zemin ve ferah, soldan hizalı tipografi.
- Gerçek fildişi heykel üzerinde yarım yeşil tel kafes.
- Stüdyo ve demo için iki ayrı, belirgin giriş.
- Mobilde mesajın ardından gelen model ve bağımsız kontroller.
- Stüdyoda okunabilir cam paneller ve yeşil düzenleme kontrolleri.

## Colors

Renkler beyaz ve serin nötrlerin çevresinde, düşük doygunluklu yeşil-gri vurgularla çalışır. Ön bilgilerdeki değerler normatiftir.

### Primary
- **Derin yeşil (`accent`)**: Simülasyonu keşfet eylemi ve kapanış alanı; ana eylemin hover durumunda `accent-hover` kullanılır.
- **Tarama yeşili (`mesh-wire`)**: Gerçek David geometrisinin ekranın sağ yarısındaki çizgileri; azami opaklık (0.62), yüzeyin kameraya dönüklüğü ve yumuşak orta geçişle azalır.

### Neutral
- **Serin açık zemin (`page`)**: Sayfanın kesintisiz tabanı.
- **Yeşil-koyu mürekkep (`ink`)**: Başlık, marka ve seçili kontrol metni.
- **Sakin açıklama (`muted`)**: Gövde açıklamaları; `caption` yükleme / hata durum metninde kullanılır.
- **Hafif beyaz (`tools-surface`)**: Gerçek araç aralıklarının yüzeyi; `white` seçili açı, gezinme ve kapanış eylemi içindir. `header-action` üst stüdyo bağlantısının yüzeyidir.
- **Yumuşak başlık (`heading-soft`)**: Ana başlığın ikinci satırı.
- **Kontrol yatağı (`control-track`)**: Saydam beyaz açı seçici zemini; `control-text` seçilmemiş etiketler içindir. Gezinme `navigation-surface`, araç grupları `category-track` kullanır.
- **Fildişi heykel (`mesh-surface`)**: David dökümünün yeşil çizgilerin altında da görünür kalan yüzeyi. `process-surface` fotoğraf rehberini, `view-surface` altı görünüm dizinini gruplar.
- **Alt bilgi zemini (`footer`)**: Sayfanın kapanışını hafif ton farkıyla belirtir.
- **Odak yeşili (`focus`)**: Klavye odağını açık yüzeyler üzerinde görünür kılar.

Stüdyoda `studio-muted` açıklama ve etiketleri daha koyu tutar; `studio-glass` çalışma panellerinin daha opak cam yüzeyidir. `slider-fill` dolu ayar çubuğudur; güncel düzenleyicide boş bölüm `workbench-slider-track` kullanır. `workbench-glass` alt araç çekmecesinin yüzeyidir. Ortak `page`, `ink`, `accent` ve `focus` değerleri aynen kullanılır.

## Typography

**Display Font / Body Font:** Yerel sistem sans-serif ailesi; ön bilgilerdeki `display.fontFamily` tüm anasayfada miras alınır. Ayrı web fontu veya mono aile yoktur.

Sıkı harf aralıklı, orta ağırlıklı başlıklar temiz ve sakin bir ton verir. Hiyerarşi boyut ve boşlukla kurulur; etiketler okunabilir küçük yazı olarak kalır.

- **Display:** Soldan hizalı ana mesaj; orta ekranda (55px), mobilde (`clamp(39px,7.8vw,57px)`).
- **Headline:** Bölüm başlıkları; mobilde (31px). SSS başlığı masaüstünde (34px), kapanış (40px), mobilde (32px).
- **Title:** Süreç adımı başlığı; mobilde (17px).
- **Body:** Hero açıklaması; orta ekranda (15px), mobilde (14px). Alt bölüm açıklamaları (14–16px), satır yüksekliği (1.8–1.9); araç / karşılaştırma açıklamaları en çok (39ch).
- **Label:** Gezinme ve kısa açıklamalar (13px); ana eylem ve demo (15px), mobilde (13px). Araç aralıkları tabular rakamlar kullanır.

Stüdyo da aynı sistem ailesini kullanır; çalışma ekranındaki mono sınıflar aileyi miras alır. Yükleme başlığı (`clamp(32px,3.4vw,46px)`, ağırlık `550`, satır yüksekliği `1.13`), mobilde (31px) olur. Güncel düzenleyicinin başlığı ekran okuyucular için bulunur; görünür hiyerarşiyi kamera ve kategori kontrolleri kurar. Düzenleyici etiketleri (13px), mobilde (10px); değerler (17px), mobilde (13px) ve tabular rakamlarla okunur.

## Layout

Anasayfa başlığı ve hero en çok (1500px), yan dolguları (60px) genişliğindedir. Hero iki sütundur (%45 / %55); yükseklik `clamp(590px,calc(100svh - 190px),760px)` olur. Metin dikey ortalanır ve altta (100px) boşluk bırakır. Sağ model alanı kendi kontrol satırını ayırır. Alt bölümler en çok (1320px), dolguları (100px 60px); süreç (1.1fr / 1fr), araç ve sonraki bilgi alanları (1fr / 1.15fr), aralıkları (90px) kullanır. Yeşil kapanış en çok (1200px) genişliğindedir.

(1100px) ve altında başlık / hero yan dolguları (35px), hero sütunları (%46 / %54), yüksekliği (640px); bölüm yan dolguları (40px), sütun aralıkları (45px) olur. (900px) ve altında kapsül gezinme gizlenir; üst sağ stüdyo bağlantısı görünür kalır. Hero soldan hizalı mesajın altına (490px) model alanını yerleştirir. Tuval (435px), kontrol grubu (270px) genişlik ve alttan (5px) konum kullanır. Alt bölümler tek sütuna, (32px) aralığa ve (62px 24px) dolguya geçer. Altı görünüm üç sütunlu bilgi dizini olarak kalır. (1700px) ve üzerinde hero yüksekliği (760px) olur. Sürükleme dikey sayfa kaydırmasını engellemez (`touch-action: pan-y`).

Görsel kayıtlar `.impeccable/review/` altında `home-a-comp.png` ve 1440 / 768 / 390 genişliklerindeki anasayfa görüntüleridir. Yön kompozisyonunu ve gerçek modelin farklı siluetini birlikte değerlendirin. Responsive düzeltmeleri ayrıca 320–1440px aralığı ve 844×390 yatay görünümde, anasayfa / yükleme / düzenleyici ve açılan kontrollerle tarayıcıda doğrulanır. Çok kısa ekranlarda modelin ve kontrollerin minimum yüksekliği korunur, sayfa dikey kaydırılır.

Stüdyo gezinmesi kenarlardan ayrılan yüzer bir cam çubuktur: masaüstünde (70px) yükseklik, (12px 16px 0) dış boşluk ve (34px) köşe; mobilde (64px) yükseklik ve (10px) yan boşluk. Yükleme alanı en çok (1200px) genişliğindedir; (640px) ve altında fotoğraf alanları iki, (480px) ve altında tek sütuna geçer; aralık (12px) olur. Üst menü öğeleri dikey ortalanır; (1150px) ve altında çalışma alanı başlığı gizlenerek eylemlere alan bırakılır. Mobil sunucu adresi girdisi (16px) yazı kullanır. Uzun dosya adları kısaltılır; açıklama ve hata metinleri taşmadan sarılır.

Düzenleyici yatay, eşit iki öncesi / sonrası görüntüleme alanını ekran genişliğine yayar. Yükseklik (`calc(100dvh - 100px)`), en az (620px); mobilde (`calc(100dvh - 86px)`), en az (650px) olur. Alt cam araç çekmecesi ilk açılışta masaüstünde (224px), (640px) ve altında (284px) kompakt yüksekliğini normal flex akışında ayırır; modelin üzerine binmez. Üst tutamaç fareyle veya dokunarak yukarı çekildiğinde genişler, aşağı çekildiğinde varsayılan yüksekliğe kadar küçülür. Üst sınır görüntüleyicinin en az 290px, mobilde 270px kalmasını sağlar. Seçilen boyut aynı düzenleyicide korunur; yeni model veya sayfa yenilemesi kompakt başlangıcı geri getirir. Tutamaç odaktayken yukarı/aşağı okları 24px, Shift ile 64px değiştirir; Home veya çift tıklama varsayılanı, End en büyük boyutu seçer. Kategori değişimi görüntüleyici yüksekliğini değiştirmez. Kapalı çekmece otomatik yüksekliğe döner ve görüntüleyici büyür. Sahne masaüstünde üstten (45px), alttan (46px); (900px) ve altında üstten (90px), mobilde alttan (48px) kontrol boşluğu bırakır; Yeni fotoğraflar kamera kapsülünden ayrı satırdadır. Alt çekmece masaüstünde (16px), mobilde (10px) yan boşluk kullanır. Kategori araçları masaüstünde üç, mobilde iki sütundur. Beş kategori düğmesi mobilde üç sütunlu iki satıra yerleşir; yatayda gizlenmez. Tüm araçlar yoğun görünümde (1280px) ve üzerinde altı, (641–1279px) aralığında dört, mobilde iki sütundur; geniş ekranda 12 araç iki satırda görünür. Daha dar ekranlarda kalan araçlara çekmece içinden kaydırılarak erişilir. Kontrol gövdesi `min-height: 0` ile kalan alanı kullanır; araçlar ve ölçümler bu gövdede dikey kaydırılır. Alt bilgi ve geçmiş düğmeleri çekmecenin altında sabit görünür kalır; açıklama tek satırda üç noktayla kısalır. Son araca iç kaydırmayla erişilir. Altı kamera üst ortada, Yan yana / Perde seçimi alt ortada kalır.

## Elevation & Depth

Anasayfa derinliği gerçek 3D yüzey, arkada yeşil ışık (`blur(55px)`, mobilde `35px`) ve yumuşak zemin gölgesi (`blur(22px)`) ile kurulur. Araç aralıkları paneli (`0 15px 45px -25px #305e5425`), ana eylem (`0 9px 25px -13px #254e4c66`), aktif gezinme (`0 3px 12px #305e5409`) ve açı seçici (`0 5px 25px -14px #305e542b`) küçük yerel gölgeler taşır. Yalnız açı seçicinin anasayfada (`blur(18px)`) cam bulanıklığı vardır; yüzer bilgi kartları bu düzenin parçası değildir.

Yükleme ekranının stüdyo panelleri (`blur(18px)`) arka plan bulanıklığı, açık kenarlık ve (`0 12px 38px -24px #36594438`) gölge kullanır. Yapışkan başlık (`blur(22px)`) ile arkadaki içeriği yumuşatır. Üç geniş atmosfer lekesi `studio-orb-green`, `studio-orb-blue` ve `studio-orb-sage` renklerinde (48px) bulanıklık ve (`.6`) opaklıkla arka planda kalır; mobilde bulanıklık (32px), opaklık (`.5`) olur.

## Shapes

Anasayfanın eylem ve kontrol grupları kapsül biçimindedir. Süreç fotoğraf kompozisyonu ve yeşil kapanış geniş, yumuşak köşeler kullanır; araç paneli daha küçük köşelidir. Üç fotoğraf yuvası hafif eğilir, düz bilgi bölgeleri modelin çevresinde yüzer kartlara dönüşmez. Döndürme düğmesi, yörünge noktaları ve burun işareti daireseldir.

Yükleme panelleri ortak kart köşesini sürdürür; mobil yükleme kutuları (18px) köşelidir. Güncel düzenleyicide alt çekmece (30px), mobilde (24px) köşe kullanır; kamera ve karşılaştırma kapsülleri ortak yuvarlak dili korur.

## Components

### Buttons

Ana eylem dolu yeşil, beyaz yazılı kapsüldür; masaüstünde (54px), orta ekranda (48px), mobilde (46px) minimum yüksekliğindedir. Hover'da koyulaşır ve (2px) yükselir; active durumunda geri iner. İkincil üst eylem saydam beyazdır; demo girişi altı çizili metindir. Bağlantı, düğme ve açılır soru klavye odağında (2px) yeşil çerçeve ve (5px) dış aralık gösterir. Demo bağlantıları `/?demo=1#/studio` kullanır.

### Cards / Containers

Üç fotoğraf yuvası çizilmiş yüz işaretleriyle gerekli Ön / Sol çapraz / Sağ çapraz açılarını anlatır; hasta fotoğrafı değildir. Araç önizlemesinde Burun sırtı / Burun ucu / Kanatlar seçimi gerçek `TOOLS` tanımlarından gelen 6 / 3 / 3 araç adını ve min–max aralıklarını gösterir. Tanıtımda ayar sürgüsü yoktur; demo bağlantısı gerçek düzenleyiciyi açar. Altı görünüm dizini bilgilendiricidir; kamera düğmesi değildir. Üç SSS yerel `details/summary` ile açılır. Yeşil kapanışta beyaz stüdyo eylemi vardır.

### Navigation

Ortadaki kapsül Anasayfa / Nasıl çalışır bağlantılarını taşır; aktif sayfa beyaz yüzeyle ayrılır. Mobilde kapsül gizlenir, marka ve stüdyo eylemi görünür kalır. Marka anasayfaya döner; ilk klavye bağlantısı ana içeriğe atlar. “Nasıl çalışır” ve aşağı ok, belge kökünde yumuşak kaydırmayla bölüme gider; azaltılmış harekette kaydırma anlık olur.

### Interactive sculpture

SMK Open'ın yüksek ayrıntılı KAS2232 David başı taraması kaidesi çıkarılarak (119.999 üçgen) yerel GLB olarak kullanılır. Sekiz Taubin geçişi ve düzgün verteks normalleri yüzeyi yumuşatır. Tel kafes aynı yüzeyin üçgen koordinatlarından shader ile üretilir; ayrı, yüzeyi kesen düşük detaylı geometri kullanılmaz. Fildişi malzeme pürüzlülüğü (0.43), metalikliği (0) olur. İnce yeşil çizgiler kamera yönüne göre sağ yarıya (-0.12 / 0.42) aralığında yumuşakça yayılır; azami opaklık (0.62), çizgi kenarı (0.65 türev genişliği) ve yüzey yönüyle azalır. Poz (−0.24 radyan) yukarı eğilir; model yüksekliği (3.7), kamera (34°), portre (38°), piksel oranı üst sınırı (1.75) korunur. Tuval maskesi %72–92 arasında boynu zemine soldurur.

Sürükleme modeli çevirir; yakınlaştırma ve pan kapalıdır. Ön / 45° / Profil kapsülü ve yörünge üzerindeki üç nokta aynı görünüm seçimini yapar ve otomatik dönüşü durdurur. Kamera hedefleri sırasıyla (0 / π÷4 / π÷2) açılarındadır; başlangıç 45° olur. Döndürme düğmesi otomatik dönüşü yönetir; hız (0.5), sönümleme (0.055) olur. Burun ucu işareti modelle birlikte projekte edilir; yüz kameraya dönükken görünür, düğme kısa açıklamayı açar. Azaltılmış hareket başlangıç dönüşünü kapatır ve tercih değişiklikleri izlenir; CSS geçişleri / animasyonları kaldırılır. Görünmeyen sahnede çizim durur. Yükleme ve hata metinleri okunabilir durum bildirir.

Görünür kaynak bağlantısı **David başı · SMK Open · Public Domain** metnini taşır. Ayrıntılı kaynak, haklar ve işleme kaydı `frontend/public/models/SOURCE.md` içindedir. Heykel örnek modeldir; kişiye özgü rekonstrüksiyon değildir. Önceki Lee Perry-Smith dosyası ve CC BY 3.0 lisansı depoda korunur; güncel anasayfa bu modeli kullanmaz.

### Studio workspace

Demo girişleri anasayfayla aynı `david-head.glb` dosyasını açar; ayrı prosedürel kafa kullanılmaz. Yerel model asenkron yüklenir; yükleme iptali, Türkçe hata ve yeniden deneme akışı vardır. Düzenleme için yükseklik 0.24 metreye normalleştirilir ve yüz +z yönüne hizalanır. Burun maskesi saç ve yanakları dışarıda tutar; 12 araç, ölçümler, geçmiş ve dışa aktarma aynı heykel geometrisinde çalışır. Bu ölçek örnek simülasyon içindir, kişiye ait metrik tarama değildir. Fildişi malzeme değerleri tanıtımla ortaktır. Demoda tam kafa kadrajı 1.35 pay kullanır; kişisel modelin 1.2 payı değişmez.


Yüzer cam başlıkta anasayfanın özgün SVG yüz ikonu ve burun 3D yazısı korunur; logo ayrı bir anasayfa bağlantısıdır. Sağ üstteki kenarlıklı Anasayfa kapsül bağlantısı mobilde de erişilir; dışa aktarma menüsü varken mobilde yalnızca ok ikonu gösterilir. Bağlantı yüksekliği masaüstünde (42px), mobilde (38px); mobilde stüdyo adı rozeti gizlenir. Atmosfer duraklatma düğmesi yanında kalır. Üç bulanık leke (12s / 17s / 15s) sürelerle `translate3d(-6vw,-4vh,0) scale(.9)` ile `translate3d(18vw,14vh,0) scale(1.18)` arasında hareket eder; ikinci leke ters yönde başlar. Arka plan halkası (14s) süreyle ayrı hareket eder. `studio-still` her iki hareketi kapatır. Azaltılmış hareket tercihi başlangıç hareketini kapatır; tercih değişikliği izlenir ve CSS atmosfer animasyonunu devre dışı bırakır. Duraklatma yalnızca dekoratif arka planı yönetir.

Yükleme ekranı örnek model girişini, üç adımlı ilerlemeyi, gerekli / isteğe bağlı fotoğraf kutularını ve açılır sunucu bağlantısını aynı cam dünyasında sunar. Fotoğraf kutuları klavye odağı, sürükleme ve dosya seçimini korur. Cam panellerde sınır ve hover rengi ayırt edilir; stüdyo odağı (2px) yeşil çerçeve ve (4px) dış boşluk kullanır.

Güncel düzenleyici kullanıcının seçtiği A düzenidir: varsayılan Yan yana karşılaştırma ve sağ 45° kamera; altta Burun sırtı / Burun ucu / Kanatlar / Ölçümler / Tüm araçlar sekmeleri olan cam çekmece bulunur. Tüm araçlar 12 aracı içerir. Çekmece açılıp kapanır, kategoriyi değiştirmek çekmeceyi açar. Yüz geometrisinin sınır merkezi kamera hedefini belirler ve kafa görünür alana sığdırılır. Kamera / karşılaştırma kontrolleri kafa için ayrılan sahnenin dışındadır.

Çekmece (`blur(24px)`) bulanıklık ve (`0 12px 45px -22px #315c4b36`) gölge taşır. Yeşil aralık çubuğu (4px), beyaz tutamaç (17px) kullanır. Araç etiketlerinin zemini normal, seçili ve hover durumlarında saydamdır; renkli etkin arka plan eklenmez. Tüm araçlar görünümünde aralık uç etiketleri gizlenir; yerel range girdisinin sınırları ve tam ad / açıklama / aralık içeren ipucu korunur. Diğer kategorilerde uç etiketleri görünür. Ölçümler sekmesi etiketli Öncesi / Sonrası / Fark değerlerini (1280px) ve üzerinde beş, (641–1279px) aralığında iki, mobilde bir sütunda sunar. Fazla kartlara çekmecenin içindeki dikey kaydırmayla erişilir; yatay kaydırma gerekmez. Aynı sekme ölçüm çizgilerini, fark haritasını ve mevcutsa doku / stüdyo ışığı seçimini toplar. Perde karşılaştırmasında ölçüm katmanları da kendi model sarmalayıcısıyla kırpılır; perde sürükleme ve klavyeyle çalışır. Geri / ileri alma kaydedilen araç değerlerini geri getirir.

Üst çubuktaki Dışa aktar menüsü üç mevcut çıktıyı sunar: 3D model + JSON, Pafta PNG ve Pafta PDF. Düzenleme çekmecesi modelin üzerine yerleştirilmez; görünümü sadeleştirmek için gizlenir. Mevcut deformasyon, ölçüm ve dışa aktarma hesapları korunur.

Görünümün sağ üstündeki kamera araçları Döndür / Taşı, Kamerayı ortala ve Tam ekran eylemlerini toplar. Taşı seçiliyken tek parmak veya sol fareyle sürükleme kamera konumu ve hedefini ekran düzleminde birlikte kaydırır; sağ fare ve iki parmakla taşıma da kullanılabilir. İki karşılaştırma kamerası eşleşir. Ortala seçili referans görünümünün kadrajına döner. Tam ekran yalnızca görüntüleyiciyi büyütür; araç çekmecesi ve üst menü dışarıda kalır. Destekleniyorsa tarayıcının tam ekranı, aksi hâlde pencereyi dolduran görünüm kullanılır. Çık düğmesi veya Esc önceki düzene döner; model, araç değerleri ve karşılaştırma modu korunur. Dışarıdaki kontroller tam ekranda odak alamaz; çıkış odağı Tam ekran düğmesine geri verir. (1200px) ve altında kamera araçları referans kapsülünün altındaki ayrı satıra geçer; sahne üstten (108px), etiketler (114px) konumlanır. Mobilde (36px) ikon düğmeleri erişilebilir Türkçe adlarını korur. Anasayfanın heykel kontrolleri bu değişiklikten etkilenmez.

### Doğrudan tut–çek

Sol kenardaki **3B tut-çek** kapsülü isteğe bağlı profil düzenlemesini açar. Sonrası modelindeki kemer ve uç noktaları yeşil/beyaz küçük tutamaçlarla görünür; dar ekranda birbirlerinden ayrılır ve ince bağlantılar gerçek anatomik noktayı gösterir. Hover/odakta etiket ve canlı değer açılır. Yeşil seçili durum, görünür klavye odağı ve mobil ikon düğmesi mevcut stüdyo kontrol dilini sürdürür. Tutamaç sürüklemesi kamera hareketiyle karışmaz. Ayrıntı: `docs/DOGRUDAN_DUZENLEME.md`.

### Burun şablonları kataloğu

Sol kenar çubuğunun altındaki ikincil katalog kapsülü, alt karşılaştırma kapsülünden ve kaynak bilgisinden ayrı kalır; mobilde erişilebilir adı korunan (36px) ikon düğmesidir. Katalog sağda (620px) genişlik, en çok (900px) yükseklik, (16px) dış boşluk ve (26px) köşeyle açılan yerel bir `dialog` kullanır. Mobilde kenar boşluğu (10px), köşe (23px) olur. Başlık ve seçim altlığı sabittir; iç gövde dikey kayar. Açık nötr panel, gri heykel yakın planları ve seçili kartta yeşil çizgi mevcut stüdyo dünyasını sürdürür. Altı stil masaüstünde üç, (580px) ve altında iki sütundur. Büyük önizlemede 45° / Profil seçimi vardır. Stili seç düğmesi yalnızca arayüz seçimini kaydeder; model uygulanmış gibi gösterilmez. Kapatma, arka perde ve Esc taslağı iptal eder; odak katalog düğmesine geri döner. Görseller altı ayrı, pürüzsüz gri porselen burun çalışmasıdır; her yerel WebP iki açıyı aynı dosyada taşır. Seçilen kare görünüm oranı korunarak bütünüyle gösterilir; siluet kesilmez veya esnetilmez. Yapay zekâyla üretilen bu görseller David geometrisinden türetilmez; gerçek model presetleri değildir.

## Do's and Don'ts

Stüdyo üst çubuğu eşit genişlikte iki yan sütun ve otomatik başlık sütunu kullanır; Simülasyon Stüdyosu yazısı butonların genişliğinden bağımsız olarak çubuğun gerçek merkezindedir. (1380px) ve altında atmosfer kontrolü ikonlaşır; (1150px) ve altında başlık gizlenerek eylemlere alan ayrılır. (359px) ve altında marka yazısı gizlenir, özgün logo ve erişilebilir anasayfa adı korunur. Görüntüleyicinin sağ altındaki Yüzey ışığı anahtarı mevcut kapsül dilini kullanır; mobilde (36px) güneş ikonuna geçer. Seçili durum yeşil ve `role=switch`/`aria-checked` ile belirtilir. Bölge ışığı olmayan modellerde veya Stüdyo modunda devre dışıdır. Yeni parlaklık kapatıldığında önceki fotoğraf gölgelemesi ve mevcut hesaplama/Pafta akışı korunur.

### Do:
- **Do** Onaylanan A yönündeki ferah mint zemini, soldan hizalı mesajı ve sağdaki gerçek heykel sahnesini koruyun.
- **Do** Mobilde mesajı, modeli ve dönüş kontrollerini ayrı okunabilir alanlarda tutun.
- **Do** Dönüşü durdurma, açı seçimi, klavye odağı ve azaltılmış hareket davranışlarını koruyun.
- **Do** SMK Open Public Domain kaynağını ve yerel kaynak kaydını koruyun.
- **Do** Stüdyonun atmosfer duraklatmasını, azaltılmış hareketi ve çekmecenin kendi alanını ve kamera / karşılaştırma kontrollerini koruyun.

### Don't:
- **Don't** Görsel uyarlama sırasında mevcut model hesapları, ölçüm veya dışa aktarma akışlarını değiştirmeyin.
- **Don't** Gerçek etkileşimli heykeli statik bir kafa görseliyle değiştirmeyin.
- **Don't** Mobilde model açıklaması veya dönüş kontrollerini başka içerikle örtmeyin.
- **Don't** Gerçek David taramasını idealize edilmiş AI yön görselinin birebir kopyası olarak sunmayın.


3B tut-çek ve Burun şablonları düğmeleri model tuvali yerine sol kenar çubuğunun altındaki ayrı aksiyon alanındadır. Masaüstünde soldan24px, tablet/telefonda16px hizalanır; 900px altında ikonlaşır. Uzun kayıt listesi bu alanın üstünde bağımsız kayar; düğmeler kayıtların üzerine binmez ve tam ekranda aynı sol hizayı korur.
