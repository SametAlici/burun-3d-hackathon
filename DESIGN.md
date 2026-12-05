---
name: Burun 3D — Anasayfa ve Stüdyo
description: Açık, serin ve buzlu cam yüzeylerle etkileşimli bir 3D perspektif.
colors:
  page: "#f6f8f8"
  ink: "#243b3b"
  muted: "#657674"
  accent: "#305e54"
  accent-hover: "#244c43"
  glass: "rgba(255, 255, 255, .7)"
  white: "#fff"
  heading-soft: "#789087"
  control-track: "#e9eeeb"
  control-text: "#4c6557"
  caption: "#53695b"
  focus: "#527f70"
  mesh-surface: "#e7efec"
  mesh-wire: "#658f88"
  footer: "#edf1ee"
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
    fontSize: "clamp(48px, 5.1vw, 72px)"
    fontWeight: 580
    lineHeight: 1.07
    letterSpacing: "-.04em"
  headline:
    fontSize: "clamp(32px, 3.3vw, 46px)"
    fontWeight: 550
    lineHeight: 1.12
    letterSpacing: "-.04em"
  title:
    fontSize: "24px"
    fontWeight: 550
    lineHeight: 1.23
    letterSpacing: "-.035em"
  body:
    fontSize: "16px"
    lineHeight: 1.65
    letterSpacing: "-.01em"
  label:
    fontSize: "13px"
    fontWeight: 550
rounded:
  card: "22px"
  card-mobile: "18px"
  pill: "28px"
  navigation-item: "24px"
  angle-item: "15px"
  studio-header: "34px"
  workbench-drawer: "30px"
  workbench-drawer-mobile: "24px"
spacing:
  card: "23px"
  card-mobile: "17px"
  header-inline: "44px"
  mobile-grid-gap: "13px"
  workbench-drawer: "24px 26px 13px"
  workbench-drawer-mobile: "20px 13px 12px"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.white}"
    rounded: "{rounded.pill}"
    padding: "0 24px"
  button-primary-hover:
    backgroundColor: "{colors.accent-hover}"
  button-secondary:
    backgroundColor: "{colors.white}"
    textColor: "{colors.ink}"
    rounded: "{rounded.navigation-item}"
    padding: "13px 19px"
  glass-card:
    backgroundColor: "{colors.glass}"
    textColor: "{colors.ink}"
    rounded: "{rounded.card}"
    padding: "{spacing.card}"
  angle-control:
    textColor: "{colors.control-text}"
    rounded: "{rounded.angle-item}"
  angle-control-selected:
    backgroundColor: "{colors.white}"
    textColor: "{colors.ink}"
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
    height: "252px"
---

# Design System: Burun 3D — Anasayfa ve Stüdyo

## Overview

**Creative North Star: "Yeni bir perspektif"**

Kullanıcının seçtiği dünya; serin açık zemin, beyaz hafif buzlu cam kutular ve yeşil-gri tel kafes insan kafasıdır. Apple'ın yeni materyal dilinden ilham alan hafiflik, sakin sistem yazısı ve bol boşlukla kurulur. Bu belge tamamlanmış anasayfanın ve aynı görsel dünyaya uyarlanan stüdyonun mevcut değerlerini kaydeder; yeni bir görsel yön önermez.

Kafa gerçek bir 3D tarama geometrisidir ve etkileşimlidir. Bilgi kartları modelin çevresinde hafifçe eğilir; dar ekranda kafa ve kontrol alanının altına geçer. Malzeme derinliği içeriğin okunmasını destekler.

Kapsam `/` anasayfası ile Simülasyon Stüdyosu'nun yükleme ve düzenleme ekranlarıdır. `/#/studio` bağlantısı stüdyoyu açar; `/studio` ve eski `?job` girişleri korunur. Stüdyo aynı açık zemin, yeşil vurgu ve cam yüzeyleri çalışma ekranlarına taşır; mevcut hesaplama ve dışa aktarma akışları korunur.

**Key Characteristics:**
- Serin açık zemin üzerinde hafif buzlu beyaz cam.
- Yeşil-gri gerçek tel kafes taraması ve sakin etkileşim.
- Koyu yeşil tek ana eylem; yumuşak ikincil başlıklar.
- Mobilde modelin altında okunabilir kart ızgarası.
- Stüdyoda sakin atmosfer, okunabilir cam paneller ve yeşil düzenleme kontrolleri.

## Colors

Renkler beyaz ve serin nötrlerin çevresinde, düşük doygunluklu yeşil-gri vurgularla çalışır. Ön bilgilerdeki değerler normatiftir.

### Primary
- **Derin yeşil (`accent`)**: Simülasyonu keşfet eylemi; hover durumunda `accent-hover` kullanılır.
- **Tarama yeşili (`mesh-wire`)**: Gerçek geometri üzerindeki çizgiler; çizgi malzemesinin opaklığı (0.46) katmanı hafif tutar.

### Neutral
- **Serin açık zemin (`page`)**: Sayfanın kesintisiz tabanı.
- **Yeşil-koyu mürekkep (`ink`)**: Başlık, marka ve seçili kontrol metni.
- **Sakin açıklama (`muted`)**: Gövde açıklamaları; `caption` model yönergeleri ve alt bilgi için kullanılır.
- **Buzlu beyaz (`glass`)**: Bilgi kartlarının yarı saydam yüzeyi; `white` eylem ve seçili navigasyon yüzeyidir.
- **Yumuşak başlık (`heading-soft`)**: Ana başlığın ikinci satırı.
- **Kontrol yatağı (`control-track`)**: Açı seçicinin ortak zemini; `control-text` seçilmemiş etiketler içindir.
- **Tarama yüzeyi (`mesh-surface`)**: Tel kafesin arkasında geometriyi okunur tutar.
- **Alt bilgi zemini (`footer`)**: Sayfanın kapanışını hafif ton farkıyla belirtir.
- **Odak yeşili (`focus`)**: Klavye odağını açık yüzeyler üzerinde görünür kılar.

Stüdyoda `studio-muted` açıklama ve etiketleri daha koyu tutar; `studio-glass` çalışma panellerinin daha opak cam yüzeyidir. `slider-fill` dolu ayar çubuğudur; güncel düzenleyicide boş bölüm `workbench-slider-track` kullanır. `workbench-glass` alt araç çekmecesinin yüzeyidir. Ortak `page`, `ink`, `accent` ve `focus` değerleri aynen kullanılır.

## Typography

**Display Font / Body Font:** Yerel sistem sans-serif ailesi; ön bilgilerdeki `display.fontFamily` tüm anasayfada miras alınır. Ayrı web fontu veya mono aile yoktur.

Sıkı harf aralıklı, orta ağırlıklı başlıklar temiz ve sakin bir ton verir. Hiyerarşi boyut ve boşlukla kurulur; etiketler okunabilir küçük yazı olarak kalır.

- **Display:** Ana mesaj; mobilde (`clamp(39px, 8.9vw, 56px)`, satır yüksekliği `1.1`).
- **Headline:** Süreç bölümünün başlığı; mobilde (34px).
- **Title:** Kart başlığı; mobilde (18px). Hassas araç ve karşılaştırma kartlarının daha küçük yerel başlıkları korunur.
- **Body:** Ana açıklama; mobilde (14px, satır yüksekliği `1.7`). Kart açıklamaları (13px, masaüstünde `1.65`, mobilde `1.6`). Süreç açıklamalarında azami satır uzunluğu (60ch).
- **Label:** Navigasyon ve kısa açıklamalar. Model yönergesi, alt bilgi ve kart etiketleri (13px).

Stüdyo da aynı sistem ailesini kullanır; çalışma ekranındaki mono sınıflar aileyi miras alır. Yükleme başlığı (`clamp(32px,3.4vw,46px)`, ağırlık `550`, satır yüksekliği `1.13`), mobilde (31px) olur. Güncel düzenleyicinin başlığı ekran okuyucular için bulunur; görünür hiyerarşiyi kamera ve kategori kontrolleri kurar. Düzenleyici etiketleri (13px), mobilde (10px); değerler (17px), mobilde (13px) ve tabular rakamlarla okunur.

## Layout

Başlık en çok (1320px), ana deneyim (1440px), kafa ve kart sahnesi (1190px), süreç bölümü (1150px) genişliğindedir. Masaüstünde ortalanmış başlık ve ana eylemin altında kafa bulunur; dört kart iki yana serbest yerleşir. Alt süreç üç sütunlu, aralıklı bir düzendir.

(1050px) ve altında sahne ve kartlar daralır. (760px) ve altında gezinme sadeleşir, üst sağ eylem gizlenir; hero eylemi korunur. Kafa alanının ardından iki sütunlu kart ızgarası gelir. Izgaranın üst dolgusu (482px), açıklama satırı (405px) ve döndürme kontrolleri (432px) için ayrı alan ayırır. Kartlar (13px) aralıkla yerleşir; süreç tek sütuna geçer. Model açıklaması, kontroller ve ilk kart satırı birbiriyle çakışmamalıdır.

(1550px) ve üzerinde başlık ve model sahnesi büyür. Dar ekranda sürükleme dikey sayfa kaydırmasını engellemez (`touch-action: pan-y`).

Stüdyo gezinmesi kenarlardan ayrılan yüzer bir cam çubuktur: masaüstünde (70px) yükseklik, (12px 16px 0) dış boşluk ve (34px) köşe; mobilde (64px) yükseklik ve (10px) yan boşluk. Yükleme alanı en çok (1200px) genişliğindedir; (640px) ve altında fotoğraf alanları iki sütuna geçer, aralık (12px) olur.

Düzenleyici yatay, eşit iki öncesi / sonrası görüntüleme alanını ekran genişliğine yayar. Yükseklik (`calc(100dvh - 100px)`), en az (620px); mobilde (`calc(100dvh - 86px)`), en az (650px) olur. Alt cam araç çekmecesi ilk açılışta masaüstünde (224px), (640px) ve altında (252px) kompakt yüksekliğini normal flex akışında ayırır; modelin üzerine binmez. Üst tutamaç fareyle veya dokunarak yukarı çekildiğinde genişler, aşağı çekildiğinde varsayılan yüksekliğe kadar küçülür. Üst sınır görüntüleyicinin en az 290px, mobilde 270px kalmasını sağlar. Seçilen boyut aynı düzenleyicide korunur; yeni model veya sayfa yenilemesi kompakt başlangıcı geri getirir. Tutamaç odaktayken yukarı/aşağı okları 24px, Shift ile 64px değiştirir; Home veya çift tıklama varsayılanı, End en büyük boyutu seçer. Kategori değişimi görüntüleyici yüksekliğini değiştirmez. Kapalı çekmece otomatik yüksekliğe döner ve görüntüleyici büyür. Sahne masaüstünde üstten (45px), alttan (46px); mobilde (90px / 48px) kontrol boşluğu bırakır. Alt çekmece masaüstünde (16px), mobilde (10px) yan boşluk kullanır. Kategori araçları üç sütundur. Tüm araçlar yoğun görünümde (1280px) ve üzerinde altı, (641–1279px) aralığında dört, mobilde iki sütundur; geniş ekranda 12 araç iki satırda görünür. Daha dar ekranlarda kalan araçlara çekmece içinden kaydırılarak erişilir. Kontrol gövdesi `min-height: 0` ile kalan alanı kullanır; araçlar ve ölçümler bu gövdede dikey kaydırılır. Alt bilgi ve geçmiş düğmeleri çekmecenin altında sabit görünür kalır; açıklama tek satırda üç noktayla kısalır. Son araca iç kaydırmayla erişilir. Altı kamera üst ortada, Yan yana / Perde seçimi alt ortada kalır.

## Elevation & Depth

Derinlik hafif cam katmanları, bulanık yeşil hale ve zemin gölgesiyle kurulur. Kartlar arka plan bulanıklığı (`blur(24px) saturate(135%)`) ve beyaz iç ışık kullanır. Bu materyal kullanıcının açık tercihidir. Kartların ortak gölgesi (`0 15px 45px -15px rgba(47, 76, 69, .14), inset 0 1px 0 rgba(255,255,255,.95)`) yüzerlik sağlar. Ana eylemin gölgesi (`0 8px 20px -8px #254e4c55`) daha küçüktür. Seçili gezinme ve açı kontrollerinde küçük yerel gölgeler vardır.

Yükleme ekranının stüdyo panelleri (`blur(18px)`) arka plan bulanıklığı, açık kenarlık ve (`0 12px 38px -24px #36594438`) gölge kullanır. Yapışkan başlık (`blur(22px)`) ile arkadaki içeriği yumuşatır. Üç geniş atmosfer lekesi `studio-orb-green`, `studio-orb-blue` ve `studio-orb-sage` renklerinde (48px) bulanıklık ve (`.6`) opaklıkla arka planda kalır; mobilde bulanıklık (32px), opaklık (`.5`) olur.

## Shapes

Cam kartlar yumuşak köşeli; eylem ve gezinme kapsül biçimindedir. Kart köşeleri mobilde küçülür. Döndürme düğmesi dairedir. Üç fotoğraf minyatürü ve karşılaştırma çizimi daha küçük yuvarlatılmış yuvalarda bulunur. Masaüstündeki hafif kart eğimleri mobilde küçülür; okunabilir içerik yerleşimi önceliklidir.

Yükleme panelleri ortak kart köşesini sürdürür; mobil yükleme kutuları (18px) köşelidir. Güncel düzenleyicide alt çekmece (30px), mobilde (24px) köşe kullanır; kamera ve karşılaştırma kapsülleri ortak yuvarlak dili korur.

## Components

### Buttons

Ana eylem dolu yeşil, beyaz yazılı kapsüldür; en az (48px), mobilde (46px) yüksekliğindedir. Hover'da koyulaşır ve (2px) yükselir; active durumunda geri iner. İkincil üst eylem beyaz yüzeylidir. Bağlantılar ve düğmeler klavye odağında (3px) yeşil çerçeve ve (5px) dış aralık gösterir.

### Cards / Containers

Dört buzlu bilgi kartı fotoğraf başlangıcını, 12 aracı, açı seçimini ve karşılaştırmayı anlatır. Araç kartındaki minyatür ayar çizgileri tanıtım çizimidir. Gerçek açı düğmeleri dışında bu çizimleri etkileşimli kontrol gibi sunmayın. Kartların ortak malzemesi ve boşluk tokenları korunur.

### Navigation

Ortadaki kapsül gezinmede aktif sayfa beyaz yüzeyle ayrılır. Mobilde mevcut anasayfa maddesi gizlenir, stüdyo bağlantısı görünür kalır. Marka anasayfaya döner; stüdyo içinde ayrı geri bağlantısı vardır.

### Interactive wireframe scan

Lee Perry-Smith taraması açık yüzey ve yarı saydam tel kafesle işlenir; fotoğraf veya önceden döndürülmüş video değildir. Sürükleme modeli çevirir; yakınlaştırma ve pan kapalıdır. Ön / 45° / Profil düğmeleri görünümü seçer ve otomatik dönüşü durdurur. Oynat/duraklat düğmesi dönüşü yönetir. Kullanıcının azaltılmış hareket tercihi başlangıç dönüşünü kapatır; CSS animasyon ve geçişleri de kaldırılır. Kart girişleri normal koşullarda (1.1s) sürer ve kademeli gelir. Yükleme ve hata durumları okunabilir metinle açıklanır.

Örnek model atfı alt bilgide ve yerel `/models/LeePerrySmith_License.txt` bağlantısında korunur: **Lee Perry-Smith · CC BY 3.0**. Bu tarama etkileşimli örnek model olarak etiketlenir.

### Studio workspace

Yüzer cam başlıkta anasayfanın özgün SVG yüz ikonu ve burun 3D yazısı korunur; logo ayrı bir anasayfa bağlantısıdır. Sağ üstteki kenarlıklı Anasayfa kapsül bağlantısı mobilde de erişilir; dışa aktarma menüsü varken mobilde yalnızca ok ikonu gösterilir. Bağlantı yüksekliği masaüstünde (42px), mobilde (38px); mobilde stüdyo adı rozeti gizlenir. Atmosfer duraklatma düğmesi yanında kalır. Üç bulanık leke (12s / 17s / 15s) sürelerle `translate3d(-6vw,-4vh,0) scale(.9)` ile `translate3d(18vw,14vh,0) scale(1.18)` arasında hareket eder; ikinci leke ters yönde başlar. Arka plan halkası (14s) süreyle ayrı hareket eder. `studio-still` her iki hareketi kapatır. Azaltılmış hareket tercihi başlangıç hareketini kapatır; tercih değişikliği izlenir ve CSS atmosfer animasyonunu devre dışı bırakır. Duraklatma yalnızca dekoratif arka planı yönetir.

Yükleme ekranı örnek model girişini, üç adımlı ilerlemeyi, gerekli / isteğe bağlı fotoğraf kutularını ve açılır sunucu bağlantısını aynı cam dünyasında sunar. Fotoğraf kutuları klavye odağı, sürükleme ve dosya seçimini korur. Cam panellerde sınır ve hover rengi ayırt edilir; stüdyo odağı (2px) yeşil çerçeve ve (4px) dış boşluk kullanır.

Güncel düzenleyici kullanıcının seçtiği A düzenidir: varsayılan Yan yana karşılaştırma ve sağ 45° kamera; altta Burun sırtı / Burun ucu / Kanatlar / Ölçümler / Tüm araçlar sekmeleri olan cam çekmece bulunur. Tüm araçlar 12 aracı içerir. Çekmece açılıp kapanır, kategoriyi değiştirmek çekmeceyi açar. Yüz geometrisinin sınır merkezi kamera hedefini belirler ve kafa görünür alana sığdırılır. Kamera / karşılaştırma kontrolleri kafa için ayrılan sahnenin dışındadır.

Çekmece (`blur(24px)`) bulanıklık ve (`0 12px 45px -22px #315c4b36`) gölge taşır. Yeşil aralık çubuğu (4px), beyaz tutamaç (17px) kullanır. Araç etiketlerinin zemini normal, seçili ve hover durumlarında saydamdır; renkli etkin arka plan eklenmez. Tüm araçlar görünümünde aralık uç etiketleri gizlenir; yerel range girdisinin sınırları ve tam ad / açıklama / aralık içeren ipucu korunur. Diğer kategorilerde uç etiketleri görünür. Ölçümler sekmesi beş yatay ölçüm kartında etiketli Öncesi / Sonrası / Fark değerlerini sunar; (1100px) altında kartlar en az (185px) genişlikle yatay kaydırılır. Aynı sekme ölçüm çizgilerini, fark haritasını ve mevcutsa doku / stüdyo ışığı seçimini toplar. Perde karşılaştırmasında ölçüm katmanları da kendi model sarmalayıcısıyla kırpılır; perde sürükleme ve klavyeyle çalışır. Geri / ileri alma kaydedilen araç değerlerini geri getirir.

Üst çubuktaki Dışa aktar menüsü üç mevcut çıktıyı sunar: 3D model + JSON, Pafta PNG ve Pafta PDF. Düzenleme çekmecesi modelin üzerine yerleştirilmez; görünümü sadeleştirmek için gizlenir. Mevcut deformasyon, ölçüm ve dışa aktarma hesapları korunur.

## Do's and Don'ts

### Do:
- **Do** Kullanıcının seçtiği serin açık, beyaz buzlu cam ve yeşil-gri tarama dünyasını koruyun.
- **Do** Mobilde kafayı, model açıklamasını, kontrolleri ve kartları ayrı okunabilir alanlarda tutun.
- **Do** Dönüşü durdurma, açı seçimi, klavye odağı ve azaltılmış hareket davranışlarını koruyun.
- **Do** Yerel örnek model lisansını ve görünür CC BY 3.0 atfını koruyun.
- **Do** Stüdyonun atmosfer duraklatmasını, azaltılmış hareketi ve çekmecenin kendi alanını ve kamera / karşılaştırma kontrollerini koruyun.

### Don't:
- **Don't** Görsel uyarlama sırasında mevcut model hesapları, ölçüm veya dışa aktarma akışlarını değiştirmeyin.
- **Don't** Gerçek etkileşimli taramayı statik bir kafa görseliyle değiştirmeyin.
- **Don't** Mobilde kartları model açıklaması veya dönüş kontrollerinin üzerine bindirmeyin.
