---
name: Burun 3D — Anasayfa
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
spacing:
  card: "23px"
  card-mobile: "17px"
  header-inline: "44px"
  mobile-grid-gap: "13px"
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
---

# Design System: Burun 3D — Anasayfa

## Overview

**Creative North Star: "Yeni bir perspektif"**

Kullanıcının seçtiği dünya; serin açık zemin, beyaz hafif buzlu cam kutular ve yeşil-gri tel kafes insan kafasıdır. Apple'ın yeni materyal dilinden ilham alan hafiflik, sakin sistem yazısı ve bol boşlukla kurulur. Bu belge tamamlanmış anasayfanın mevcut değerlerini kaydeder; yeni bir görsel yön önermez.

Kafa gerçek bir 3D tarama geometrisidir ve etkileşimlidir. Bilgi kartları modelin çevresinde hafifçe eğilir; dar ekranda kafa ve kontrol alanının altına geçer. Malzeme derinliği içeriğin okunmasını destekler.

Bu kapsam `/` anasayfasıdır. `/#/studio` bağlantısı mevcut Simülasyon Stüdyosu'nu açar; `/studio` ve eski `?job` girişleri de korunur. Stüdyonun tasarımı sonraki işe bırakılmıştır; bu dünyanın tokenları mevcut stüdyo ekranlarına topluca uygulanmaz.

**Key Characteristics:**
- Serin açık zemin üzerinde hafif buzlu beyaz cam.
- Yeşil-gri gerçek tel kafes taraması ve sakin etkileşim.
- Koyu yeşil tek ana eylem; yumuşak ikincil başlıklar.
- Mobilde modelin altında okunabilir kart ızgarası.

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

## Typography

**Display Font / Body Font:** Yerel sistem sans-serif ailesi; ön bilgilerdeki `display.fontFamily` tüm anasayfada miras alınır. Ayrı web fontu veya mono aile yoktur.

Sıkı harf aralıklı, orta ağırlıklı başlıklar temiz ve sakin bir ton verir. Hiyerarşi boyut ve boşlukla kurulur; etiketler okunabilir küçük yazı olarak kalır.

- **Display:** Ana mesaj; mobilde (`clamp(39px, 8.9vw, 56px)`, satır yüksekliği `1.1`).
- **Headline:** Süreç bölümünün başlığı; mobilde (34px).
- **Title:** Kart başlığı; mobilde (18px). Hassas araç ve karşılaştırma kartlarının daha küçük yerel başlıkları korunur.
- **Body:** Ana açıklama; mobilde (14px, satır yüksekliği `1.7`). Kart açıklamaları (13px, masaüstünde `1.65`, mobilde `1.6`). Süreç açıklamalarında azami satır uzunluğu (60ch).
- **Label:** Navigasyon ve kısa açıklamalar. Model yönergesi, alt bilgi ve kart etiketleri (13px).

## Layout

Başlık en çok (1320px), ana deneyim (1440px), kafa ve kart sahnesi (1190px), süreç bölümü (1150px) genişliğindedir. Masaüstünde ortalanmış başlık ve ana eylemin altında kafa bulunur; dört kart iki yana serbest yerleşir. Alt süreç üç sütunlu, aralıklı bir düzendir.

(1050px) ve altında sahne ve kartlar daralır. (760px) ve altında gezinme sadeleşir, üst sağ eylem gizlenir; hero eylemi korunur. Kafa alanının ardından iki sütunlu kart ızgarası gelir. Izgaranın üst dolgusu (482px), açıklama satırı (405px) ve döndürme kontrolleri (432px) için ayrı alan ayırır. Kartlar (13px) aralıkla yerleşir; süreç tek sütuna geçer. Model açıklaması, kontroller ve ilk kart satırı birbiriyle çakışmamalıdır.

(1550px) ve üzerinde başlık ve model sahnesi büyür. Dar ekranda sürükleme dikey sayfa kaydırmasını engellemez (`touch-action: pan-y`).

## Elevation & Depth

Derinlik hafif cam katmanları, bulanık yeşil hale ve zemin gölgesiyle kurulur. Kartlar arka plan bulanıklığı (`blur(24px) saturate(135%)`) ve beyaz iç ışık kullanır. Bu materyal kullanıcının açık tercihidir. Kartların ortak gölgesi (`0 15px 45px -15px rgba(47, 76, 69, .14), inset 0 1px 0 rgba(255,255,255,.95)`) yüzerlik sağlar. Ana eylemin gölgesi (`0 8px 20px -8px #254e4c55`) daha küçüktür. Seçili gezinme ve açı kontrollerinde küçük yerel gölgeler vardır.

## Shapes

Cam kartlar yumuşak köşeli; eylem ve gezinme kapsül biçimindedir. Kart köşeleri mobilde küçülür. Döndürme düğmesi dairedir. Üç fotoğraf minyatürü ve karşılaştırma çizimi daha küçük yuvarlatılmış yuvalarda bulunur. Masaüstündeki hafif kart eğimleri mobilde küçülür; okunabilir içerik yerleşimi önceliklidir.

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

## Do's and Don'ts

### Do:
- **Do** Kullanıcının seçtiği serin açık, beyaz buzlu cam ve yeşil-gri tarama dünyasını koruyun.
- **Do** Mobilde kafayı, model açıklamasını, kontrolleri ve kartları ayrı okunabilir alanlarda tutun.
- **Do** Dönüşü durdurma, açı seçimi, klavye odağı ve azaltılmış hareket davranışlarını koruyun.
- **Do** Yerel örnek model lisansını ve görünür CC BY 3.0 atfını koruyun.

### Don't:
- **Don't** Bu anasayfa belgesini mevcut stüdyoyu yeniden tasarlama yetkisi olarak kullanmayın.
- **Don't** Gerçek etkileşimli taramayı statik bir kafa görseliyle değiştirmeyin.
- **Don't** Mobilde kartları model açıklaması veya dönüş kontrollerinin üzerine bindirmeyin.
