# Burun 3D

<!-- impeccable:product-schema 1 -->

## Platform
web

## Product Purpose
Üç fotoğraftan kişiye özgü 3D yüz modeli üretmek, burun araçlarıyla düzenlemek ve öncesi/sonrasını karşılaştırmak.

## Capabilities and Constraints
React, Vite, Three.js ve react-three-fiber kullanılır. Gerçek model üretimi ayrı GPU backend'i ve FLAME dosyalarını gerektirir. Demo backend olmadan, anasayfadaki aynı David heykeli üzerinde 12 burun aracıyla çalışır. Heykelin ölçeği örnek simülasyon içindir. Tıbbi tanı veya cerrahi sonuç garantisi verilmez.

## Current Request
Tanıtım anasayfası kullanıcının onayladığı A yönünde yenilenmiştir: solda “Yüzünüzü yeniden keşfedin.” başlığı, kısa açıklama, stüdyo ve demo girişleri; sağda gerçek fildişi David başı, ekranın sağ yarısında yeşil tel kafes, yörünge ve açı kontrolleri. Yüksek ayrıntılı gerçek SMK taramasının kaidesi çıkarılmış, yüzey ve ağ geçişleri yumuşatılmıştır; AI yön görselinin omuz siluetiyle birebir değildir. Alt bölümlerde üç fotoğraf rehberi, üç grupta gerçek 12 araç aralığı, altı görünüm bilgisi, SSS ve yeşil kapanış eylemi vardır. `/?demo=1#/studio` doğrudan demo düzenleyicisini açar. Mevcut uygulama ayrı Simülasyon Stüdyosu sayfasında korunur; yükleme ve düzenleme ekranları anasayfayla uyumlu açık zemin, buzlu cam paneller ve yeşil kontrollerle güncellenmiştir. Düzenleyici kullanıcının seçtiği A düzeninde tam genişlikte yatay öncesi / sonrası karşılaştırması ve kendi alanını ayıran, gizlenebilir alt cam araç çekmecesi sunar. Burun sırtı, burun ucu, kanatlar, ölçümler ve tüm 12 araç kategoriyle seçilir; altı kamera ve üst menüde üç dışa aktarma biçimi korunur. Mevcut hesaplama ve dışa aktarma akışları korunur. Responsive düzen 320–1440px aralığında ve yatay telefon görünümünde kontrol edilir: dar ekranda tüm kategoriler görünür, ölçümler dikey kayar, yükleme kutuları tek sütuna iner ve başlık eylemleri taşmaz.

## Open Decisions
Nihai marka ismi ve hedef ticari kullanıcı kitlesi ayrıca belirlenmedi. Mevcut Burun 3D adı kullanılır.
