# Çoklu tasarım slotları

## İstenen özellik

Hasta/model için A (Minimal), B (Dengeli), C (Belirgin) tasarımları ayrı saklanır. A ↔ B ↔ C ↔ Öncesi arasında tek tıkla canlı geçiş yapılır. Kayıtlar `job_id` bazında localStorage'a otomatik yazılır; sayfa yenilendiğinde tasarımlar ve son seçim geri gelir.

## Kullanım ve kapsam

- Karşılaştırma görünümünün solundaki dikey Tasarımlar çubuğu normal görünümde ve tam ekranda erişilir. Kamera ve görüntü ayarları seçenek değişiminde korunur.
- İlk açılışta A sıfır değerlerle seçilir. B/C ilk seçildiklerinde o anda görünen tasarımın kopyasıyla başlar. Öncesi seçiliyken boş slot açılırsa orijinal değerlerle başlar. Boş slot ilk açıldığında isim alanı açılır; her tasarımın kalem düğmesi adı sonradan değiştirmeyi sağlar. Enter veya onay düğmesi kaydeder; Escape/iptal vazgeçer. Boş ad kabul edilmez; adlar 40 karakterle sınırlıdır. Minimal/Dengeli/Belirgin başlangıç adlarıdır; hastaya otomatik bir cerrahi reçete uygulanmaz.
- Her seçenek 12 aracın değerini ayrı tutar; sürgüler, hazır profiller, sıfırlama, ölçümler, fark haritası ve mevcut dışa aktarma seçilen tasarımı kullanır. Geometri her defasında değişmemiş kaynak modelden hesaplanır; deformasyonlar üst üste birikmez.
- Öncesi tüm araçları sıfırla gösteren salt okunur bir seçimdir. Araçlar, hazır profiller, geri/ileri alma ve sıfırlama bu seçimde devre dışıdır. A/B/C değerleri silinmez.
- Geri/ileri alma geçmişi her slota ayrıdır. Slot değiştirmek geçmiş adımı değildir. Devam eden sürgü hareketi slot değişiminde tamamlanır. Geçmiş yığınları yalnız oturumda tutulur; yenilemeden sonra tasarım değerleri kalır, geçmiş yeniden başlar.
- `burun3d.designSlots.v1:<encodeURIComponent(job_id)>` kaydı yalnız sürüm, seçim, özel isimler ve araç sayılarını içerir. Fotoğraf, doku ve geometri saklanmaz. Demo ayrı `demo:david-v1` kimliğini kullanır.
- Model yükleme ve `Editor` anahtarı zaten `job_id` ile ayrılır. Bir işe geri dönmek yalnız o işin kayıtlarını açar. Sunucuya ek istek/API veya backend değişikliği gerekmez.
- Önceki isimsiz kayıtlar varsayılan adlarla açılır. Geçersiz JSON/sürüm güvenli başlangıca düşer. Geçersiz slotlar elenir, bilinmeyen alanlar alınmaz, eksik araçlar sıfırlanır, değerler güncel araç aralığında sınırlandırılır. Tarayıcı yazmayı engellerse “Kayıt yapılamadı” durumu gösterilir; düzenleme oturum boyunca çalışır. Aynı kişinin yeniden üretilen modeli yeni bir job_id aldığı için ayrı kayıt açar. Kayıtlar bu tarayıcı ve cihazla sınırlıdır, sunucu yedeği değildir.

## Doğrulama

- `frontend/`: `npm test`, `npm run build:backend`.
- ZIP ve Pafta başlatılırken geometri kopyası alınır; dışa aktarma sürerken başka tasarıma geçmek çıktı geometrisini değiştirmez.

- Yeni birim testleri: slot/kopya izolasyonu, slot başına undo/redo, Öncesi koruması, sürgü ortasında geçiş, sıfırlama, üç slotun/son seçimin yenilemede dönüşü, ayrı işler/demo, bozuk kayıt, sınırlandırma ve depolama erişim/kota hataları.
- Tarayıcı: özel ad verme/yenileme, üç farklı Kemer değeriyle A/B/C geçişleri, Öncesi salt okunurluğu, yenileme, tam ekranda klavyeyle slot seçimi; 320, 390, 768, 1440 px ve yatay telefon görünümü. Kayıt engelli ve bozuk veri durumları ayrıca kontrol edilir.
- Gemini 4 Neon (High) yalnız test senaryosu listesi için kullanıldı. Okuduğu dosyalar: `CLAUDE.md`, `frontend/src/ui/Editor.tsx`, `Editor.test.ts`, `frontend/src/Studio.tsx`, `frontend/src/lib/designSlots.ts`, `nose.ts`. Slot izolasyonu, geçmiş, yenileme, iş değişimi, kayıt hataları, mobil/tam ekran önerileri Codex tarafından testlerle karşılaştırıldı ve tarayıcı kontrollerinde kullanıldı. Uygulama ve son kod denetimi Codex tarafından yürütüldü.

### Sonuçlar

- 136 frontend testi geçti; TypeScript kontrolü ve `build:backend` başarılı. Dağıtım paketi yenilendi.
- İki sentetik iş kimliği gerçek istemci yükleme akışıyla açıldı: ikinci iş ilk kişinin değer/adını almadı; ilk işe dönüşte kendi adı ve Kemer değeri geri geldi. Gerçek hasta veya GPU sunucusu kullanılmadı.
- WebGL geometrisi kontrolünde A/B farklı geometriler verdi, kaynak model aynı kaldı, Öncesi kaynakla eşleşti ve A'ya dönüş aynı geometriyi geri getirdi. Kamera konumu sabit kaldı.
- Özel ad/yenileme, bozuk JSON, engelli yazma ve tam ekranda klavyeyle seçim çalıştı. 320/390/768/1280/1440 px için yatay taşma ve kamera/araç çakışması sıfır; 320px en açık çekmecede model ve sol çubuk erişilir kaldı.
- Impeccable mekanik denetimi bulgusuz, yeni bileşen için taste lint 0 FAIL / 0 WARN. Taste tarayıcı inspector CLI, kurulu Node20 yerine Node22 istediği için çalışmadı; görsel doğrulama Playwright ile yapıldı. Masaüstü, tablet ve telefon ekran görüntüleri yerelde incelendi.
- Standards: doğrulanmış bulgu yok. Spec: dışa aktarımda slot değişimi yarışı giderildi, son kaynak incelemesinde bulgu yok.
