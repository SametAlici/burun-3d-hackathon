# İsimli tasarım kayıtları

## Kullanıcının istediği akış

Ortadaki model düzenlenirken kenardaki **Tasarımı kaydet** düğmesine basılır. Kullanıcı o anki görünümü isimlendirir; bu görünüm sol listeye ayrı kayıt olarak eklenir. Sonraki düzenlemeler bu kaydı değiştirmez. Sabit A/B/C sınırı veya kendiliğinden listeye eklenen profil yoktur. Kayıtlar kişiye/modelin `job_id` değerine özeldir.

## Davranış

- Sol çubukta Öncesi, Çalışma taslağı, Kaydet düğmesi ve isim verilmiş kayıtlar bulunur. Kayıt seçmek mevcut 3B görünümü, araç değerlerini ve ölçümleri anında değiştirir; kamera açısı korunur. Aynı çubuk tam ekranda çalışır.
- Kaydet düğmesi açıldığında o anki 12 araç değeri kopyalanır. İsim formunda Enter/Kaydet yeni kayıt oluşturur; Vazgeç/Escape hiçbir kayıt eklemez. Boş isim kabul edilmez, isimler 40 karakterle sınırlıdır. Aynı isimli kayıtlar benzersiz kimlikleriyle ayrılır.
- Kayıtlı tasarımda değişiklik yapmak çalışma taslağında yeni düzenleme başlatır; kaynak kayıt değişmez. Taslakta devam edip tekrar Kaydet ile farklı bir hal isimlendirilebilir. Kalem yalnız kayıt adını değiştirir.
- Kayıtları veya Öncesi'ni incelerken çalışma taslağı korunur. Öncesi salt okunurdur; taslak ve kayıtlar silinmez. Sürgü, hazır profil, sıfırlama ve undo/redo kayıt geometrisini değiştirmez. Geri alma geçmişi yalnız çalışma taslağında ve mevcut oturumda tutulur.
- İsimli kayıtlar, çalışma taslağı ve son seçim localStorage'da otomatik korunur. Listeye yeni tasarım eklemek için açıkça Kaydet gerekir. Yenilemede tasarım değerleri/adları ve taslak geri yüklenir; undo yığını yeniden başlar.
- Mevcut `burun3d.designSlots.v1:<encodeURIComponent(job_id)>` anahtarında sürüm 2 JSON kullanılır: `selection`, `draft` ve `{id,name,values}[]` kayıtları. Eski sürüm 1 A/B/C verilerinden yalnız düzenlenmiş olanlar taşınır. Tüm araçları sıfır olan eski otomatik A/B/C profilleri hem ilk taşımada hem daha önce taşınmış `legacy-A/B/C` kayıtlarından kaldırılır; adları değiştirilmiş olsa da boş profil olarak değerlendirilir. Kullanıcının Kaydet ile oluşturduğu yeni kayıt sıfır değerli olsa bile korunur. Fotoğraf, geometri ve doku depolanmaz.
- Her iş ayrı anahtar kullanır; heykel demosu `demo:david-v1` ile ayrılır. Aynı kişinin yeniden üretilmiş modeli farklı job_id aldığı için ayrı kayıt sayılır. Kayıtlar aynı tarayıcı/cihazda kalır, sunucu yedeği değildir. Yazma engelliyse Kayıt yapılamadı uyarısı gösterilir; oturum içinde düzenleme sürer.
- Bozuk JSON/sürüm güvenli başlangıca düşer, geçersiz/tekrarlı kimlikli kayıtlar elenir, değerler araç aralıklarına sınırlandırılır. API/backend değişikliği yoktur. ZIP ve Pafta işlem başında geometri kopyası alarak başka tasarıma geçişten korunur.

## Doğrulama

`frontend/` içinde `npm test` ve `npm run build:backend`. Birim testleri: açık kaydetme, kopyanın değişmezliği, çoklu kayıt, draft/Öncesi koruması, undo/redo, isim ve sınırlandırma, yenileme, iş/demo ayrımı, eski kayıt dönüşümü, bozuk/engelli depolama. Tarayıcıda Kaydet/isim/iptal, sonra düzenleme ve eski kayda dönüş, yenileme, sol panel, tam ekran ve 320/390/768/1440px boyutları kontrol edilir.

Standards ve Spec denetimleri işin bu düzeltmeye başladığı `711aecf` commit'iyle karşılaştırılır. Bu düzeltmede Gemini kullanılmadı; önceki sürümde Gemini yalnız test senaryosu taslağına katkı vermişti. Uygulama ve son denetimler Codex tarafından yürütülür.


## Sonuçlar

- 142 frontend testi, TypeScript kontrolü ve `build:backend` geçti; dağıtım paketi yenilendi.
- Tarayıcıda Kaydet'e basmadan listeye kayıt eklenmediği, -1 mm ile kaydedilen görünümün -2.5 mm taslak düzenlemesinden etkilenmediği, ikinci isimli kaydın ayrı açıldığı ve yenilemede ikisinin geri geldiği doğrulandı. Escape kayıt oluşturmadı ve odağı Kaydet düğmesine döndürdü.
- İki sentetik işin gerçek istemci yükleme akışında kayıt isimleri/değerleri birbirine karışmadı. Gerçek kişi fotoğrafı veya GPU backend'i kullanılmadı.
- 320,390,768,1440px genişliklerde yatay taşma yok; isim formu sığdı ve otomatik odaklandı. Tam ekranda isimli kayıt oluşturuldu. Küçük ekranda sol çubuğun dikey kayması Kaydet düğmesini küçültmez.
- LAN kullanımında bulunmayan `crypto.randomUUID` yerine `getRandomValues` ile 128 bit kayıt kimliği üretilir. Hem birim testinde hem randomUUID kaldırılmış tarayıcıda Kaydet çalıştı.
- Impeccable mekanik denetimi bulgusuz. Taste lint'in iki uyarısı gerçek modal pencerenin gölgesi ve perde bulanıklığına aittir; mevcut cam temasıyla uyumludur. Taste inspector CLI kurulu Node20 ile çalışmadığından görsel kontrol Playwright ve ekran görüntüleriyle yapıldı.
- Standards: LAN kimlik sorunu giderildi; kalan bulgu yok. Spec: bulgu yok.

Boş eski profilleri temizleme kontrolünde, dene/Dengeli/Belirgin adlı sıfır değerli legacy kayıtları kaldırılırken Kaydet ile oluşturulmuş sıfır değerli deneme kaydı korundu. Yenilemede yalnız deneme geri geldi; yeni iş listesi boş başladı. Bu küçük düzeltmede Gemini kullanılmadı.

PR hazırlığında main üzerindeki güncel burun kataloğu ile birleştirildi. Katalog uygulaması kayıtlı tasarımı değiştirmeden taslağa geçer; Öncesi seçiliyken devre dışıdır. Mobil katalog düğmesi karşılaştırma kontrolünden ayrı tutulur. Entegrasyon standart ve gereksinim denetimleri bulgusuzdur.
