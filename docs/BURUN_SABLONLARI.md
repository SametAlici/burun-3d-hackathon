# Burun şablonları — arayüz ve entegrasyon noktası

Bu dal yalnızca katalog arayüzünü içerir. Şablon seçimi model geometrisini, burun araçlarının değerlerini, ölçümleri, geçmişi veya dışa aktarılan modeli değiştirmez.

## Arayüz

- Düzenleyicinin sol altındaki Burun şablonları düğmesi kataloğu açar. Mobilde aynı düğme erişilebilir adı olan bir katalog ikonudur.
- Altı örnek stil, her biri ayrı hazırlanmış pürüzsüz gri porselen burun çalışmalarıyla gösterilir. Seçilen stil 45° ve profil açılarından incelenebilir. Her yerel WebP iki açıyı aynı görselde taşır; arayüz seçilen yarıyı oranını koruyarak gösterir. Görseller heykelin deforme edilmiş burun bölgesinden üretilmez.
- Kartlar yerel radyo girdileridir; klavyenin ok tuşlarıyla da seçilir. Kart seçimi taslaktır. Stili seç düğmesi seçimi düzenleyici oturumunda kaydeder ve kataloğu kapatır. İptal, kapat veya Esc taslak seçimi kaydetmez.
- Yeniden açıldığında kayıtlı stil seçilir. Yeni model yükleme veya sayfa yenileme seçimi sıfırlar.
- Katalog tam ekran görüntüleyicinin içinde de açılır. Pencereyi dolduran alternatif tam ekranda ilk Esc kataloğu, sonraki Esc tam ekranı kapatır.
- Kullanıcıya “Önizleme seçimi modelinizi değiştirmez.” bilgisi gösterilir. Uygulanmış model veya başarılı deformasyon bildirimi gösterilmez.

## Model uygulamasını bağlamak

1. `frontend/src/ui/noseTemplates.ts` arayüz kayıtlarını ve sabit stil kimliklerini tanımlar: `balanced`, `straight`, `soft-curve`, `lifted`, `defined`, `slender`.
2. `frontend/src/ui/NoseTemplateCatalog.tsx` içindeki `onSelect(template: NoseTemplate)` yalnızca kullanıcı Stili seç düğmesine bastığında çağrılır; kartlar arasında gezinmek model uygulaması tetiklemez.
3. `frontend/src/ui/Editor.tsx` içindeki `selectTemplate` şu anda yalnızca `selectedTemplateId` kaydeder. Gerçek şablon uygulaması bu işleyiciye bağlanabilir. Mevcut `values` / geçmiş / geometri akışını kullanmak entegrasyonu tamamlayan geliştiricinin sorumluluğundadır.
4. Gerçek uygulama bağlandığında kullanıcıya gösterilen önizleme notu ve seçim bildirimi yeni davranışla birlikte güncellenmelidir.

Katalog kayıtları sayısal deformasyon preset'i, API sözleşmesi veya klinik sonuç tanımı içermez. Önizleme görselleri örnektir; kişinin yüzünde elde edilecek sonucu göstermez. Kaynak ve haklar `frontend/public/nose-templates/SOURCE.md` dosyasındadır.
