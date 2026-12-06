# 3B üzerinde doğrudan tut–çek düzenleme

## İstek ve kapsam

Güncel `main` (`9365e43`) çekildikten sonra `feat/direct-nose-handles` dalı açıldı. Profilde kemer/rhinion ve uç/tip üzerinde iki küçük tutamaç bulunur. Fareyle sürüklemek ilgili sürgüleri ve modeli canlı günceller. Yeni backend, API veya bağımlılık gerekmez.

- **3B tut-çek** düğmesi başlangıçta kapalıdır. Açılınca yan yana karşılaştırma ve sağ profil seçilir; zaten sol profildeyse sol profil korunur. Tutamaçlar yalnız Sonrası tuvalindedir. Öncesi geometrisi değişmez.
- Kemer ileri–geri çekilerek `hump` ayarlanır. Uç ileri–geri çekilerek `tipProjection`, yukarı–aşağı çekilerek `tipRotation` ayarlanır; çapraz hareket iki değeri birlikte değiştirir. Mevcut araç aralıkları ve adımları korunur.
- Deformasyon her zamanki `applyTools` motorundan geçer; tutamaçlar deforme edilmiş rhinion/tip koordinatlarını izler. Birbirine yaklaştıklarında tıklama alanları en az 44px ayrılır ve ince bağlantı gerçek yüzey noktasını gösterir.
- Sürükleme başlangıcında mevcut model ve araç değerlerinden yerel etki matrisi hesaplanır; hareket modelin YZ düzlemine ışın kesişimiyle çevrilir. Böylece sağ/sol profil, yakınlaştırma ve perspektif için sabit bir piksel→mm katsayısı kullanılmaz. Kalibrasyon yalnız hareket başında yapılır.
- Hareket boyunca iki görünümün döndürme, taşıma ve zoom kontrolleri kilitlenir. Pointer capture tuval dışına çıkınca da sürüklemeyi korur. Bırakma tek bir geri alma adımıdır; hareketsiz tıklama veya başlangıca dönüş boş geçmiş eklemez.
- Escape, pointercancel, beklenmeyen pointer capture kaybı, pencere odağı kaybı, yeniden boyutlandırma veya tutamacın kaldırılması hareketi iptal eder: başlangıç değerleri döner, geçmişe kayıt eklenmez ve kamera kilidi açılır. Başka parmağın pointerup olayı aktif hareketi bitirmez.
- Tutamaç odaktayken sol/sağ okları kemer/çıkıklık, uçta yukarı/aşağı okları kalkıklık içindir; Shift on kat adım kullanır. Görünür klavye odağı, Türkçe erişilebilir adlar ve açıklamalar vardır. Dokunmada da pointer olayları kullanılır.
- Kamera animasyonu sırasında veya gerçek kamera yönü profilden yaklaşık 37°'den fazla uzaklaştığında noktalar gizlenir. Ön/45°/Alt referans görünümü veya Perde seçimi doğrudan düzenlemeyi kapatır. Ölçümler, hayalet ve fark haritası mevcut değerlerle çalışır; tam ekranda düğme ve tutamaçlar kalır. Dışa aktarma sürerken tutamaçlar kaldırılır.
- Bu dal kullanıcının istediği gibi main'den açıldı. Push öncesi güncel main (`940043e`) ile rebase yapıldığında isimli tasarım kayıtları da main'e birleşmişti. Tutamaç hareketleri bu akışın preview/commit işlemlerini kullanır: kayıtlı tasarımı değiştirmeden çalışma taslağına geçer. Tasarım seçimi tut–çek modunu kapatır; Öncesi seçiliyken açma düğmesi devre dışıdır.

## Kontroller

`frontend/`: `npm test`, `npm run build:backend`.

Yeni `tests/directManipulation.test.ts` gerçek David GLB ve mevcut rig/deformasyon motoruyla kemer ve iki eksenli uç eşlemesini, değer/adım sınırlarını, hareketin birikmemesini, tekil matrisi, profil kapısını ve klavye işlemlerini test eder. Tarayıcıda canlı sürgü, sağ/sol yönü, tek adım undo/redo, iptal ve kamera kilidi, yakınlaştırma, tam ekran, dar ekran ve dokunma kontrol edilir.

Gemini 4 Neon (High) yalnız risk bazlı test listesi hazırlamak için kullanıldı. Okuduğu dosyalar: `CLAUDE.md`, `frontend/src/ui/HeadCanvas.tsx`, `Editor.tsx`, `frontend/src/lib/nose.ts`, `Editor.test.ts`. İki profilin işaretleri, pointer capture/iptal, kamera kilidi ve mobil/tam ekran önerileri Codex tarafından test kapsamıyla karşılaştırıldı ve tarayıcı kontrollerine aktarıldı. Uygulama, mimari kararlar ve son kod incelemesi Codex tarafından yürütüldü.


## Sonuçlar

- 151 frontend testi geçti; TypeScript ve `build:backend` başarılı. Paket backend/static içine üretildi.
- Gerçek David WebGL akışında iki profil için aynı yöndeki 3px hareket -2.2mm kemer değişimi verdi; tek geri alma 0'a döndürdü. Çapraz uç hareketi çıkıklık ve kalkıklığı birlikte değiştirdi, undo/redo iki değeri tek adımda geri getirdi. Öncesi geometri özeti değişmedi.
- Sürükleme ve tekerlek sırasında kamera pozları sabit kaldı; iki kontrol kilitliydi. Bırakma, Escape, pointercancel, capture kaybı ve blur sonrasında başlangıç değerleri ve iki kontrol anında geri geldi. Hızlı undo sonrası tekrar sürükleme güncel değerlerden başladı.
- Normal zoom ve taşıma çalıştı. Tam ekranda hareket ve Escape iptali; Perde/Ön seçildiğinde kapanma doğrulandı. 390px dokunma emülasyonunda canlı değişim ve tek adım geri alma çalıştı. Gerçek telefonda ekip kontrolü önerilir.
- 320/390/768/1440px ve 844×390 yatay görünümde tutamaçlar Sonrası alanında kaldı, yatay taşma olmadı, tutamaç merkezleri en az44px ayrıldı. Ekran görüntüleri incelendi.
- Impeccable mekanik denetimi ve yeni bileşen için taste lint bulgusuz. Taste inspector kurulu Node20 ile çalışamadığından kontrol Playwright ile yapıldı.
- Standards:0 bulgu. Spec:0 bulgu. Son kamera kilidi/güncel değer düzeltmeleri iki eksende yeniden incelendi. Gerçek kişi/GPU backend testi yapılmadı; özellik tarayıcıda çalışır.

Güncel main entegrasyonunda 151 test geçti. Kaydedilmiş -0.8mm tasarım korunurken tut–çekle -1.6mm çalışma taslağı oluştu. Aktif sürükleme sırasında başka kayıt seçimi, eşzamanlı iptal sayesinde yeni kayıtta kaldı; Öncesi düğmeyi ve noktaları kapattı. Tut–çek ve katalog aksiyonları sol kenarda kendi alt alanında dikey dizilir; kayıt listesi üstte bağımsız kayar.

Sol hizalama düzeltmesi 320/390/768/1440px, uzun kayıt listesi ve tam ekranla kontrol edilir. Düğmeler masaüstünde soldan24px, tablet/telefonda16px konumundadır; mobil seçili katalog noktası kendi düğmesine göre konumlanır. Bu düzenleme için Gemini kullanılmadı.
