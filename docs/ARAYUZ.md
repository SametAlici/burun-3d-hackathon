# Arayüz Şartnamesi (organizasyonun örnek sunumundan)

Kaynak: Pro Sicht sunumu `deck.prosicht.com/v/12gii1pd2r`, 7 sayfa (Açılış, Problem, Görev, Gerçekçi çıktı,
Araçlar, Puanlama, Kapanış). Jüri bu sunumdaki "Araçlar" sayfasına benzer bir düzen bekliyor.

## Ana düzenleme ekranı ("Araçlar" sayfasının birebir karşılığı)

```
┌──────────────────────────────────────────────┬───────────────────────────────────────┐
│  [öncesi]              │  [sonrası]           │  REFERANS GÖRÜNÜM  (Profil|Ön|Alt|Çapraz)│
│                        │                      │                                       │
│   aynı kamera,         │   aynı kamera,       │  KEMER        -2,0 mm  UÇ ÇIKIKLIĞI 0,0 mm│
│   değişmemiş kafa      │   düzenlenmiş kafa   │  ───●──────           ─────●─────      │
│                        │                      │  UÇ KALKIKLIĞI 0,0°    UÇ GENİŞLİĞİ 0,0 mm│
│                        │                      │  KANAT TABANI 0,0 mm   SIRT GENİŞLİĞİ 0,0 mm│
│                        │                      │  ─────────────────────────────────────│
│                        │                      │  Durum / açıklama metni               │
│                        │                      │  6 ek araç (açılır bölüm)              │
└──────────────────────────────────────────────┴───────────────────────────────────────┘
```

- **Sol:** iki viewport yan yana, köşede küçük etiket hapları "öncesi" / "sonrası". Kameralar kilitli:
  birini döndürünce diğeri de aynı açıya döner. Öncesi her zaman orijinal model.
- **Sağ panel (kart):**
  - Üstte "REFERANS GÖRÜNÜM" segment düğmesi: Profil · Ön · Alt · Çapraz (+ bizde: ±90°/±45° için sağ/sol).
  - Altında 2 sütunlu kaydırıcı ızgarası. Her kaydırıcı: küçük büyük harfli etiket (monospace, aralıklı),
    sağda canlı değer `-2,0 mm` (Türkçe ondalık virgül, pozitifte `+`), altında kalın teal kaydırıcı.
  - Altta durum metni (ör. "Başlangıç: kişinin kendi burnu. Öncesi ve sonrası aynı.") ve 6 ek araç.
- **Davranış (sunumda doğrulandı):** bir kaydırıcı oynatılınca kamera o aracın referans görünümüne
  ~1 sn'de yumuşakça döner (ör. Kanat tabanı → Alt, Kemer → Profil). Segment düğmesi de güncellenir.
- Değişiklik yalnızca "sonrası" modelinde görünür; değer 0'a dönünce iki taraf yine aynıdır.

## Görsel dil

- Açık tema; arka plan çok açık gri-mavi, beyaz kartlar, ince gri çerçeve, büyük köşe yarıçapı (~16 px).
- Vurgu rengi koyu teal (≈ `#3b7a86`): aktif segment, kaydırıcı dolgusu ve topuzu, başlıktaki vurgulu kelime.
- Başlıklar kalın, sıkı harf aralıklı sans-serif; etiketler monospace küçük büyük harf.
- 3D render: yumuşak stüdyo ışığı, beyaz arka plan, doğal ten tonu, hafif gölge.

## Diğer sayfalardan çıkan beklentiler

- **Görev:** 4 çıktı tek uygulamada: Model (dokulu GLB/OBJ, kişiye özgü burun), Araçlar (6 temel + 6 ek),
  Kıyas (ön, profil ±90°, çapraz ±45°, alt; yan yana ve kaydırmalı), Hız (bonus).
- **Gerçekçi çıktı:** 2D görüntü ✕, yalnız mesh (gri model) ✕, dokulu 3D kafa ✓. Gri model "kişi tanınmaz" diye reddediliyor.
- **Puanlama:** benzerlik 40, araçlar 30, karşılaştırma 20, sunum 10; hız +5/+10/+20; video +5; ek kişi +5/kişi;
  en yüksek 135. Kişi 1 modeli yoksa toplam 0.
- **Açılış:** "Telefonla çekilmiş 3 fotoğraftan dakikalar içinde kişinin kendisi gibi görünen 3D yüz."

## Bizim ekranlar

1. **Yükleme:** 3 zorunlu kutu (Ön, Sağ çapraz, Sol çapraz) + isteğe bağlı profil ve video; her kutuda örnek
   poz çizimi; Türkçe uyarılar; "Model oluştur" düğmesi; ilerleme çubuğu + geçen süre sayacı.
2. **Düzenleme:** yukarıdaki düzen. Ek olarak: geri al / sıfırla, perde (kaydırmalı) görünüm anahtarı,
   ölçüm çizgileri ve fark haritası anahtarları, dışa aktar (GLB + JSON, pafta PNG/PDF).
3. **Mobil:** paneller alt alta; viewport'lar üstte yan yana kalır.
