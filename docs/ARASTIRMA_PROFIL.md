# Profil Derinliği ve Çoklu-Görünüm Doku Hayaletlenmesi (Ghosting) Araştırması

Hackathon teslimi (yarın 12:30) için **FLAME 2023 + MediaPipe + Baked Photo Texture + Three.js r169** hattında yandan düz/karton görünüm ve iç göz pınarı / burun yan duvarı hayaletlenme (ghosting) sorunlarına yönelik somut, < 2 saatte uyarlanabilir çözümler.

## Özet Karar Tablosu

| Yöntem | Kaynak | Lisans | Süre | Etki | Öneri |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Hibrit "Photo+Depth" Shader (`onBeforeCompile`) | Three.js r169 (`mrdoob/three.js`) | MIT | 30-45 dk | Çok Yüksek | **Hemen yap** |
| UV Dokudan High-Pass Sobel Normal Map | Özel (NumPy/OpenCV, cilt maskeli) | Özel | 20-30 dk | Yüksek | **Hemen yap** |
| Z-Kenar Erozyonu + Aykırı Değer Reddi + 2-Bant Harmanlama | Özel (NumPy/PyTorch, mvs-texturing esinli) | Özel | 45-60 dk | Çok Yüksek | **Hemen yap** |
| Tüm Yüz Vertex Offset + ±90°/±45° Silüet (`nvdiffrast`) | [NVlabs/nvdiffrast](https://github.com/NVlabs/nvdiffrast) | NVIDIA NC | 60-90 dk | Yüksek | **Hemen yap** |
| Gerçek Zamanlı Ekran Uzayı AO (`n8ao`) | [N8python/n8ao](https://github.com/N8python/n8ao) | CC0-1.0 | 15-30 dk | Orta-Yüksek | **Opsiyonel** |
| Mesh Curvature / Vertex Cavity Haritası | Özel (Trimesh/NumPy vertex normal türevi) | Özel | 30 dk | Orta | **Opsiyonel** |
| MRF / Graph Cut En İyi Görünüm (`mvs-texturing`) | [nmoehrle/mvs-texturing](https://github.com/nmoehrle/mvs-texturing) | BSD-3-Clause | 2-3 saat | Yüksek | **Opsiyonel** |
| Fotometrik SH Rafinasyonu (`metrical-tracker` / `VHAP` tarzı) | [ShenhanQian/VHAP](https://github.com/ShenhanQian/VHAP) | CC-BY-NC-SA-4.0 | 2+ saat | Orta | **Opsiyonel** |
| DECA / EMOCA Detay Displacement | [yfeng95/DECA](https://github.com/yfeng95/DECA), [radekd91/emoca](https://github.com/radekd91/emoca) | MPG NC | 3+ saat | Orta | **Yapma** |
| HRN / FaceVerse / HiFi3DFace / SfSNet | [youngLBW/HRN](https://github.com/youngLBW/HRN) vb. | Apache-2.0 / MIT | 4+ saat | Uyumsuz topoloji | **Yapma** |
| Patch-Based / Optical-Flow Doku Optimizasyonu | Bi et al. 2017 / [EAGLE-TextureMapping](https://github.com/OneEyedEagle/EAGLE-TextureMapping) | doğrulanamadı | 4+ saat | Yüksek (yavaş) | **Yapma** |

---

## 1. Baked-Photo Kafalar Neden Yandan Düz Görünür? Referans Sistemler Ne Yapıyor?

**4 Kök Neden:**
1. **Gömülü ışık (baked lighting) + sıfır gölgeleme:** Emissive modda kamera döndükçe `N·L`, Fresnel/rim veya AO değişmez. İnsan gözü yandan bakarken hareketle değişen gölge gradyanı (shading cue) görmeyince yüzü "karton maske" algılar. "Studio look" ise fotoğraftaki mevcut gölgenin üstüne tekrar PBR ışığı bindiği için *double-shading* (kararma/plastikleşme) üretir.
2. **FLAME şekil uzayının yandan fazla jenerik kalması:** Yalnızca 2B landmark'larla fit edilen FLAME, yanak elmacık kemiği çıkıntısı, çene hattı (jawline), alın eğimi ve göz çukuru (orbit) derinliğini yeterince kısıtlayamaz; PCA düzenlileştirmesi yüzü ortalama kafa profiline çeker.
3. **Orta/yüksek frekans geometri eksikliği:** 5023 vertex'li baz FLAME; göz kapağı kalınlığı, burun kanadı oluğu, nazolabial çizgi ve cilt mikro kabartısını taşıyamaz.
4. **Sıyırma açılarında (grazing angles) doku gerilmesi:** Yandan bakışta düşük çözünürlüklü ön-görünüm texel'leri burun yan duvarı ve yanak konturunda uzayarak düz/boyalı görünümü artırır.

**Referans Sistemler İkna Edici Profilleri Nasıl Üretiyor?**
- **DECA** ([yfeng95/DECA](https://github.com/yfeng95/DECA), MPG Non-Commercial): Kimlik ve ifadeye bağlı 256×256 UV **displacement map** + Spherical Harmonics (SH) albedo/ışık ayrıştırması kullanır; yandan mikro gölgeyi normal/displacement taşır.
- **EMOCA** ([radekd91/emoca](https://github.com/radekd91/emoca), MPG Non-Commercial): DECA mimarisi üstüne duygu tutarlılığı kaybı ekler; profil kalitesi yine DECA displacement + SH gölgelemeye dayanır.
- **SMIRK** ([georgeretsi/smirk](https://github.com/georgeretsi/smirk), MIT; FLAME varlıkları ayrı araştırma lisanslı): Analiz-sentez döngüsünde nöral renderer ile yüksek ifade sadakati sağlar, ancak baz mesh yine detay-dışı FLAME'dir.
- **HRN / MV-HRN** ([youngLBW/HRN](https://github.com/youngLBW/HRN), Apache-2.0): Geometriyi 3 frekansa ayırır: düşük (3DMM) + orta (UV **deformation map** → profil/yanak/çene düzeltir) + yüksek (UV **displacement map**). BFM topolojisindedir, FLAME'e doğrudan uymaz.
- **MICA** ([Zielon/MICA](https://github.com/Zielon/MICA), MPG Non-Commercial) & **metrical-tracker** ([Zielon/metrical-tracker](https://github.com/Zielon/metrical-tracker), MPG Non-Commercial): MICA, ArcFace kimlik vektöründen **metrik** FLAME profil/derinlik tahmini yapar; tracker bunu SH fotometrik + landmark kaybıyla rafine eder.
- **VHAP** ([ShenhanQian/VHAP](https://github.com/ShenhanQian/VHAP), CC-BY-NC-SA-4.0 + kısmi Toyota ticari kısıtı): Çoklu-görünüm **silüet maskesi + fotometrik + landmark** ile FLAME ve vertex offset'lerini `nvdiffrast` üzerinde birlikte optimize eder.

---

## 2. Three.js r169 İçin Ucuz Render Çözümleri (< 2 Saat)

Amaç: **Önden bakıldığında baked fotoğraf rengini ~%95 aynı korumak**, yan açılara (45°–90°) dönüldüğünde ise hafif yüzey gölgelemesi, göz/burun boşluk kararması (cavity/AO), doku-türetilmiş mikro kabartı (normal map) ve ince kenar ışığı (rim) ekleyerek "karton" hissini kırmak.

- **Neden bu hile işe yarar?** `sideWeight = smoothstep(0.15, 0.85, 1.0 - abs(N·V))` faktörü önde ~0'a yakın kalır, yanak/çene/burun yan duvarı gibi sıyırma açılarında 1'e yaklaşır. Böylece *double-shading* önden yüzü karartmaz; yandan hacim verir.
- **Ek ucuz katmanlar:** (1) Baked UV dokudan cilt maskeli **High-Pass Sobel normal map** (`normalScale: (0.25, 0.25)`), (2) Python'da 10 satırla hesaplanan vertex **cavity/AO** (yüzey içbükeyliği → `aoMap` veya vertex color), (3) Opsiyonel **N8AO** ([N8python/n8ao](https://github.com/N8python/n8ao), CC0-1.0) post-processing geçişi (15 dk, göz çukuru/burun altına anında derinlik).

### Somut Three.js r169 Kodu (`MeshStandardMaterial` + `onBeforeCompile`)
*(Not: Three.js r153+ / r169'da `output_fragment` kaldırıldı; `#include <opaque_fragment>` ve `customProgramCacheKey` kullanılmalıdır.)*

```js
import * as THREE from 'three';

export function createPhotoDepthMaterial(photoTex, normalTex = null, aoTex = null) {
  photoTex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.MeshStandardMaterial({
    map: photoTex,
    normalMap: normalTex,                 // UV'den Sobel ile türetilmiş (opsiyonel)
    normalScale: new THREE.Vector2(0.25, 0.25),
    aoMap: aoTex, aoMapIntensity: 0.35,   // Vertex/UV cavity (opsiyonel)
    roughness: 0.88, metalness: 0.0,
  });

  mat.userData.uDepthStrength = { value: 0.32 }; // 0 = saf Photo look, 0.25-0.40 = ideal
  mat.userData.uRimStrength   = { value: 0.14 }; // Yandan hafif kontur ayırıcı rim
  mat.customProgramCacheKey = () => 'photo-depth-hybrid-r169-v1';

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uDepthStrength = mat.userData.uDepthStrength;
    shader.uniforms.uRimStrength   = mat.userData.uRimStrength;
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `
        #include <common>
        uniform float uDepthStrength;
        uniform float uRimStrength;
      `)
      .replace('#include <opaque_fragment>', `
        vec3 N = normalize(normal);                        // view-space normal (normalMap dahil)
        vec3 V = normalize(vViewPosition);                 // view-space kamera yönü
        float ndotv = clamp(dot(N, V), 0.0, 1.0);
        float sideFactor = smoothstep(0.15, 0.85, 1.0 - ndotv); // önde ~0, profilde ~1

        // 1) Hafif hemisphere + yumuşak key-light çarpanı (double-shading yapmaz)
        vec3 keyDir = normalize(vec3(0.45, 0.55, 0.70));
        float halfLambert = dot(N, keyDir) * 0.5 + 0.5;
        float hemi = N.y * 0.5 + 0.5;
        float mildShade = mix(0.74, 1.08, 0.65 * halfLambert + 0.35 * hemi);

        // 2) Önden saf baked fotoğraf, yandan artan derinlik + ince rim
        float shadeMix = mix(1.0, mildShade, uDepthStrength * (0.25 + 0.75 * sideFactor));
        vec3 rim = vec3(1.0, 0.96, 0.92) * pow(1.0 - ndotv, 2.6) * uRimStrength * max(0.0, N.y * 0.5 + 0.6);

        // diffuseColor.rgb baked fotoğraftır; varsa aoMap (cavity/AO) çarpanı eklenir
        #ifdef USE_AOMAP
          shadeMix *= ambientOcclusion;
        #endif
        outgoingLight = diffuseColor.rgb * shadeMix + rim;
        #include <opaque_fragment>
      `);
  };
  return mat;
}
```
*Renderer ayarı:* "Photo+Depth" modunda `NoToneMapping` (veya `NeutralToneMapping`, `toneMappingExposure = 1.0`) koruyun; ek sahne ışığına bile gerek kalmadan yan açılarda 3B form belirginleşir.

---

## 3. Geometri Düzeltmeleri (8 GB GPU + `nvdiffrast`, < 2 Saat Ne Mümkün?)

### Hemen Yapılabilir (< 90 dk, 8 GB GPU'da ~1.5 GB VRAM, ~5 sn/kişi)
1. **Tüm Yüz Vertex Offset + Çoklu-Görünüm Silüet (±90° profil & ±45° kontur):**
   - Şu an yalnızca burun ve göz kapağı vertex'lerine izin veriyorsunuz; bunu **yanak, çene, jawline, alın ve göz çukuru (orbit)** maskesine genişletin (boyun/kulak/arka kafa dondurulmuş).
   - **Kayıp fonksiyonu (`nvdiffrast` ile 512×512 diferansiyellenebilir silüet):**
     `L = λ_sil * L1(render_alpha, seg_mask) + λ_chamfer * L_profile_edge + λ_lap * L_cot_laplacian(ΔV) + λ_norm * L_normal_consistency + λ_reg * ||w_region * ΔV||²`
   - *Kritik iyileştirme:* Uniform Laplacian yerine **kotanjant (cotangent) Laplacian** (veya sadece `ΔV = V - V_flame` üstünde Laplacian) kullanın; bu sayede FLAME'in mevcut anatomik kıvrımları erimez, yalnızca düzeltme alanı pürüzsüz kalır. Göz çukuru için `w_region` orta-yüksek tutularak göz küresi çökmesi önlenir.
   - *Maliyet:* `nvdiffrast` ([NVlabs/nvdiffrast](https://github.com/NVlabs/nvdiffrast), **NVIDIA Non-Commercial License** — hackathon için uygun, ticari ürünleştirme için PyTorch3D/OpenGL gerekir). 5023 vertex × 5 görünüm × 150 iterasyon RTX 3070/4060 (8 GB) üzerinde < 6 sn ve < 2 GB VRAM.
2. **Baked UV Dokudan High-Pass Sobel Normal Map (20 dk, GPU gerektirmez):**
   - Cilt bölgesinde (göz/kaş/dudak/saç maskesi hariç) `L_detail = gray - GaussianBlur(gray, σ=5)` hesaplayıp `Sobel(L_detail)` ile tangent-space normal map `(nx, ny, 1)` üretin ve GLB'ye `normalTexture` olarak gömün. Gözenek ve nazolabial oluk yandan ışık tepkisi kazanır.

### Hackathon İçin Yapma (> 2 Saat veya Riskli)
- **Fotometrik SH + Tam Displacement (DECA / HRN / metrical-tracker):** Fotoğraflardaki farklı açılarda değişen telefon otomatik pozlaması (auto-exposure) ve saç/sakal gölgeleri yüzünden SH fotometrik optimizasyonu tek akşamda kolayca "çukurlu/patlak" mesh üretir.
- **HRN** ([youngLBW/HRN](https://github.com/youngLBW/HRN), Apache-2.0), **FaceVerse** ([LizhenWangT/FaceVerse](https://github.com/LizhenWangT/FaceVerse), MIT/BSD-2-Clause), **HiFi3DFace** ([tencent-ailab/hifi3dface](https://github.com/tencent-ailab/hifi3dface), MIT), **SfSNet** ([senguptaumd/SfSNet](https://github.com/senguptaumd/SfSNet), MIT): İlk üçü farklı 3DMM topolojileri (BFM vb.) kullanır (FLAME dönüşümü > 2 saat; MV-HRN 8 GB VRAM uyumluluğu doğrulanamadı). SfSNet 128×128 çözünürlükle güncel profil kalitesi için yetersizdir.

---

## 4. Çoklu-Görünüm Doku Hayaletlenmesi (İç Göz Pınarı / Burun Duvarı Gri Lekesi)

**Neden Oluşuyor?**
İç göz pınarı (medial canthus) ve burun yan duvarı yüksek derinlik süreksizliğine (self-occlusion) sahiptir. 45°/90° fotoğrafta 1-2 mm'lik FLAME geometri veya kamera poz hatası, burun yan duvarına projekte edilen ışının fotoğrafta **koyu kirpik/göz kapağına** denk gelmesine yol açar. Çoklu görünümü yumuşak ağırlıkla ortalamak, ön fotoğraftaki temiz ten rengini yan fotoğraftaki kirpik gölgesiyle karıştırıp **gri leke** oluşturur.

**Literatür Ne Yapıyor?**
- **"Let There Be Color" / `mvs-texturing`** ([nmoehrle/mvs-texturing](https://github.com/nmoehrle/mvs-texturing), BSD-3-Clause; Waechter et al. 2014): Her yüzey için **tek en iyi görünüm** seçer (ağırlıklı ortalama yapmaz!). Veri terimi görünürlük + bakış açısı + **Gradient Magnitude (GMI)** kullanır; **Potts MRF / Graph Cut** ile dikiş sayısını azaltır; son adımda **global renk düzeltme + Poisson blending** ile sadece dikiş çizgisindeki ton farkını kapatır.
- **Bi et al. 2017** (*Patch-Based Optimization for Image-Based Texture Mapping*, SIGGRAPH 2017; 3. parti C++: [OneEyedEagle/EAGLE-TextureMapping](https://github.com/OneEyedEagle/EAGLE-TextureMapping), lisans: doğrulanamadı): Kaynak görünümler arasında yama/optik-akış hizalaması yapar; çok temiz ama hackathon için ağır/yavaştır.

### < 45 Dk'da Uygulanabilir NumPy / PyTorch Çözümü (Sıfır Ghosting, Dikişsiz)
MRF kurmadan benzer sonucu veren 3 pratik kural:
1. **Z-Buffer Derinlik Kenarı + Göz Maskesi Erozyonu:** Her görünümde derinlik gradyanının yüksek olduğu (burun sırtı / göz çukuru sınırı) yerlerde 4-6 px güvenlik marjı maskele; göz/kirpik segmentasyon maskesini 3 px genişlet (`dilate`) ve burun UV texel'lerine bulaşmasını yasakla.
2. **Keskin Açı Ağırlığı + Aykırı Değer (Outlier) Reddi:** `w = vis * clamp(N·V, 0, 1)^8 * edge_margin`. En iyi görünümdeki renkten (`c_best`) fazla sapan (özellikle çok daha koyu = kirpik/gölge) görünümlerin ağırlığını sıfırla!
3. **2-Bant (Burt-Adelson) Frekans Harmanlama:** Düşük frekanslı rengi (Gaussian blur) yumuşak ağırlıkla karıştır (dikiş izi yok), **yüksek frekanslı detayı yalnızca en iyi tek görünümden (`argmax`) al** (çift görüntü / ghosting imkânsız!).

```python
import torch
import torch.nn.functional as F

def bake_ghost_free_uv(colors, vis, ndotv, z_edge_mask, eye_dilated_mask, tau=0.12):
    """
    colors:           [K, 3, H, W]  (0..1) her kameradan UV uzayına örneklenmiş foto
    vis:              [K, 1, H, W]  (0/1) Z-buffer görünürlük maskesi
    ndotv:            [K, 1, H, W]  yüzey normali · kamera bakış vektörü
    z_edge_mask:      [K, 1, H, W]  derinlik süreksizliğinden (burun kenarı) >=4px uzak ise 1
    eye_dilated_mask: [K, 1, H, W]  kirpik/göz bölgesinde 1 (burun UV bölgesinde reddedilir)
    """
    # 1) Keskin açı + kenar güvenliği + kirpik sızıntı engeli
    w = vis * z_edge_mask * (1.0 - eye_dilated_mask) * torch.clamp(ndotv, 0.0, 1.0).pow(8)
    w = w * (ndotv > 0.25).float()                           # Sıyırma açılarını (<15°) tamamen at

    # 2) En iyi görünümü referans al, aykırı (özellikle kirpik gibi koyu) görünümleri reddet
    best_idx = w.argmax(dim=0, keepdim=True)                 # [1, 1, H, W]
    c_best = torch.gather(colors, 0, best_idx.expand(1, 3, -1, -1))
    diff = (colors - c_best).abs().mean(dim=1, keepdim=True)
    darker = (c_best.mean(1, True) - colors.mean(1, True)) > (tau * 0.7)
    w_clean = w * ((diff < tau) & (~darker)).float()
    w_clean = torch.where(w_clean.sum(0, True) > 1e-6, w_clean, w)  # Fallback

    # 3) 2-Bant Harmanlama: Düşük frekans yumuşak (dikişsiz), yüksek frekans tek görünüm (ghost-free)
    def lowpass(x):
        return F.avg_pool2d(F.pad(x, (4, 4, 4, 4), mode='reflect'), kernel_size=9, stride=1)

    low_all  = lowpass(colors)
    high_all = colors - low_all
    w_soft   = w_clean / (w_clean.sum(dim=0, keepdim=True) + 1e-6)
    uv_low   = (low_all * w_soft).sum(dim=0)                 # [3, H, W] dikişsiz ton geçişi
    uv_high  = torch.gather(high_all, 0, best_idx.expand(1, 3, -1, -1)).squeeze(0)  # sıfır ghost
    return torch.clamp(uv_low + uv_high, 0.0, 1.0)
```

---

## Önerilen 2 Saatlik Uygulama Sırası (Yarın 12:30 İçin)
1. **0:00–0:40:** Three.js'de `createPhotoDepthMaterial` ("Photo+Depth" varsayılan mod) + baked UV'den cilt maskeli Sobel normal map.
2. **0:40–1:25:** Doku pişiricide `bake_ghost_free_uv` (Z-kenar erozyonu + `ndotv^8` + koyu aykırı değer reddi + 2-bant harmanlama) → iç göz pınarı gri lekesi biter.
3. **1:25–2:00:** `nvdiffrast` silüet rafinasyon maskesini yanak/çene/alın/jawline'a genişletip cotangent Laplacian ekle; zaman kalırsa `n8ao` aç.
