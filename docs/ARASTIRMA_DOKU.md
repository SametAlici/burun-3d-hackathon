# Çoklu Bakış FLAME Doku Fırınlama (Texture Baking) & Görselleştirme Araştırması

Hackathon (kalan süre ~16 saat, RTX 5060 8 GB, bütçe <60 sn/kişi, mevcut ~15 sn) için mevcut 6 görsel soruna (dikiş/renk sıçraması, boyun/çene altı uzaması, arka kafa, göz kontaminasyonu, üst üste binme bulanıklığı, CG görünümü) odaklı somut bulgular.

## Özet Karşılaştırma Tablosu

| Yöntem | Kaynak (link) | Lisans | Süre etkisi | Kimlik riski | Bizim için öneri |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Global Seam Leveling + Açı/Göz Kilidi | [nmoehrle/mvs-texturing](https://github.com/nmoehrle/mvs-texturing) | BSD-3-Clause | +0.2–0.5 sn | Yok | **Hemen yap** |
| UV Laplacian Piramit (Multi-Band) Harmanlama | [TracelessLe/multi-band-blending-python](https://github.com/TracelessLe/multi-band-blending-python) | MIT (doğrulanamadı) | +0.3–0.6 sn | Yok | **Hemen yap** |
| Yüz Kilitli UV LaMa Inpainting (boyun/arka kafa) | [advimman/lama](https://github.com/advimman/lama) / [simple-lama-inpainting](https://pypi.org/project/simple-lama-inpainting/) | Apache-2.0 (ağırlık şartı doğrulanamadı) | +0.5–1.5 sn (GPU) | Yok (yüz kilitli) | **Hemen yap** |
| Three.js Hibrit `emissiveMap` + `NeutralToneMapping` | [mrdoob/three.js](https://github.com/mrdoob/three.js/tree/master/examples) | MIT | 0 sn (istemci) | Yok | **Hemen yap** |
| UV Poisson Blending (yerel dikiş yumuşatma) | [wang-zidu/3DDFA-V3](https://github.com/wang-zidu/3DDFA-V3) (`cv2.seamlessClone`) | MIT | +0.4–1.0 sn | Çok düşük | **Opsiyonel** |
| MRF / Graph-Cut En İyi Bakış Seçimi | [nmoehrle/mvs-texturing](https://github.com/nmoehrle/mvs-texturing) | BSD-3-Clause | +1–3 sn | Yok | **Opsiyonel** |
| FFHQ-UV / İstatistiksel Albedo Prior | [csbhr/FFHQ-UV](https://github.com/csbhr/FFHQ-UV) | MIT (veri/FLAME ayrı) | +2–5 sn | Orta | **Opsiyonel** |
| OSTeC / Relightify (GAN/Diffusion UV tamamlama) | [barisgecer/OSTeC](https://github.com/barisgecer/OSTeC) | CC BY-NC-SA 4.0 / CC BY 4.0 | +15–90 sn | Yüksek | **Yapma** |
| Real-ESRGAN (yüz üzerinde) | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause | +0.2–0.5 sn | Yüksek (mumsu/yapay) | **Yapma** (yüz) / **Opsiyonel** (saç) |
| GFPGAN / CodeFormer | [TencentARC/GFPGAN](https://github.com/TencentARC/GFPGAN) / [sczhou/CodeFormer](https://github.com/sczhou/CodeFormer) | Apache-2.0 / NTU S-Lab (NC) | +0.5–1.5 sn | Yüksek (kimlik kayması) | **Yapma** |

---

## 1. Açık Kaynak FLAME / 3DMM Projelerinde Çoklu Bakış Doku Fırınlama

* **mvs-texturing ("Let There Be Color!", ECCV 2014)** — [nmoehrle/mvs-texturing](https://github.com/nmoehrle/mvs-texturing) (BSD-3-Clause): Çoklu bakış dokulamada altın standart. Her üçgene tek bakış atar (MRF + graph-cut ile dikiş kenarlarını gizler), ardından **Global Seam Leveling** (dikiş düğümlerinde en küçük kareler renk offseti) ve **Local Seam Leveling** (dikiş bandında Poisson blending) uygular. *2 saatte uyarlama:* C++ aracını çağırmak yerine Global Seam Leveling denklemini Python/SciPy veya PyTorch ile mevcut UV baker'a ekleyin.
* **HRN / MV-HRN (CVPR 2023)** — [youngLBW/HRN](https://github.com/youngLBW/HRN) (Apache-2.0): Her bakıştan diferansiyellenebilir render ile kaba UV çıkarır, bakışları istatistiksel kafa şablonuyla harmanlar ve De-Retouching Module (DRM) ile gölge/leke temizler. BFM/özel topolojiye bağlı olduğundan 2 saatte FLAME'e portlamak riskli.
* **DECA / EMOCA / MICA / TRUST / metrical-tracker / Neural Head Avatars** — [yfeng95/DECA](https://github.com/yfeng95/DECA), [radekd91/emoca](https://github.com/radekd91/emoca), [Zielon/MICA](https://github.com/Zielon/MICA), [HavenFeng/TRUST](https://github.com/HavenFeng/TRUST), [Zielon/metrical-tracker](https://github.com/Zielon/metrical-tracker), [philgras/neural-head-avatars](https://github.com/philgras/neural-head-avatars) (**Tümü MPG Non-Commercial araştırma lisansı**): DECA/EMOCA/metrical-tracker fotoğraftan doğrudan çoklu-bakış keskin doku fırınlamaz; FLAME istatistiksel albedo (PCA) katsayısı + küresel harmonik (SH) ışık optimize eder, bu yüzden foto-gerçekçi gözenek/sakal detayında zayıf kalırlar.
* **VHAP** — [ShenhanQian/VHAP](https://github.com/ShenhanQian/VHAP) (CC BY-NC-SA 4.0 + TME kısıtı): Çoklu bakış video/fotoğraflardan FLAME takibi yapar; doku için doğrudan UV baker yerine 3D Gaussian Splatting (GaussianAvatars) tarafına aktarır.
* **NextFace** — [abdallahdib/NextFace](https://github.com/abdallahdib/NextFace) (GPL, yalnızca araştırma/eğitim): Difüz + speküler albedo ve SH ışığı optimize eder; multi-view destekler ancak BFM tabanlı ve yavaştır (dakikalar, doğrulanamadı).
* **3DDFA-V3** — [wang-zidu/3DDFA-V3](https://github.com/wang-zidu/3DDFA-V3) (MIT; BFM ayrı): `model/recon.py` içinde UV PCA dokusu ile görünen fotoğraf dokusunu ağırlıklı/Poisson (`seamlessClone`) harmanlar.
* **UV Tamamlama Ailesi:** [csbhr/FFHQ-UV](https://github.com/csbhr/FFHQ-UV) (MIT; FLAME UV uyumlu, 50k normalize UV veri seti + StyleGAN tabanlı tamamlama), [barisgecer/OSTeC](https://github.com/barisgecer/OSTeC) (CC BY-NC-SA 4.0; StyleGAN optimizasyonu, yavaş), [lattas/AvatarMe](https://github.com/lattas/AvatarMe) (akademik NC; reflectance tamamlama), Relightify (ICCV 2023, CC BY 4.0 makale, tam açık kod/ağırlık durumu doğrulanamadı; difüzyon tabanlı, yavaş).
* **Diğer Referanslar:** [hliuw/TextureConsolidation](https://github.com/hliuw/TextureConsolidation) (lisans doğrulanamadı; gradyan alanı dikişsizleştirme), [rafapages/SSMVtex](https://github.com/rafapages/SSMVtex) (lisans doğrulanamadı; çoklu bakış görünürlük + harmanlama).

**Çıkarım:** Mevcut `weights^4` baker'ınız zaten hızlı (~15 sn). Sıfırdan yeni neural pipeline kurmak yerine, `mvs-texturing` + **Laplacian piramit harmanlama** + **göz/açı kilidi** eklemek en yüksek görsel sıçramayı <2 saatte verir.

---

## 2. NumPy / PyTorch ile <2 Saatte Uygulanabilir Pratik Algoritmalar

Sorun eşleşmesi:
* **Göz kontaminasyonu (#4) & Boyun uzaması (#2):** Göz UV maskesinde yan kameraların ağırlığını `0` yapın (yalnızca ön fotoğraf, `cos > 0.6`). Tüm UV'de `cos(normal, view_dir) < 0.35` piksellerini **tamamen reddedin** (uzayan boyun/çene altı pikseli harmanlamaya hiç girmesin).
* **Dikiş / renk sıçraması (#1):** Sadece ön fotoğrafa skaler pozlama eşitleme yerine, tüm örtüşen bakış çiftleri $(i, j)$ üzerinden **Global Affine Seam Leveling** çözün (kanal başına $g_i c + b_i$, ön kamera $g_0=1, b_0=0$ sabit).
* **Üst üste binme bulanıklığı (#5):** Doğrusal ortalama (`weights^4`) yüksek frekanslı detayları (gözenek, kaş, sakal) eritir. **Laplacian Piramit Harmanlama** alçak frekansta yumuşak geçiş (sıfır dikiş), yüksek frekansta tek en iyi bakış (sıfır bulanıklık) sağlar.
* **Poisson Blending / MRF:** Laplacian piramit zaten UV uzayında Poisson'a çok yakın sonuç verir ve PyTorch'ta 50x daha kolaydır. MRF smoothing gerekirse `argmax(weight)` haritasına sadece 1-2 iterasyon çoğunluk/Gaussian yumuşatma (Potts benzeri) uygulamak <10 satırda yeterlidir.

### Öneri 1 Pseudo-Kod: Göz/Açı Kilidi + Global Affine Seam Leveling (<45 dk)

```python
# views_rgb: (V, H, W, 3) float32 [0,1], cos_map: (V, H, W), valid: (V, H, W) bool
# eye_uv_mask: (H, W) bool (FLAME göz+kirpik UV bölgesi)
def prepare_weights_and_level_colors(views_rgb, cos_map, valid, eye_uv_mask, front_idx=0):
    # 1) Grazing reddi (boyun/çene altı streak önleme) + göz kilidi
    w = np.where(valid & (cos_map > 0.35), cos_map ** 3, 0.0)
    for v in range(len(views_rgb)):
        if v != front_idx:
            w[v, eye_uv_mask] = 0.0  # Gözler sadece ön fotoğraftan gelsin

    # 2) Global Affine Renk/Pozlama Eşitleme (front_idx referans: g=1, b=0)
    V = views_rgb.shape[0]
    leveled = views_rgb.copy()
    for ch in range(3):
        # A * x = y: her view v!=front için 2 bilinmeyen (g_v, b_v)
        # Örtüşen piksellerde: w_i*w_j * ( (g_i*I_i + b_i) - (g_j*I_j + b_j) ) = 0
        # + regülarizasyon: lam*(g_v - 1)^2 + lam*(b_v)^2
        rows, rhs = [], []
        idx_map = {v: k for k, v in enumerate([i for i in range(V) if i != front_idx])}
        n_vars = 2 * (V - 1)
        for i in range(V):
            for j in range(i + 1, V):
                ov = (w[i] > 0.1) & (w[j] > 0.1) & (~eye_uv_mask)
                if ov.sum() < 200:
                    continue
                # Hız için 2000 piksel örnekle, medyan/Huber için aykırıları kırp
                pi, pj = views_rgb[i, ov, ch], views_rgb[j, ov, ch]
                step = max(1, len(pi) // 2000)
                pi, pj, wij = pi[::step], pj[::step], np.sqrt(w[i, ov] * w[j, ov])[::step]
                A = np.zeros((len(pi), n_vars), dtype=np.float32)
                y = np.zeros(len(pi), dtype=np.float32)
                if i == front_idx: y -= wij * pi
                else: A[:, 2*idx_map[i]] = wij * pi; A[:, 2*idx_map[i]+1] = wij
                if j == front_idx: y += wij * pj
                else: A[:, 2*idx_map[j]] = -wij * pj; A[:, 2*idx_map[j]+1] = -wij
                rows.append(A); rhs.append(y)
        # Tikhonov regülarizasyonu (renk sapmasını sınırla)
        reg_A = np.eye(n_vars, dtype=np.float32) * 5.0
        reg_y = np.tile([5.0, 0.0], V - 1).astype(np.float32)
        rows.append(reg_A); rhs.append(reg_y)
        sol, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
        for v, k in idx_map.items():
            g, b = np.clip(sol[2*k], 0.6, 1.5), np.clip(sol[2*k+1], -0.25, 0.25)
            leveled[v, :, :, ch] = np.clip(g * views_rgb[v, :, :, ch] + b, 0.0, 1.0)
    return leveled, w
```

### Öneri 2 Pseudo-Kod: UV Uzayında Çok-Bantlı (Laplacian Piramit) Harmanlama (<1 saat)

```python
import cv2, numpy as np

def multiband_uv_blend(leveled_rgb, weights, levels=5):
    """
    leveled_rgb: (V, H, W, 3) float32 [0,1] (görülmeyen pikseller önce en yakın renkle push-pull doldurulmalı!)
    weights:     (V, H, W) float32 >= 0
    Alçak frekanslar yumuşak ağırlıkla (dikişsiz renk), yüksek frekanslar keskin best-view ile (bulanıksız) birleşir.
    """
    V, H, W, _ = leveled_rgb.shape
    any_seen = weights.sum(axis=0) > 1e-6

    # En iyi bakış (keskin maske) + hafif Potts/Gaussian yumuşatma (küçük gürültü adacıklarını temizler)
    smooth_w = np.stack([cv2.GaussianBlur(weights[v], (0, 0), 3.0) for v in range(V)])
    best_v = np.argmax(smooth_w, axis=0)
    sharp_masks = np.stack([(best_v == v).astype(np.float32) for v in range(V)])
    soft_masks = weights / (weights.sum(axis=0, keepdims=True) + 1e-6)

    # Her view için Laplacian piramit; maskeler için Gaussian piramit
    # İpucu: level 0-1 (ince detay) -> sharp_masks, level 2..L (renk/ışık) -> soft_masks!
    out_pyr = [np.zeros((H >> l, W >> l, 3), np.float32) for l in range(levels + 1)]
    w_sum_pyr = [np.zeros((H >> l, W >> l, 1), np.float32) for l in range(levels + 1)]

    for v in range(V):
        img = leveled_rgb[v]
        # Görülmeyen pikselleri kenardan içeriye kopyala (inpaint/dilation), yoksa siyah hale yayılır!
        g_img, g_sharp, g_soft = [img], [sharp_masks[v]], [soft_masks[v]]
        for _ in range(levels):
            g_img.append(cv2.pyrDown(g_img[-1]))
            g_sharp.append(cv2.pyrDown(g_sharp[-1]))
            g_soft.append(cv2.pyrDown(g_soft[-1]))
        for l in range(levels):
            up = cv2.pyrUp(g_img[l + 1], dstsize=(g_img[l].shape[1], g_img[l].shape[0]))
            lap = g_img[l] - up
            m = g_sharp[l] if l < 2 else g_soft[l]  # İnce detay keskin, renk yumuşak!
            out_pyr[l] += lap * m[..., None]
            w_sum_pyr[l] += m[..., None]
        out_pyr[levels] += g_img[levels] * g_soft[levels][..., None]
        w_sum_pyr[levels] += g_soft[levels][..., None]

    # Piramidi normalize edip geri birleştir
    cur = out_pyr[levels] / (w_sum_pyr[levels] + 1e-6)
    for l in range(levels - 1, -1, -1):
        cur = cv2.pyrUp(cur, dstsize=(out_pyr[l].shape[1], out_pyr[l].shape[0]))
        cur += out_pyr[l] / (w_sum_pyr[l] + 1e-6)
    return np.clip(cur, 0.0, 1.0), any_seen
```

---

## 3. Boyun, Çene Altı ve Arka Kafa Doku Tamamlama (Kimliği Koruyarak)

* **Neden mevcut boyun/çene altı çizgili (streaky)?** Kamera açısı yüzeye teğet (`cos < 0.35`) olduğunda 2-3 görüntü pikseli onlarca UV pikseline gerilir; difüzyon öncesi bu kötü pikseller "görüldü" sayıldığı için içeriye çamur taşınır. **İlk kural:** Boyun/çene altında düşük `cos` ve yüksek ekran-UV gerilimi (Jacobian) olan pikselleri **görülmedi (unseen)** olarak işaretlemek.
* **Yöntem Kıyaslaması:**
  1. **Yüz Kilitli LaMa Inpainting ([advimman/lama](https://github.com/advimman/lama), Apache-2.0; pip: `simple-lama-inpainting`):** Fast Fourier Convolutions (FFC) sayesinde büyük boşluklarda doku ve renk sürekliliğini mükemmel tutar. RTX GPU'da 1024×1024 tek geçiş ~0.5–1.5 sn (RTX 5060 tam ölçümü doğrulanamadı). **Kimlik riski sıfır**, çünkü yüz UV bölgesi maskede `0` (dokunulmaz) tutulur; yalnızca boyun, çene altı, kulak arkası ve geçiş bölgeleri doldurulur.
  2. **Sol-Sağ Simetri Aynalama:** Yalnızca bir profil (ör. +45°/+90°) varsa karşı yanağın/kulağın/boynun görülmeyen kısmını UV ekseninde aynalayıp renk eşitlemek kimliği korur (yüzün görülen kısmına dokunmadan).
  3. **FLAME İstatistiksel Albedo / FFHQ-UV Prior ([csbhr/FFHQ-UV](https://github.com/csbhr/FFHQ-UV), MIT):** Kişinin görülen yanak/boyun ten rengine ortalama renk eşitlemesi (mean/std transfer) yapılmış nötr bir boyun/kulak alt tabanı hazırlar, üzerine LaMa veya Poisson geçiş uygulanırsa çene altı "tek renk plastik" görünmez.
  4. **Arka Kafa / Tepe (Saç):** Mevcut exemplar saç yaması senteziniz iyi bir başlangıç; bunu LaMa ile saç çizgisi sınırında (15-25 px bant) harmanlarsanız saç-alın/ense geçişindeki yapay keskin sınır tamamen kaybolur.

### Öneri 3 Pseudo-Kod: Yüz Kilitli Boyun/Çene Altı/Arka Kafa LaMa + Simetri Doldurma (<45 dk)

```python
# pip install simple-lama-inpainting (Apache-2.0)
from simple_lama_inpainting import SimpleLama
from PIL import Image
import cv2, numpy as np

lama = SimpleLama()  # Başlangıçta 1 kez yükle (VRAM ~0.5-1 GB)

def complete_unseen_uv_safe(baked_uv, seen_mask, face_lock_mask, hair_uv_mask):
    """
    baked_uv:       (H, W, 3) float32 [0,1] (multiband_uv_blend çıktısı)
    seen_mask:      (H, W) bool (cos > 0.35 geçen güvenilir pikseller)
    face_lock_mask: (H, W) bool (göz, burun, ağız, görünen yanaklar -> ASLA DEĞİŞMEZ)
    hair_uv_mask:   (H, W) bool (mevcut exemplar saç yamasıyla doldurulan bölge)
    """
    uv = baked_uv.copy()
    valid = seen_mask.copy()

    # 1) Önce eksik kulak/boyun kenarları için güvenli yatay simetri (FLAME UV simetrikse)
    flipped_uv = uv[:, ::-1]
    flipped_valid = valid[:, ::-1]
    sym_fill = (~valid) & flipped_valid & (~face_lock_mask) & (~hair_uv_mask)
    uv[sym_fill] = flipped_uv[sym_fill]
    valid[sym_fill] = True

    # 2) Kalan görülmemiş boyun/çene altı/ense piksellerini LaMa ile doldur
    inpaint_mask = (~valid) & (~face_lock_mask)
    # Maskeyi 4 px genişlet ki çamurlu sınır pikselini de temizlesin (yüz kilidi hariç)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inpaint_mask = (cv2.dilate(inpaint_mask.astype(np.uint8), k) > 0) & (~face_lock_mask)

    if inpaint_mask.any():
        img_u8 = (np.clip(uv, 0, 1) * 255).astype(np.uint8)
        mask_u8 = (inpaint_mask.astype(np.uint8) * 255)
        filled = np.array(lama(Image.fromarray(img_u8), Image.fromarray(mask_u8)), np.float32) / 255.0
        # Yumuşak sınır (feathered alpha) ile sadece kilit dışı alanlara yaz
        alpha = cv2.GaussianBlur(inpaint_mask.astype(np.float32), (0, 0), 3.0)
        alpha[face_lock_mask] = 0.0
        uv = uv * (1.0 - alpha[..., None]) + filled * alpha[..., None]
    return uv
```

---

## 4. Real-ESRGAN / GFPGAN / CodeFormer: Keskinleştirme Değerlendirmesi

| Araç | Lisans | 1024×1024 Hız (RTX GPU) | Kimlik Riski | Karar |
| :--- | :--- | :--- | :--- | :--- |
| **Real-ESRGAN** ([xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)) | BSD-3-Clause | ~0.1–0.3 sn (VRAM ~2.5–4 GB) | **Yüksek** (yüzde yapay/mumsu doku, göz bozulması) | Yüzde **YAPMA**; düşük çözünürlüklü saç/arka kafa yamasında opsiyonel |
| **GFPGAN v1.4** ([TencentARC/GFPGAN](https://github.com/TencentARC/GFPGAN)) | Apache-2.0 | ~0.3–0.6 sn (VRAM ~3.5–5 GB) | **Yüksek** (StyleGAN2 prior: aşırı pürüzsüz "airbrush", gözenek/ben silme, genel yüze kayma) | **YAPMA** |
| **CodeFormer** ([sczhou/CodeFormer](https://github.com/sczhou/CodeFormer)) | **NTU S-Lab 1.0 (Ticari Değil)** | ~0.4–0.9 sn (VRAM ~4–6 GB) | **Orta** ($\omega=0.8$ ile en iyi koruyan ama yine de jeneratif halüsinasyon riski + NC lisans) | **YAPMA** |

**Öneri:** Jüri 3D modeli gerçek kişiyle yüz yüze kıyaslayacağı için jeneratif yüz restorasyonu **kullanmayın**; en küçük kimlik kayması ("başkasına benzemiş") puan kaybettirir. Bulanıklığın gerçek çözümü #2'deki **Laplacian piramit yüksek-frekans tek-bakış seçimi** + çok hafif klasik `Unsharp Mask` (`sigma=1.0, amount=0.25–0.35`) kullanmaktır (süre <10 ms, kimlik riski %0).

---

## 5. Three.js ile Baked-Lighting Fotoğraf Dokusunda Foto-Gerçekçi Cilt Render'ı

**"CG / Plastik" görünümünün 3 ana sebebi:**
1. **Çift Gölgeleme (Double Shading):** Fotoğraf dokusu zaten gerçek ışığı ve gölgeleri içerir; bunu doğrudan `MeshStandardMaterial.map` + sert `DirectionalLight` ile aydınlatınca gölgeler ikiye katlanır, yüz çamurlaşır.
2. **Yanlış Tone Mapping:** `ACESFilmicToneMapping` ten tonlarını aşırı kontrastlı ve turuncuya kayık ("oyun karakteri") gösterir.
3. **Mat Gözler:** Tüm kafada tek roughness değeri (ör. 0.5) kullanılınca göz küresi parlamaz ve "ölü manken" etkisi doğar.

**En Foto-Gerçekçi Three.js Kurulumu (20 dk'da uygulanır):**
* **Renderer:** `renderer.outputColorSpace = THREE.SRGBColorSpace;` + `renderer.toneMapping = THREE.NeutralToneMapping;` (Khronos PBR Neutral — ten tonlarını bozmaz) + `renderer.toneMappingExposure = 1.0;`. Doku yüklerken **mutlaka** `texture.colorSpace = THREE.SRGBColorSpace;`.
* **Mod A — Birebir Fotoğraf Modu (En Yüksek Benzerlik):** `MeshBasicMaterial({ map: tex, toneMapped: false })`. Çift gölgeleme %0; ancak burun düzenlerken (nose editing) geometrideki değişimi görmek için ışık tepkisi kaybolur.
* **Mod B — Hibrit Foto + Işık Tepkili Mod (Burun Düzenleme İçin Önerilen):** Dokuyu hem `emissiveMap` (%70–80 baz fotoğraf sadakati) hem de düşük katkı `map` (%20–30 yumuşak 3D hacim okuma) olarak verip, `RoomEnvironment` IBL (`envMapIntensity: 0.3–0.4`) + `MeshPhysicalMaterial` (`roughness: 0.55–0.65`, `metalness: 0.0`, hafif `sheen: 0.3`, `sheenRoughness: 0.5`, `sheenColor: 0xffe4d6`) kullanın. Yüz maskesinden basit bir `roughnessMap` üretip **göz/dudak bölgesini `0.10–0.20`**, cildi `0.58`, saçı `0.75` yapın; gerçekçilik anında sıçrar.
* **Referanslar:** [mrdoob/three.js examples](https://github.com/mrdoob/three.js/tree/master/examples) (`webgl_materials_normalmap.html` Lee Perry-Smith baş taraması, `RoomEnvironment.js`, `NeutralToneMapping`).

---

## 6. Karşılaştırılabilecek Açık Kaynak "Fotoğraf → Dokulu 3D Kafa" Projeleri (2023–2026)

| Proje | Repo | Lisans | Doku & Çoklu Bakış Yaklaşımı | Bize Göre Artı / Eksi |
| :--- | :--- | :--- | :--- | :--- |
| **LAM (Large Avatar Model, 2025)** | [aigc3d/LAM](https://github.com/aigc3d/LAM) | Apache-2.0 (ağırlık/FLAME NC) | Tek fotoğraftan FLAME-bağlı 3DGS kafası (<1.5 sn) | Çok hızlı ve şık, ama GLB mesh + burun düzenleme yerine 3DGS üretir |
| **KaoLRM (3DV 2025)** | [CyberAgentAILab/KaoLRM](https://github.com/CyberAgentAILab/KaoLRM) | Apache-2.0 (ağırlık CC BY-NC / FLAME) | Çoklu/tek bakıştan LRM + FLAME tabanlı 2DGS | Çoklu bakış tutarlılığı iyi; standart GLB mesh/UV dokusu değil |
| **GAGAvatar (NeurIPS 2024)** | [xg-chu/GAGAvatar](https://github.com/xg-chu/GAGAvatar) | MIT (FLAME ayrı) | Tek fotoğraftan FLAME + 3DGS baş avatarı | Animasyon için harika; mesh düzenleme aracı için uygun değil |
| **SMIRK (CVPR 2024)** | [georgeretsi/smirk](https://github.com/georgeretsi/smirk) | MIT (FLAME/EMOCA ayrı) | FLAME ifade/geometri rekonstrüksiyonu | İfade doğruluğu yüksek, ancak çoklu-bakış fotoğraf dokusu fırınlamaz |
| **Pixel3DMM (2025)** | [SimonGiebenhain/pixel3dmm](https://github.com/SimonGiebenhain/pixel3dmm) | CC BY-NC 4.0 | Piksel hizalı 3DMM/FLAME tahmini | Geometri hizalaması güçlü; ticari değil ve çoklu-bakış UV baker değil |
| **HRN (CVPR 2023)** | [youngLBW/HRN](https://github.com/youngLBW/HRN) | Apache-2.0 | Hiyerarşik deplasman + MV-HRN UV harmanlama + DRM | Yüksek detay, ancak BFM tabanlı ve ağır; FLAME burun editörümüze uymaz |
| **PanoHead (CVPR 2023)** | [SizheAn/PanoHead](https://github.com/SizheAn/PanoHead) | Akademik NC (FFHQ-F) | 360° tam kafa GAN (arka kafa dahil) | 360° kafa üretir ama gerçek kişiyi PTI ile uydurmak yavaş ve kimlik riskli |
| **TEMPEH** | [TimoBolkart/TEMPEH](https://github.com/TimoBolkart/TEMPEH) | MPG / FLAME NC | Kalibreli çoklu bakıştan hızlı FLAME kaydı | Sadece kalibreli stüdyo kameralarında geometri; doku fırınlama yok |

**Sonuç (Öncelik Sırası — 16 Saatlik Plan):** (1) Açı eşiği (`cos > 0.35`) + göz kilidi + Global Affine Seam Leveling, (2) UV Laplacian Piramit Harmanlama, (3) Yüz kilitli `simple-lama-inpainting` boyun/çene altı tamamlama, (4) Three.js `NeutralToneMapping` + hibrit `emissiveMap` + göz roughness haritası. Toplam ek süre **<3 sn**, kodlama **<3–4 saat**, kimlik riski **%0**.
