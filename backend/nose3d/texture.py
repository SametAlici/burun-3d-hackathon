"""Doku pişirme: fotoğrafları FLAME UV haritasına izdüşürüp harmanlar (GPU şart değil; torch CPU/CUDA).

Akış:
 1. UV rasterizasyonu (topolojiye bağlı, bir kez hesaplanıp önbelleğe alınır): her texel → (üçgen, barisentrik)
 2. İş başına: texel 3D konumu + normali (fit edilmiş mesh'ten), her görünüme izdüşüm
 3. Görünürlük: texel'lerin kendisinden kurulan nokta z-buffer'ı (tolerans 2,5 mm)
 4. Ağırlık = max(0, n·v)^3 × görüntü kenarına yakınlık × (yüz maskesi varsa)
 5. Görünümler arası pozlama eşleme (ön fotoğrafa göre renk kazancı) → ağırlıklı harmanlama
 6. Hiç görülmeyen texel'ler: saç/ten rengiyle doldurma + inpaint; UV adaları arası boşluklar genişletilir
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

try:
    import torch
    from . import config
    from .flame import UVLayout
except ImportError:  # Mac'te torch kurulu olmayabilir; saf NumPy yardımcıları yine de çalışır
    torch = None  # type: ignore[assignment]
    config = None  # type: ignore[assignment]
    UVLayout = None  # type: ignore[assignment,misc]

if TYPE_CHECKING:
    from .flame import UVLayout

TEX_SIZE = int(__import__("os").environ.get("NOSE_TEX_SIZE", 2048))
BLEND_POW = float(__import__("os").environ.get("NOSE_BLEND_POW", 4.0))
MULTIBAND = int(__import__("os").environ.get("NOSE_MULTIBAND", 1))
LOW_SIGMA = float(__import__("os").environ.get("NOSE_LOW_SIGMA", 14.0))      # texel — bant ayrımı
WEIGHT_SIGMA = float(__import__("os").environ.get("NOSE_WEIGHT_SIGMA", 24.0))  # texel — düşük bant ağırlık yumuşatma
CONSIST_TOL = float(__import__("os").environ.get("NOSE_CONSIST_TOL", 0.09))   # renk sapma toleransı (0 = kapalı)
LEVELING = int(__import__("os").environ.get("NOSE_LEVELING", 1))                # global afin renk eşitleme
NOSE_AO = int(__import__("os").environ.get("NOSE_AO", 1))                      # burun deliği/oluk gölgesi
NOSTRIL_CLEAN = int(__import__("os").environ.get("NOSE_NOSTRIL_CLEAN", 1))    # burun tabanı yanlış koyu leke temizliği
ALAR_FRONT = int(__import__("os").environ.get("NOSE_ALAR_FRONT", 1))          # kanat–yanak bandında ön fotoğraf
EAR_WTA = int(__import__("os").environ.get("NOSE_EAR_WTA", 1))                # kulakta tek en iyi görünüm (WTA)
CONSIST_SIGMA = float(__import__("os").environ.get("NOSE_CONSIST_SIGMA", 3.0))  # texel — karşılaştırma bulanıklığı


@dataclass
class UVRaster:
    size: int
    face_id: np.ndarray   # (S,S) int32, -1 = boş
    bary: np.ndarray      # (S,S,3) float32


def _raster_key(uv: UVLayout, faces: np.ndarray, size: int) -> str:
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(uv.vt, np.float32).tobytes())
    h.update(np.ascontiguousarray(uv.ft, np.int64).tobytes())
    h.update(str(size).encode())
    return h.hexdigest()[:16]


def rasterize_uv(uv: UVLayout, size: int = TEX_SIZE, cache_dir: Path | None = None) -> UVRaster:
    """UV uzayında üçgenleri rasterize eder. Görüntü kuralı: v yukarı → satır = (1 - v)·S."""
    cache_dir = cache_dir or config.FLAME_DIR
    key = _raster_key(uv, uv.ft, size)
    cache = Path(cache_dir) / f"uv_raster_{key}.npz"
    if cache.exists():
        d = np.load(cache)
        return UVRaster(size, d["face_id"], d["bary"])
    face_id = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    pts = np.stack([uv.vt[:, 0] * size - 0.5, (1.0 - uv.vt[:, 1]) * size - 0.5], 1)  # piksel merkezleri
    tri = pts[uv.ft]  # (F,3,2)
    for f in range(len(tri)):
        a, b, c = tri[f]
        x0 = max(int(np.floor(min(a[0], b[0], c[0]))), 0)
        x1 = min(int(np.ceil(max(a[0], b[0], c[0]))), size - 1)
        y0 = max(int(np.floor(min(a[1], b[1], c[1]))), 0)
        y1 = min(int(np.ceil(max(a[1], b[1], c[1]))), size - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        yy, xx = ys[inside], xs[inside]
        face_id[yy, xx] = f
        bary[yy, xx] = np.stack([w0[inside], w1[inside], w2[inside]], 1)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, face_id=face_id, bary=bary)
    except OSError:
        pass
    return UVRaster(size, face_id, bary)


_GLCTX = None


def build_region_mat_map(uv: UVLayout, masks: dict[str, np.ndarray], size: int = 512) -> np.ndarray | None:
    """CPU-only linear RGB material data; geometric faces are required across UV seams.

    R: roughness, G: specular strength, B: eyeball-only catchlight weight.
    Build once per Engine, never per reconstruction or on the GPU.
    """
    if uv is None or not masks or getattr(uv, "faces", None) is None:
        return None
    faces = np.asarray(uv.faces, dtype=np.int64)
    if not len(faces) or faces.shape != uv.ft.shape:
        return None
    if size < 1:
        raise ValueError("Material map size must be positive")
    n = int(faces.max()) + 1
    colors = np.tile(np.array([0.68, 0.03, 0.0], np.float32), (n, 1))
    for names, value in (
        (("scalp",), (0.88, 0.00, 0.0)),
        (("face", "forehead"), (0.62, 0.045, 0.0)),
        (("nose",), (0.44, 0.09, 0.0)),
        (("lips",), (0.30, 0.13, 0.0)),
        (("left_eyeball", "right_eyeball"), (0.06, 0.42, 1.0)),
    ):
        for name in names:
            indices = np.asarray(masks.get(name, []), dtype=np.int64).reshape(-1)
            indices = indices[(indices >= 0) & (indices < n)]
            colors[indices] = value
    raster = rasterize_uv(uv, size=size)
    valid = raster.face_id >= 0
    if not valid.any():
        return None
    image = np.empty((size, size, 3), np.float32)
    image[:] = (0.68, 0.03, 0.0)
    triangle_colors = colors[faces[raster.face_id[valid]]]
    image[valid] = np.sum(triangle_colors * raster.bary[valid, :, None], axis=1)
    image = _dilate(np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8), valid, iters=6)
    # Padding before blurring keeps UV island borders free of dark data seams.
    image[..., :2] = cv2.GaussianBlur(image[..., :2], (0, 0), 1.7)
    image[..., 2] = cv2.GaussianBlur(image[..., 2], (0, 0), 1.0)
    return image


def _raster_depth(V: torch.Tensor, Fm: torch.Tensor, R: torch.Tensor, t: torch.Tensor, cam: dict, H: int, W: int):
    """nvdiffrast ile görünümün gerçek derinlik haritası (H,W) ve kapsama maskesi; kullanılamıyorsa None."""
    global _GLCTX
    if V.device.type != "cuda":
        return None
    try:
        import nvdiffrast.torch as dr
    except Exception:
        return None
    if _GLCTX is None:
        _GLCTX = dr.RasterizeCudaContext()
    Xc = V @ R.T + t
    z = Xc[:, 2].clamp(min=1e-3)
    u = cam["f"] * Xc[:, 0] / z + cam["cx"]
    v = cam["f"] * Xc[:, 1] / z + cam["cy"]
    # piksel merkezi i ↔ NDC 2(i+0.5)/W−1 ; satır 0 ↔ NDC y=−1 (görüntü satırlarıyla aynı yön)
    xn = 2 * (u + 0.5) / W - 1
    yn = 2 * (v + 0.5) / H - 1
    near, far = 0.02, 10.0
    zc = z * (far + near) / (far - near) - 2 * far * near / (far - near)
    clip = torch.stack([xn * z, yn * z, zc, z], -1)[None].contiguous()
    tri = Fm.to(torch.int32).contiguous()
    rast, _ = dr.rasterize(_GLCTX, clip, tri, resolution=[H, W])
    zmap, _ = dr.interpolate(z[None, :, None].contiguous(), rast, tri)
    return zmap[0, ..., 0], rast[0, ..., 3] > 0


def _gauss_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """x (C,H,W) → ayrılabilir Gauss bulanıklığı (yansıtmalı kenar)."""
    r = max(int(3 * sigma), 1)
    k = torch.exp(-(torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2) / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[0]
    y = torch.nn.functional.pad(x[None], (r, r, 0, 0), mode="reflect")
    y = torch.nn.functional.conv2d(y, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    y = torch.nn.functional.pad(y, (0, 0, r, r), mode="reflect")
    y = torch.nn.functional.conv2d(y, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return y[0]


def _two_band_blend(C: torch.Tensor, Wt: torch.Tensor, vi_idx: np.ndarray, S: int, dev) -> tuple[np.ndarray, np.ndarray]:
    """C (K,T,3) renkler, Wt (K,T) ağırlıklar → (S,S,3) doku ve görülen maskesi. Görünümler sırayla işlenir (bellek)."""
    rows = torch.as_tensor(vi_idx[:, 0], device=dev)
    cols = torch.as_tensor(vi_idx[:, 1], device=dev)
    low_num = torch.zeros(3, S, S, device=dev)
    low_den = torch.zeros(1, S, S, device=dev)
    hi_num = torch.zeros(3, S, S, device=dev)
    hi_den = torch.zeros(1, S, S, device=dev)
    # Tutarlılık (hayalet önleme): her texel'de en iyi gören görünümlerin (keskin ağırlık) yerel rengi referans.
    # Bir görünümün rengi buradan belirgin saparsa (ör. hizası kaymış fotoğrafın göz köşesi gölgesi burun yan
    # duvarına düşmüşse) o görünümün ağırlığı düşer; aynı bölgeyi doğru gören fotoğraf baskın kalır.
    ref = None
    if CONSIST_TOL > 0 and C.shape[0] > 1:
        # Texel başına en iyi görünüme göre normalize et: ham Wt**8 yatık bölgelerde float32 altına düşüp
        # referansı siyah yapıyor ve görünen pikselleri sessizce atıyordu
        wn = Wt / Wt.max(0, keepdim=True).values.clamp(min=1e-8)
        wsh = (wn ** (BLEND_POW * 2)) * (Wt > 0).float()
        ref_t = (C * wsh[..., None]).sum(0) / wsh.sum(0).clamp(min=1e-12)[..., None]      # (T,3)
        refg = torch.zeros(3, S, S, device=dev)
        refg[:, rows, cols] = ref_t.T
        mref = torch.zeros(1, S, S, device=dev)
        mref[0, rows, cols] = (wsh.sum(0) > 1e-12).float()
        ref = _gauss_blur(refg * mref, CONSIST_SIGMA) / _gauss_blur(mref, CONSIST_SIGMA).clamp(min=1e-6)
    for k in range(C.shape[0]):
        if float(Wt[k].max()) <= 0:
            continue
        Wk = torch.zeros(1, S, S, device=dev)
        Wk[0, rows, cols] = Wt[k]
        Ck = torch.zeros(3, S, S, device=dev)
        Ck[:, rows, cols] = C[k].T
        m = (Wk > 0).float()
        if ref is not None:
            ck_s = _gauss_blur(Ck * m, CONSIST_SIGMA) / _gauss_blur(m, CONSIST_SIGMA).clamp(min=1e-6)
            d = (ck_s - ref).abs().mean(0, keepdim=True)
            Wk = Wk * torch.exp(-(d / CONSIST_TOL) ** 2)
            m = (Wk > 1e-6).float()
        # Bu görünümün düşük frekansı: yalnız gördüğü texel'lerden normalize bulanıklık (görmediği yer karışmaz)
        low_k = _gauss_blur(Ck * m, LOW_SIGMA) / _gauss_blur(m, LOW_SIGMA).clamp(min=1e-6)
        high_k = (Ck - low_k) * m
        ws = _gauss_blur(Wk, WEIGHT_SIGMA) * m          # geniş, yumuşak ağırlık
        low_num += ws * low_k
        low_den += ws
        wh = Wk ** BLEND_POW                               # keskin ağırlık (en iyi gören baskın)
        hi_num += wh * high_k
        hi_den += wh
    seen = (low_den[0] > 1e-8)
    out = low_num / low_den.clamp(min=1e-8) + hi_num / hi_den.clamp(min=1e-12)
    out = out.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    seen_np = seen.cpu().numpy()
    out[~seen_np] = 0
    return out.astype(np.float32), seen_np


def _vertex_normals(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    fn = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=-1)
    vn = torch.zeros_like(v)
    for k in range(3):
        vn.index_add_(0, f[:, k], fn)
    return torch.nn.functional.normalize(vn, dim=-1)


def _sample(img: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """img (3,H,W) float, uv (N,2) piksel → (N,3) çift doğrusal örnekleme."""
    H, W = img.shape[1:]
    grid = torch.stack([uv[:, 0] / (W - 1) * 2 - 1, uv[:, 1] / (H - 1) * 2 - 1], -1)[None, None]
    out = torch.nn.functional.grid_sample(img[None], grid, mode="bilinear", align_corners=True)
    return out[0, :, 0].T


def _fib_hemisphere(n: int) -> np.ndarray:
    """+z etrafında kosinüs ağırlıklı yarıküre yönleri (Fibonacci) → (n,3)."""
    i = np.arange(n) + 0.5
    r = np.sqrt(i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(th), r * np.sin(th), np.sqrt(1 - r * r)], 1)


def vertex_ao(verts: np.ndarray, faces: np.ndarray, sel: np.ndarray, n_dirs: int = 48, radius: float = 0.025,
              device=None) -> np.ndarray:
    """Seçili vertex'ler için ortam kapanması (1 = açık, 0 = tamamen kapalı). Işın–üçgen testi (Möller–Trumbore),
    yalnız yakın üçgenlerle. Dönüş (V,) — seçilmeyenler 1."""
    dev = device or torch.device("cpu")
    ao = np.ones(len(verts), np.float32)
    if len(sel) == 0:
        return ao
    V = torch.as_tensor(verts, dtype=torch.float32, device=dev)
    Fm = torch.as_tensor(faces, dtype=torch.long, device=dev)
    VN = _vertex_normals(V, Fm)
    c = V[sel].mean(0)
    near_f = ((V[Fm].mean(1) - c).norm(dim=1) < float((V[sel] - c).norm(dim=1).max()) + radius)
    tri = V[Fm[near_f]]                                                        # (F,3,3)
    e1, e2, a0 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], tri[:, 0]
    D0 = torch.as_tensor(_fib_hemisphere(n_dirs), dtype=torch.float32, device=dev)
    sel_t = torch.as_tensor(sel, dtype=torch.long, device=dev)
    out = []
    for chunk in torch.split(sel_t, 32):
        n = VN[chunk]                                                          # (B,3)
        # n'e göre dik taban (t, b, n)
        h = torch.where(n[:, :1].abs() < 0.9, torch.tensor([1.0, 0, 0], device=dev), torch.tensor([0, 1.0, 0], device=dev))
        t = torch.nn.functional.normalize(torch.cross(h, n, dim=-1), dim=-1)
        b = torch.cross(n, t, dim=-1)
        dirs = D0[None, :, 0:1] * t[:, None] + D0[None, :, 1:2] * b[:, None] + D0[None, :, 2:3] * n[:, None]  # (B,R,3)
        o = (V[chunk] + n * 3e-4)[:, None, None, :]                            # (B,1,1,3)
        d = dirs[:, :, None, :]                                                # (B,R,1,3)
        p = torch.cross(d, e2[None, None], dim=-1)                             # (B,R,F,3)
        det = (e1[None, None] * p).sum(-1)
        inv = 1.0 / torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
        s = o - a0[None, None]
        u = (s * p).sum(-1) * inv
        q = torch.cross(s, e1[None, None].expand_as(s), dim=-1)
        v = (d * q).sum(-1) * inv
        tt = (e2[None, None] * q).sum(-1) * inv
        hit = (det.abs() > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (tt > 1e-4) & (tt < radius)
        out.append(1.0 - hit.any(-1).float().mean(-1))
    ao[sel] = torch.cat(out).cpu().numpy()
    return ao


EYE_CONTOURS = (
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
)


def _eye_opening_weight(view, u: torch.Tensor, v: torch.Tensor, H: int, W: int, dev) -> torch.Tensor:
    """Görünümde açık göz aralığının (kapak kenarı konturu, kirpik payı kadar daraltılmış) yumuşak maskesi → (T,)."""
    lmk = getattr(view, "lmk", None)
    if lmk is None or len(lmk) < 468:
        return torch.zeros_like(u)
    m = np.zeros((H, W), np.float32)
    for idx in EYE_CONTOURS:
        # Kirpik ve kapak kenarı gölgesi konturun hemen içinde → her göz kendi yüksekliğinin %18'i kadar daralır
        pts = np.round(np.asarray(lmk)[idx]).astype(np.int32)
        one = np.zeros((H, W), np.uint8)
        cv2.fillPoly(one, [pts], 255)
        eh = max(2, int(round(0.18 * max(1.0, float(np.ptp(pts[:, 1]))))))
        one = cv2.erode(one, np.ones((2 * eh + 1, 2 * eh + 1), np.uint8))
        m = np.maximum(m, cv2.GaussianBlur(one.astype(np.float32) / 255.0, (0, 0), max(1.0, eh / 2)))
    mt = torch.as_tensor(m, device=dev)
    return mt[v.round().long().clamp(0, H - 1), u.round().long().clamp(0, W - 1)]


def _smoothstep(x: np.ndarray) -> np.ndarray:
    """[0, 1] aralığında C1 yumuşak geçiş (3x² − 2x³)."""
    t = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)
    return t * t * (3.0 - 2.0 * t)


def clean_nostril_blobs(
    tex: np.ndarray,
    nose_mask: np.ndarray,
    ny_grid: np.ndarray,
    y_grid: np.ndarray,
    ao_grid: np.ndarray,
    tip_y: float,
    valid: np.ndarray | None = None,
    *,
    ny_thresh: float = -0.3,
    dark_ratio: float = 0.55,
    ao_open: float = 0.75,
    inpaint_sigma: float | None = None,
    mask_sigma: float | None = None,
) -> np.ndarray:
    """Burun tabanında geometriyle çakışmayan fotoğraf kaynaklı koyu delik lekelerini temizler (saf NumPy/OpenCV).

    Alttan fotoğraftaki koyu burun delikleri FLAME geometrik delikleriyle birebir örtüşmediğinde,
    açık yüzeydeki (yüksek AO) koyu lekeler yerel burun tabanı ten rengiyle (koyu olmayan texel'lerden
    normalize Gauss bulanıklığı) doldurulur; düşük AO'lu (gerçek geometrik delik içi) texel'ler korunur.
    Tüm geçişler yumuşak maskelerle yapılır (sert kenar oluşmaz).
    """
    tex_f = np.asarray(tex, dtype=np.float32)
    if tex_f.ndim != 3 or tex_f.shape[2] != 3:
        raise ValueError(f"tex (H, W, 3) boyutunda olmalıdır, gelen: {tex_f.shape}")
    H, W = tex_f.shape[:2]
    nm = np.clip(np.asarray(nose_mask, dtype=np.float32), 0.0, 1.0)
    ny = np.asarray(ny_grid, dtype=np.float32)
    yg = np.asarray(y_grid, dtype=np.float32)
    ao = np.asarray(ao_grid, dtype=np.float32)

    # Burun tabanı yumuşak maskesi: burun maskesi içinde, aşağı bakan normal (n_y < -0.3) ve burun ucu altı
    down_w = _smoothstep((ny_thresh + 0.10 - ny) / 0.10)
    below_w = _smoothstep((float(tip_y) - yg) / 0.003)
    base_mask = nm * down_w * below_w
    if valid is not None:
        base_mask = base_mask * np.asarray(valid, dtype=np.float32)
    if float(base_mask.max()) < 1e-4:
        return tex_f.copy()

    # Açık yüzey yumuşak maskesi: ao >= ao_open (~0.75) → 1, delik içi (ao <= ao_open - 0.08) → 0
    open_w = _smoothstep((ao - (ao_open - 0.08)) / 0.08)

    # Algısal parlaklık (Rec.709) ve burun tabanının yerel medyan ten parlaklığı
    lum = 0.2126 * tex_f[..., 0] + 0.7152 * tex_f[..., 1] + 0.0722 * tex_f[..., 2]
    ref_sel = (base_mask > 0.5) & (open_w > 0.5) & (lum > 1e-3)
    if int(ref_sel.sum()) < 16:
        ref_sel = (base_mask > 0.25) & (lum > 1e-3)
    if int(ref_sel.sum()) < 8:
        return tex_f.copy()
    med_lum = float(np.median(lum[ref_sel]))
    if med_lum < 1e-3:
        return tex_f.copy()

    # Fotoğraf kaynaklı koyu texel tespiti (yumuşak eşik: ~dark_ratio * med_lum etrafında geçiş)
    dark_hi = (dark_ratio + 0.08) * med_lum
    dark_lo = (dark_ratio - 0.07) * med_lum
    dark_w = _smoothstep((dark_hi - lum) / max(dark_hi - dark_lo, 1e-5))
    raw_hit = base_mask * open_w * dark_w
    if float(raw_hit.max()) < 1e-4:
        return tex_f.copy()

    # Çözünürlüğe uyarlı varsayılan bulanıklık yarıçapları
    m_sig = float(mask_sigma) if mask_sigma is not None else max(1.5, min(4.0, 0.002 * max(H, W)))
    i_sig = float(inpaint_sigma) if inpaint_sigma is not None else max(4.0, 0.012 * max(H, W))

    # Hız için yalnız burun tabanını kapsayan genişletilmiş kutuda çalış (sonuç tam ızgara ile özdeş)
    ys, xs = np.nonzero(base_mask > 1e-3)
    pad = max(8, int(math.ceil(4.0 * max(i_sig * 2.5, m_sig))))
    r0, r1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
    c0, c1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)

    tex_c = tex_f[r0:r1, c0:c1]
    base_c = base_mask[r0:r1, c0:c1]
    open_c = open_w[r0:r1, c0:c1]
    dark_c = dark_w[r0:r1, c0:c1]

    # Yalnız açık yüzeydeki koyu lekelerin kenar yarı gölgesini (penumbra) yumuşakça genişlet;
    # düşük AO'lu geometrik delik içinden komşu açık deriye taşma olmaz.
    dil_r = max(1, int(round(m_sig)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
    dark_open = dark_c * open_c * base_c
    dark_soft = cv2.GaussianBlur(cv2.dilate(dark_open, ker), (0, 0), m_sig)
    alpha = np.clip(base_c * open_c * dark_soft, 0.0, 1.0)
    if float(alpha.max()) < 1e-4:
        return tex_f.copy()

    # Dolgu kaynağı: koyu lekeler ve hemen çevrelerindeki yarı gölge hariç, açık burun tabanı ten texel'leri
    dark_excl = np.clip(cv2.GaussianBlur(cv2.dilate(dark_c, ker), (0, 0), m_sig) * 1.5, 0.0, 1.0)
    src_w = base_c * open_c * (1.0 - np.maximum(dark_c, dark_excl))
    if float(src_w.max()) < 1e-4:
        src_w = base_c * open_c * (1.0 - dark_c)
    if float(src_w.max()) < 1e-4:
        return tex_f.copy()

    src_good = src_w > 0.3 * float(src_w.max())
    med_col = np.median(tex_c[src_good], axis=0).astype(np.float32)

    # İki ölçekli normalize Gauss bulanıklığı ile yerel ten rengi inpaint (büyük lekelerde siyahlaşma olmaz)
    num1 = cv2.GaussianBlur(tex_c * src_w[..., None], (0, 0), i_sig)
    den1 = cv2.GaussianBlur(src_w, (0, 0), i_sig)
    num2 = cv2.GaussianBlur(tex_c * src_w[..., None], (0, 0), i_sig * 2.5)
    den2 = cv2.GaussianBlur(src_w, (0, 0), i_sig * 2.5)
    fill_wide = (num2 + 1e-5 * med_col[None, None, :]) / (den2 + 1e-5)[..., None]
    fill_loc = num1 / np.maximum(den1, 1e-6)[..., None]
    w_loc = _smoothstep(den1 / 0.05)[..., None]
    fill = w_loc * fill_loc + (1.0 - w_loc) * fill_wide

    out = tex_f.copy()
    out[r0:r1, c0:c1] = np.clip(tex_c * (1.0 - alpha[..., None]) + fill * alpha[..., None], 0.0, 1.0)
    return out


def shade_nostril_cavity(
    tex: np.ndarray,
    cavity_w: np.ndarray,
    skin_ref: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    blur_sigma: float | None = None,
) -> np.ndarray:
    """Derinleştirilmiş burun deliği boşluğunu gerçekçi, sıcak kırmızımsı-kahve gölgeyle boyar (saf NumPy/OpenCV).

    Dış kenar (rim, cavity_w≈0) ten renginde kalır; kenarın hemen içindeki vestibül pembe/sıcak gölgeli ten tonunu
    korur; en derin merkez ise kapkara olmadan yerel ten parlaklığının ≈0.25–0.35'i düzeyinde sıcak kırmızımsı-kahveye
    yumuşakça geçer.
    """
    tex_f = np.asarray(tex, dtype=np.float32)
    if tex_f.ndim != 3 or tex_f.shape[2] != 3:
        raise ValueError(f"tex (H, W, 3) boyutunda olmalıdır, gelen: {tex_f.shape}")
    H, W = tex_f.shape[:2]
    cw = np.clip(np.asarray(cavity_w, dtype=np.float32), 0.0, 1.0)
    if float(cw.max()) <= 1e-4:
        return tex_f.copy()
    skin = np.clip(np.asarray(skin_ref, dtype=np.float32).reshape(3), 0.10, 0.98)

    sig = float(blur_sigma) if blur_sigma is not None else max(1.5, min(2.5, max(H, W) / 1024.0))
    ng = cv2.GaussianBlur(cw, (0, 0), sig) if sig > 0.0 else cw

    # Kenar (ng <= 0.08) tamamen ten kalır; vestibül (0.08..0.50) pembe/sıcak ten; en derin merkez (0.30..0.80) koyu gölge
    vest_m = _smoothstep((ng - 0.08) / 0.42)
    deep_m = _smoothstep((ng - 0.30) / 0.50)

    # Yerel ten tonuna uyarlı sıcak kırmızımsı vestibül ve derin gölge renkleri (en derinde ≈0.25–0.35 parlaklık)
    vest_col = np.clip(skin * np.array([0.75, 0.55, 0.49], np.float32), 0.06, 0.95)
    deep_col = np.clip(skin * np.array([0.38, 0.23, 0.19], np.float32), 0.04, 0.85)
    cav_col = vest_col[None, None, :] * (1.0 - deep_m[..., None]) + deep_col[None, None, :] * deep_m[..., None]

    alpha = (0.92 * vest_m)[..., None]
    if valid is not None:
        alpha = alpha * np.asarray(valid, dtype=np.float32)[..., None]
    return np.clip(tex_f * (1.0 - alpha) + cav_col * alpha, 0.0, 1.0)


def winner_take_all_weights(
    weights: np.ndarray,
    region_mask: np.ndarray,
    scores: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    *,
    transition_px: float = 3.0,
    min_weight: float = 1e-6,
) -> np.ndarray:
    """Belirli bölgede (ör. kulaklar) tek en iyi görünümü (winner-take-all) yumuşak sınır geçişiyle seçer (saf NumPy/OpenCV).

    Parametreler:
        weights: (K, H, W) float32 — görünümlerin mevcut ağırlıkları (görünürlük + segmentasyon ten kuralı dahil).
        region_mask: (H, W) bool/float32 — WTA uygulanacak bölge maskesi (ör. sol/sağ kulak).
        scores: (K, H, W) float32 | None — kazananı seçme ölçütü (ör. yüzey normali · kamera cos değeri;
            profil görünümleri tercih edilir). Verilmezse ``weights`` kullanılır.
        valid: (H, W) bool | None — geçerli UV ada maskesi (UV dikiş kenarından bölge ağırlığı sızmasın).
        transition_px: Görünüm sınırları boyunca yumuşak geçiş genişliği (texel, varsayılan 3.0).
        min_weight: Görünümün aday sayılması için en düşük ağırlık eşiği (seg/görünmez pikseller dışlanır).

    Dönüş:
        (K, H, W) float32 — bölge dışında özgün ağırlıklar, bölge içinde tek en iyi görünüm baskın ağırlıklar.
    """
    W_in = np.asarray(weights, dtype=np.float32)
    if W_in.ndim != 3:
        raise ValueError(f"weights (K, H, W) boyutunda olmalıdır, gelen: {W_in.shape}")
    K, H, W = W_in.shape
    reg = np.clip(np.asarray(region_mask, dtype=np.float32), 0.0, 1.0)
    if reg.shape != (H, W):
        raise ValueError(f"region_mask ({H}, {W}) boyutunda olmalıdır, gelen: {reg.shape}")
    if scores is not None:
        S_in = np.asarray(scores, dtype=np.float32)
        if S_in.shape != W_in.shape:
            raise ValueError(f"scores {W_in.shape} boyutunda olmalıdır, gelen: {S_in.shape}")
    else:
        S_in = W_in
    if K <= 1 or float(reg.max()) <= 1e-6:
        return W_in.copy()

    # ~3 texel tam geçiş için Gauss sigması = transition_px / 2 (15%–85% geçişi ≈ 3.1 texel)
    sig = max(0.0, float(transition_px) * 0.5)
    ys, xs = np.nonzero(reg > 1e-4)
    if len(ys) == 0:
        return W_in.copy()
    pad = max(8, int(math.ceil(4.5 * sig))) if sig > 0.0 else 1
    r0, r1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
    c0, c1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)

    wc = W_in[:, r0:r1, c0:c1]
    sc = S_in[:, r0:r1, c0:c1]
    rc = reg[r0:r1, c0:c1]

    # Yalnız geçerli (görünür + segmentasyonda ten) görünümler kazanabilir
    elig = wc > float(min_weight)
    any_elig = elig.any(axis=0)
    if not any_elig.any():
        return W_in.copy()

    eff_score = np.where(elig, sc, -np.inf)
    best = np.argmax(eff_score, axis=0)
    onehot = np.zeros_like(wc)
    for k in range(K):
        onehot[k] = ((best == k) & any_elig).astype(np.float32)

    if sig > 0.0:
        soft = np.zeros_like(onehot)
        for k in range(K):
            if onehot[k].any() and elig[k].any():
                # Görünüm sınırında yumuşak geçiş; geçersiz/seg-dışı piksellere asla taşmaz
                soft[k] = cv2.GaussianBlur(onehot[k], (0, 0), sig) * elig[k]
        # Uzak kuyrukları tam sıfırla: iki-bant harmanlamada kaybeden görünümün maskesi tam 0 kalır
        soft = np.where(soft < 1e-3, 0.0, soft)
        soft_sum = soft.sum(axis=0, keepdims=True)
        soft = np.where(soft_sum > 1e-8, soft / np.maximum(soft_sum, 1e-8), onehot)
    else:
        soft = onehot

    # Kazanan görünümün ağırlık ölçeğini koru (sınırda iki görünüm arasında yumuşak interpolasyon)
    w_scale = (wc * soft).sum(axis=0, keepdims=True)
    w_wta = soft * w_scale

    # Bölge (kulak ↔ yanak) sınırında yumuşak geçiş; UV ada kenarında geçersiz piksellerle seyrelmez
    if sig > 0.0:
        if valid is not None:
            vc = np.asarray(valid[r0:r1, c0:c1], dtype=np.float32)
            num_r = cv2.GaussianBlur(rc * vc, (0, 0), sig)
            den_r = cv2.GaussianBlur(vc, (0, 0), sig)
            soft_reg = np.where(vc > 0.5, num_r / np.maximum(den_r, 1e-6), 0.0)
        else:
            soft_reg = cv2.GaussianBlur(rc, (0, 0), sig)
    else:
        soft_reg = rc
    soft_reg = np.clip(soft_reg, 0.0, 1.0)

    out = W_in.copy()
    out[:, r0:r1, c0:c1] = wc * (1.0 - soft_reg[None]) + w_wta * soft_reg[None]
    return out


@dataclass
class TextureResult:
    image: np.ndarray            # (S,S,3) uint8 RGB
    coverage: dict[str, float]   # görünüm → katkı oranı
    seconds: float


def bake_texture(verts: np.ndarray, faces: np.ndarray, uv: UVLayout, views: list, cameras: dict[str, dict],
                 raster: UVRaster | None = None, masks: dict[str, np.ndarray] | None = None,
                 device: torch.device | None = None) -> TextureResult:
    """verts (V,3) kanonik; views: landmarks.View listesi (image RGB); cameras: fit_fast kameraları."""
    _dbg: dict[str, float] = {}
    t0 = time.time()
    dev = device or torch.device("cpu")
    raster = raster or rasterize_uv(uv)
    S = raster.size
    valid = raster.face_id >= 0
    fid = torch.as_tensor(raster.face_id[valid], dtype=torch.long, device=dev)
    bar = torch.as_tensor(raster.bary[valid], dtype=torch.float32, device=dev)
    V = torch.as_tensor(verts, dtype=torch.float32, device=dev)
    Fm = torch.as_tensor(faces, dtype=torch.long, device=dev)
    VN = _vertex_normals(V, Fm)
    tri = Fm[fid]                                                   # (T,3)
    P = (V[tri] * bar[..., None]).sum(1)                            # (T,3) texel konumu
    N = torch.nn.functional.normalize((VN[tri] * bar[..., None]).sum(1), dim=-1)
    T = P.shape[0]

    # Fotoğraf modu (alttan fotoğraftan seçilmiş delik ağzı): delik içi texel'leri doğrudan alttan fotoğraftan alınır
    nostril_photo = bool(masks and masks.get("_nostril_photo") and masks.get("_nostril_w") is not None)
    cav_tex = None
    if nostril_photo:
        nw_v = torch.as_tensor(np.asarray(masks["_nostril_w"], np.float32), device=dev)
        cav_tex = (nw_v[tri] * bar).sum(1) > 0.02                    # deliğin vestibül + iç kısmı (kenar hariç)
        _dbg["nostril_photo_texels"] = float(cav_tex.sum())

    # Boyun + çene altı: göz hizasındaki fotoğraflar buraları çok yatık görür; gölge ve sakal sınırı yüzeye gerilerek
    # dikey çizgiler / "çift çene" yapar. Bu texel'lerde yalnız yüzeye neredeyse dik bakan görünümler (alttan foto,
    # ön) kullanılır; gerisi yumuşak dolgudan gelir ve en sonda bölge yumuşatılır.
    strict = torch.zeros(T, dtype=torch.bool, device=dev)
    if masks:
        nv = len(verts)
        sel = np.zeros(nv, bool)
        for k in ("neck", "boundary"):
            if k in masks:
                sel[masks[k]] = True
        if "lips" in masks and len(masks["lips"]):
            lip_y = float(verts[masks["lips"], 1].min())
            vn_np = VN.cpu().numpy()
            sel |= (vn_np[:, 1] < -0.35) & (verts[:, 1] < lip_y - 0.01)   # çene altı (aşağı bakan yüzey)
        face_strict = torch.as_tensor(sel[np.asarray(faces)].sum(1) >= 2, device=dev)
        strict = face_strict[fid]
    eye_lock = torch.zeros(T, dtype=torch.bool, device=dev)
    eye_soft: torch.Tensor | None = None           # TEX_EYE_SOFT: göz kuralının kademeli gücü (texel başına 0..1)
    if masks:
        esel = np.zeros(len(verts), bool)
        for k in ("left_eye_region", "right_eye_region", "left_eyeball", "right_eyeball"):
            if k in masks:
                esel[masks[k]] = True
        eye_lock = torch.as_tensor(esel[np.asarray(faces)].sum(1) >= 2, device=dev)[fid]
        if config.TEX_EYE_SOFT and esel.any():
            F_e = np.asarray(faces)
            st = esel.astype(np.float32)
            grown = esel.copy()
            for val in (0.75, 0.45, 0.2):
                g = np.zeros(len(verts), bool)
                g[F_e[grown[F_e].any(1)].ravel()] = True
                st[g & ~grown] = val
                grown |= g
            eye_soft = torch.as_tensor(st[F_e].mean(1), dtype=torch.float32, device=dev)[fid]
    # Göz küresi: kapakların ARKASINDA durur. Fotoğrafta yalnız açık göz aralığından görünür; aralık dışına düşen
    # izdüşüm kirpik/kapak derisini küreye boyar → yandan bakınca "çift kirpik / çift kontur". Bu texel'lere yalnız
    # göz konturu (MediaPipe) içindeki pikseller katılır; kalanı küre üzerinde göz akı/iris renginden dolar.
    ball = torch.zeros(T, dtype=torch.bool, device=dev)
    if masks:
        bsel = np.zeros(len(verts), bool)
        for k in ("left_eyeball", "right_eyeball"):
            if k in masks:
                bsel[masks[k]] = True
        ball = torch.as_tensor(bsel[np.asarray(faces)].sum(1) >= 2, device=dev)[fid]
    # Kulaklar: FLAME kulağı gerçek kulakla birebir örtüşmez ve ön/45° fotoğraflar kulağı çok yatık görür → kulak
    # arkasındaki saç/arka plan kulağa boyanıp "kayma" yapıyordu. Kulağa yalnız ona dik bakan görünümler ve yalnız
    # segmentasyonda ten olan pikseller katılır. Her kulak tarafı (sol/sağ) ayrı izlenir.
    ear = torch.zeros(T, dtype=torch.bool, device=dev)
    ear_sides: dict[str, torch.Tensor] = {}
    if masks:
        F_np0 = np.asarray(faces)
        asel = np.zeros(len(verts), bool)
        for k in ("left_ear", "right_ear"):
            if k in masks and len(masks[k]):
                s_v = np.zeros(len(verts), bool)
                s_v[np.asarray(masks[k])] = True
                asel |= s_v
                ear_sides[k] = torch.as_tensor(s_v[F_np0].sum(1) >= 2, device=dev)[fid]
        ear = torch.as_tensor(asel[F_np0].sum(1) >= 2, device=dev)[fid]
    # Saçlı kafada kulak çevresindeki (üst/arka) kafa derisi halkası: gerçek kulak 3B kulaktan birkaç mm taşınca
    # kafa derisine pembe kulak yaması / çift kulak boyamasını engellemek için kullanılır (kel kafayı etkilemez).
    scalp_pure = torch.zeros(T, dtype=torch.bool, device=dev)
    scalp_halo = torch.zeros(T, dtype=torch.bool, device=dev)
    if masks and "scalp" in masks and len(masks["scalp"]) and ear_sides:
        F_np0 = np.asarray(faces)
        v_np0 = np.asarray(verts, np.float32)
        sc_v = np.zeros(len(verts), bool)
        sc_v[np.asarray(masks["scalp"])] = True
        for pk in ("left_ear", "right_ear", "face", "forehead", "neck", "lips", "nose"):
            if pk in masks and len(masks[pk]):
                sc_v[np.asarray(masks[pk])] = False
        if sc_v.any():
            scalp_pure = torch.as_tensor(sc_v[F_np0].sum(1) >= 2, device=dev)[fid]
            halo_v = np.zeros(len(verts), bool)
            sc_idx = np.nonzero(sc_v)[0]
            sc_pts = v_np0[sc_idx]
            for ek in ("left_ear", "right_ear"):
                if ek not in masks or not len(masks[ek]):
                    continue
                ep = v_np0[np.asarray(masks[ek])]
                y_lobe_e = float(ep[:, 1].min())
                z_mid_e = float(ep[:, 2].mean())
                cand = (sc_pts[:, 1] >= y_lobe_e + 0.003) & (sc_pts[:, 2] <= z_mid_e + 0.015)
                if np.any(cand):
                    c_pts = sc_pts[cand]
                    d2 = ((c_pts[:, None, :] - ep[None, :, :]) ** 2).sum(-1).min(axis=1)
                    halo_v[sc_idx[cand][d2 <= 0.030 ** 2]] = True
            if halo_v.any():
                scalp_halo = torch.as_tensor(halo_v[F_np0].sum(1) >= 2, device=dev)[fid]
    lip_lock = torch.zeros(T, dtype=torch.bool, device=dev)
    if masks and "lips" in masks:
        lsel = np.zeros(len(verts), bool)
        lsel[masks["lips"]] = True
        lip_lock = torch.as_tensor(lsel[np.asarray(faces)].sum(1) >= 2, device=dev)[fid]

    # Alttan fotoğraf yalnız yüzün alt kısmına (burun altı, dudak, çene, boyun) katkı verir: kaş altını ve göz
    # kapaklarını tavan ışığıyla çok yatık gördüğü için göz bölgesine turuncu şerit taşıyordu.
    low_gate = None
    tip_y = None
    if masks and "nose" in masks and len(masks["nose"]):
        v_np = np.asarray(verts)
        nidx = np.asarray(masks["nose"])
        tip_y = float(v_np[nidx[np.argmax(v_np[nidx, 2])], 1])
        y_cut = tip_y + 0.006
        low_gate = ((y_cut - P[:, 1]) / 0.01).clamp(0, 1)
        low_gate = low_gate * low_gate * (3 - 2 * low_gate)

    colors, weights, cos_scores, slots = [], [], [], []
    has_front = any(getattr(v, "slot", "") == "front" for v in views)
    for view in views:
        cam = cameras.get(view.slot)
        if cam is None:
            continue
        H, W = view.image.shape[:2]
        src = getattr(view, "image_hi", None)
        if src is None:
            src = view.image
        sc = src.shape[1] / W                                           # örnekleme görüntüsü / fitting görüntüsü
        img = torch.as_tensor(np.ascontiguousarray(src), dtype=torch.float32, device=dev).permute(2, 0, 1) / 255.0
        R = torch.as_tensor(cam["R"], dtype=torch.float32, device=dev)
        t = torch.as_tensor(cam["t"], dtype=torch.float32, device=dev)
        Xc = P @ R.T + t
        z = Xc[:, 2].clamp(min=1e-3)
        u = cam["f"] * Xc[:, 0] / z + cam["cx"]
        v = cam["f"] * Xc[:, 1] / z + cam["cy"]
        n_cam = N @ R.T
        to_cam = -Xc / Xc.norm(dim=-1, keepdim=True)
        cos = (n_cam * to_cam).sum(-1)                              # n · (texel'den kameraya yön)
        inside = (u >= 1) & (u <= W - 2) & (v >= 1) & (v <= H - 2) & (cos > 0.05)
        rd = _raster_depth(V, Fm, R, t, cam, H, W)
        if rd is not None:
            # Kesin görünürlük: üçgen rasterizasyonuyla gerçek derinlik (burun sırtı göz köşesini örtüyorsa yakalar)
            zmap, cover = rd
            pr = v.round().long().clamp(0, H - 1)
            pc = u.round().long().clamp(0, W - 1)
            vis = inside & cover[pr, pc] & (z <= zmap[pr, pc] + 0.0015)
            # Derinlik kenarı yakınında (burun kanadı yanağı örterken, kulak arkası, çene hattı) görünürlük sert kesilir
            # ve doku piksel piksel tırtıklı dikiş bırakır → kenara yaklaştıkça ağırlığı yumuşakça sıfıra indir.
            try:
                zc = torch.where(cover, zmap, torch.full_like(zmap, 10.0)).float().cpu().numpy()
                gx = np.abs(cv2.Sobel(zc, cv2.CV_32F, 1, 0, ksize=3))
                gy = np.abs(cv2.Sobel(zc, cv2.CV_32F, 0, 1, ksize=3))
                edge_m = ((gx + gy) > 0.012).astype(np.uint8)          # ~3 mm/px derinlik sıçraması
                if edge_m.any():
                    dist = cv2.distanceTransform(1 - edge_m, cv2.DIST_L2, 3)
                    rad = max(3.0, 0.006 * max(H, W))
                    soft = np.clip(dist / rad, 0, 1)
                    soft = soft * soft * (3 - 2 * soft)
                    depth_soft = torch.as_tensor(soft, device=dev)[pr, pc]
                else:
                    depth_soft = None
            except Exception:
                depth_soft = None
        else:
            # Yedek: nokta z-buffer (yarı çözünürlük) — GPU/nvdiffrast yoksa
            zs = 0.5  # z-buffer çözünürlük oranı (örnekleme oranı `sc` ile KARIŞTIRMA)
            ui = (u * zs).long().clamp(0, int(W * zs) - 1)
            vi = (v * zs).long().clamp(0, int(H * zs) - 1)
            pix = vi * int(W * zs) + ui
            zbuf = torch.full((int(W * zs) * int(H * zs),), 1e9, device=dev)
            zbuf.scatter_reduce_(0, pix[inside], z[inside], reduce="amin")
            zb = zbuf.view(1, 1, int(H * zs), int(W * zs))
            zb = -torch.nn.functional.max_pool2d(-zb, 3, stride=1, padding=1)
            vis = inside & (z <= zb.view(-1)[pix] + 0.0025)
            depth_soft = None
        # Görüntü kenarına yaklaşınca ağırlık azalsın
        edge = torch.minimum(torch.minimum(u, W - 1 - u), torch.minimum(v, H - 1 - v)).clamp(min=0) / (0.06 * max(W, H))
        w = cos.clamp(min=0) ** 3 * edge.clamp(max=1.0) * vis.float() * float(getattr(view, "weight", 1.0))
        if depth_soft is not None:
            w = w * depth_soft
        if view.slot == "bottom" and low_gate is not None:
            w = w * low_gate
        if cav_tex is not None:
            # Delik içini en iyi alttan fotoğraf görür; diğer açılar deliğe çok yatık bakıp ten rengi sürüyordu
            w = torch.where(cav_tex, w * (4.0 if view.slot == "bottom" else 0.1), w)
        # Dudaklar: alttan fotoğraf dudak arasını çok yatık görüp parlak çizgi taşıyordu → dudaklara katılmaz;
        # diğer görünümlerden de yalnız dudağa dik bakanlar
        if lip_lock.any():
            if view.slot == "bottom":
                w = torch.where(lip_lock, torch.zeros_like(w), w)
            else:
                k_l = ((cos - 0.45) / 0.2).clamp(0, 1)
                w = torch.where(lip_lock, w * k_l * k_l * (3 - 2 * k_l), w)
        # Çok yatık örnekler hiç harmanlanmasın; göz bölgesine yalnız neredeyse dik bakan görünümler katılsın
        w = w * ((cos - 0.15) / 0.1).clamp(0, 1)
        if eye_lock.any():
            k_e = ((cos - 0.55) / 0.2).clamp(0, 1)
            if eye_soft is not None:
                # Kademeli: maske içinde tam, sınırdan dışarı ~3 halkada azalarak (ani görünüm değişimi olmasın)
                w = w * (1.0 - eye_soft + eye_soft * (k_e * k_e * (3 - 2 * k_e)))
            else:
                w = torch.where(eye_lock, w * k_e * k_e * (3 - 2 * k_e), w)
            # Kötü oturan ek fotoğraf / video karesi (hizası > TEX_EYE_MAX_ERR_PX) göz bölgesine hiç katılmaz:
            # birkaç px kayık kaş/kirpik ön fotoğrafınkinin üstüne binip çift kaş ve grileşmiş göz yapıyordu.
            err = getattr(view, "align_err", None)
            if (has_front and err is not None and err > config.TEX_EYE_MAX_ERR_PX
                    and view.slot not in ("front", "right45", "left45")):
                w = torch.where(eye_lock, torch.zeros_like(w), w)
        if strict.any():
            k_s = ((cos - 0.45) / 0.25).clamp(0, 1)
            w = torch.where(strict, w * k_s * k_s * (3 - 2 * k_s), w)
        if ball.any():
            w = torch.where(ball, w * _eye_opening_weight(view, u, v, H, W, dev), w)
        seg = getattr(view, "seg", None)
        if ear.any():
            # Kulak kepçesi dış kenarı (helix) profilde bile cos≈0.35–0.55'e eğilir; 3×3 erozyon kenarı yemeden saçı eler
            k_a = ((cos - 0.35) / 0.25).clamp(0, 1)
            w = torch.where(ear, w * k_a * k_a * (3 - 2 * k_a), w)
            if seg is not None:
                skin = cv2.erode(np.isin(seg, (2, 3)).astype(np.uint8), np.ones((3, 3), np.uint8))
                sk = torch.as_tensor(skin, device=dev)[v.round().long().clamp(0, H - 1), u.round().long().clamp(0, W - 1)]
                w = torch.where(ear, w * sk.float(), w)
        if seg is not None:
            # Arka planı (duvar) dokuya sızdırma: kişi maskesini 3 px daralt, dışında kalan örnekleri at
            # Kıyafet (4) de kafaya ait değil: ceket yakası ense/kulak arkasına lacivert leke olarak boyanıyordu
            person = cv2.erode(((seg != 0) & (seg != 4)).astype(np.uint8), np.ones((7, 7), np.uint8))
            pm = torch.as_tensor(person, device=dev)
            w = w * pm[v.round().long().clamp(0, H - 1), u.round().long().clamp(0, W - 1)].float()
            # Saçlı kafada kulak çevresindeki (üst/arka) kafa derisine gerçek kulak teninin (pembe yama / çift kulak)
            # boyanmasını engelle; kel kafada (saç oranı < %40) devreye girmez.
            if scalp_halo.any() and scalp_pure.any():
                vis_sc = vis & scalp_pure
                if int(vis_sc.sum()) >= 100:
                    seg_t = torch.as_tensor(seg, device=dev)
                    sv = seg_t[v[vis_sc].round().long().clamp(0, H - 1), u[vis_sc].round().long().clamp(0, W - 1)]
                    if float((sv == 1).float().mean()) >= 0.40:
                        not_skin = 1 - cv2.dilate(np.isin(seg, (2, 3)).astype(np.uint8), np.ones((3, 3), np.uint8))
                        ns = torch.as_tensor(not_skin, device=dev)[
                            v.round().long().clamp(0, H - 1), u.round().long().clamp(0, W - 1)
                        ]
                        w = torch.where(scalp_halo, w * ns.float(), w)
            # Boyun / çene altı: kazak ve saç pikselleri boyun kenarına siyah sivri çizgi olarak taşıyordu → yalnız ten
            if strict.any():
                skin_n = cv2.erode(np.isin(seg, (2, 3)).astype(np.uint8), np.ones((5, 5), np.uint8))
                sn = torch.as_tensor(skin_n, device=dev)[v.round().long().clamp(0, H - 1), u.round().long().clamp(0, W - 1)]
                w = torch.where(strict, w * sn.float(), w)
        col = _sample(img, torch.stack([(u + 0.5) * sc - 0.5, (v + 0.5) * sc - 0.5], -1))
        colors.append(col)
        weights.append(w)
        cos_scores.append(cos.clamp(min=0))
        slots.append(view.slot)

    if not colors:
        raise ValueError("Doku için kamera/görünüm yok")
    C = torch.stack(colors)                                         # (K,T,3)
    Wt = torch.stack(weights)                                       # (K,T)

    # Pozlama eşleme: her görünümü ön (yoksa ilk) görünüme göre ölçekle, ikisinin de iyi gördüğü texel'lerde
    ref = slots.index("front") if "front" in slots else 0
    leveled = False
    if LEVELING:
        try:
            # Global afin renk eşitleme (c' = g·c + b, tüm görünüm çiftleri birlikte, aykırılara dayanıklı)
            from .leveling import level_views
            C = level_views(C, Wt, ref=ref)
            leveled = True
        except Exception as e:  # eşitleme başarısızsa eski çarpımsal kazanca dön
            print("RENK EŞİTLEME HATASI:", repr(e))
    for k in range(len(slots)):
        if leveled or k == ref:
            continue
        both = (Wt[k] > 0.15) & (Wt[ref] > 0.15)
        if both.sum() > 200:
            gain = (C[ref][both].mean(0) + 1e-3) / (C[k][both].mean(0) + 1e-3)
            C[k] = (C[k] * gain.clamp(0.7, 1.4)).clamp(0, 1)

    # Kirpik hayaleti: burun sırtı / iç göz pınarı bölgesini en iyi gören yan fotoğraf kayık oturunca kendi kirpiğini
    # buraya basıyordu (referans o fotoğraf olduğundan tutarlılık kontrolü yakalayamıyordu). Bu bölgede fotoğraflar
    # belirgin anlaşmıyorsa (biri koyu, öbürü açık ten) koyu olanın payı düşer; gerçek koyu öğeler her fotoğrafta koyu
    # olduğundan etkilenmez.
    if masks and "nose" in masks and len(masks["nose"]) and len(slots) > 1:
        try:
            F_np = np.asarray(faces)
            vv = np.asarray(verts)
            nidx = np.asarray(masks["nose"])
            tip_y = float(vv[nidx[np.argmax(vv[nidx, 2])], 1])
            zone = np.zeros(len(vv), bool)
            zone[nidx[vv[nidx, 1] > tip_y + 0.008]] = True
            for _ in range(3):
                touch = zone[F_np].any(1)
                zone[F_np[touch].ravel()] = True
            for k in ("left_eyeball", "right_eyeball"):
                if k in masks:
                    zone[np.asarray(masks[k])] = False
            zt = torch.as_tensor(zone[F_np].sum(1) >= 2, device=dev)[fid]           # (T,)
            if bool(zt.any()):
                Lk = (C * torch.tensor([0.299, 0.587, 0.114], device=dev)).sum(-1)   # (K,T)
                wmax = Wt.max(0).values
                # Burun yan duvarında ön fotoğrafın ağırlığı yan fotoğraftan küçük olabilir (cos^3);
                # %8 eşiği temiz ten gören ön görünümün referansa katılmasını sağlar.
                ref_elig = (Wt >= 0.08 * wmax[None]) & (Wt > 1e-4)
                Lmax = torch.where(ref_elig, Lk, torch.full_like(Lk, -1.0)).max(0).values
                # Kirpik merkezi ve gri kenar yarı gölgesi (penumbra) için yumuşak zayıflatma
                diff = Lmax[None] - Lk
                t_g = ((diff - 0.07) / 0.06).clamp(0.0, 1.0)
                att = 1.0 - 0.98 * (t_g * t_g * (3.0 - 2.0 * t_g))
                rel_dark = (Wt > 0) & (Lmax[None] > 0) & (Lk < 0.85 * Lmax[None]) & zt[None]
                Wt = torch.where(rel_dark, Wt * att, Wt)
        except Exception as e:
            print("KİRPİK HAYALETİ FİLTRE HATASI:", repr(e))
    # Burun kanadı–yanak birleşimi: 3B kanat gerçeğinden birkaç mm dar/kayık olunca 45° ve ek fotoğraflarda kanadın
    # yanındaki yanak texel'leri fotoğrafta kanadın kenarına düşer → kanat kenarı yanağa "ikinci çizgi/basamak" olarak
    # basılıyordu. Bu bantta ön fotoğraf iyi görüyorsa (ağırlığı en iyinin ≥%25'i) yan görünümlerin payı düşer;
    # ön fotoğrafın göremediği yerler (burun deliği altı) etkilenmez.
    if ALAR_FRONT and masks and "nose" in masks and len(masks["nose"]) and "front" in slots and len(slots) > 1:
        try:
            F_np = np.asarray(faces)
            vv = np.asarray(verts)
            nidx = np.asarray(masks["nose"])
            tip_y = float(vv[nidx[np.argmax(vv[nidx, 2])], 1])
            low = np.zeros(len(vv), bool)
            low[nidx[vv[nidx, 1] < tip_y + 0.012]] = True          # alt burun: kanatlar + uç + kolumella
            # Köşe başına bant gücü: alt burun ve ilk 2 halka tam, 3–5. halkalarda yumuşakça azalır (dikiş olmasın)
            strength = low.astype(np.float32)
            band = low.copy()
            for ring, val in enumerate((1.0, 1.0, 0.7, 0.4, 0.15)):
                grow = np.zeros(len(vv), bool)
                grow[F_np[band[F_np].any(1)].ravel()] = True
                new_v = grow & ~band
                strength[new_v] = val
                band |= grow
            for k in ("lips", "left_eyeball", "right_eyeball"):
                if k in masks and len(masks[k]):
                    strength[np.asarray(masks[k])] = 0.0
            fs = torch.as_tensor(strength[F_np].mean(1), dtype=Wt.dtype, device=dev)[fid]   # (T,)
            if bool((fs > 0).any()):
                kf = slots.index("front")
                wmax = Wt.max(0).values
                front_ok = (fs > 0) & (Wt[kf] >= 0.25 * wmax) & (Wt[kf] > 1e-4)
                damp = 1.0 - 0.92 * fs
                for k_i in range(len(slots)):
                    if k_i != kf:
                        Wt[k_i] = torch.where(front_ok, Wt[k_i] * damp, Wt[k_i])
        except Exception as e:
            print("BURUN KANADI ÖN TERCİH HATASI:", repr(e))
    coverage = {s: float((Wt[k] > 0).float().mean()) for k, s in enumerate(slots)}
    vi_idx = np.argwhere(valid)
    if config.UV_ALIGN and len(slots) > 1:
        # Görünümleri UV'de optik akışla birbirine hizala: landmark hatası (2–5 px) yüzünden kaş/kirpik/sakal kenarı
        # farklı fotoğraflardan farklı yere düşüp "çift kaş" hayaleti yapıyordu
        try:
            from .uv_align import align_views_uv
            r_, c_ = vi_idx[:, 0], vi_idx[:, 1]
            Cn, Wn = C.cpu().numpy(), Wt.cpu().numpy()
            Ck, Wk = [], []
            for k in range(len(slots)):
                g = np.zeros((S, S, 3), np.float32)
                g[r_, c_] = Cn[k]
                wg = np.zeros((S, S), np.float32)
                wg[r_, c_] = Wn[k]
                Ck.append(g)
                Wk.append(wg)
            out_c = align_views_uv(Ck, Wk, ref=ref, valid=valid, log=print)
            C_unaligned = C
            C = torch.as_tensor(np.stack([o[r_, c_] for o in out_c]), dtype=torch.float32, device=dev)
            if not config.UV_ALIGN_EYE and masks and eye_lock.any():
                # Göz kapakları hizalamasız: kapak kıvrımında akış yırtılıp çift kapak çizgisi bırakıyordu.
                # Kaşlar (göz küresi merkezinin ~10 mm üstü ve yukarısı) hizalı kalır; geçiş 3 mm yumuşak.
                lid_w = torch.zeros(T, dtype=torch.float32, device=dev)
                vv_e = np.asarray(verts)
                for kb in ("left_eyeball", "right_eyeball"):
                    if kb in masks and len(masks[kb]):
                        ce = vv_e[np.asarray(masks[kb])].mean(0)
                        near_x = (P[:, 0] - float(ce[0])).abs() < 0.03
                        up_w = ((float(ce[1]) + 0.010 - P[:, 1]) / 0.003).clamp(0, 1)
                        lid_w = torch.maximum(lid_w, near_x.float() * up_w)
                lid_w = lid_w * (eye_lock & ~ball).float()
                C = C * (1 - lid_w[None, :, None]) + C_unaligned * lid_w[None, :, None]
            Wt = torch.as_tensor(np.stack([w[r_, c_] for w in Wk]), dtype=torch.float32, device=dev)
            del Ck, Wk, out_c
        except Exception as e:  # hizalama başarısızsa hizalamasız devam
            print("UV HİZALAMA HATASI:", repr(e))
    # Kulaklar: farklı hiza hatalı birden fazla fotoğrafı harmanlamak veya kulak içinde görünümler arası atlamak
    # çift kulak / bozulma yapıyor → her kulak (sol/sağ) için en yüksek profil+ten kapsamasına sahip TEK en iyi
    # görünümü tüm kulakta önceliklendir, yanak/kulak sınırında ~3 texel yumuşak geçiş uygula.
    if EAR_WTA and ear.any() and len(slots) > 1:
        r_, c_ = vi_idx[:, 0], vi_idx[:, 1]
        cos_stack = torch.stack(cos_scores)                                # (K,T)
        K = len(slots)
        side_list = list(ear_sides.values()) if ear_sides else [ear]
        for side_t in side_list:
            if not bool(side_t.any()):
                continue
            # Bu kulak tarafı için toplam profil×ten kapsamasına göre tek en iyi görünümü seç
            w_side = Wt[:, side_t]                                         # (K, Te)
            c_side = cos_stack[:, side_t]                                  # (K, Te)
            view_q = (w_side * (c_side ** 2)).sum(dim=1)
            k_best = int(torch.argmax(view_q).item())
            if float(view_q[k_best]) > 0.0:
                cov_best = float((w_side[k_best] > 1e-4).float().mean())
                # En iyi görünüm kulağın kayda değer kısmını görüyorsa, çok yatık görünümlerin (ön/alttan/karşı)
                # erozyonla boşalan kulak kenarına arka plan veya kayık doku basmasını önle
                if cov_best >= 0.35:
                    for k_i in range(K):
                        if k_i == k_best:
                            continue
                        mean_cos_i = float(c_side[k_i].mean())
                        if mean_cos_i < 0.55:
                            Wt[k_i, side_t] = 0.0

            ear_grid = np.zeros((S, S), bool)
            ear_grid[r_, c_] = side_t.cpu().numpy()
            ys, xs = np.nonzero(ear_grid)
            if not len(ys):
                continue
            pad = 16
            r0, r1 = max(0, int(ys.min()) - pad), min(S, int(ys.max()) + pad + 1)
            c0, c1 = max(0, int(xs.min()) - pad), min(S, int(xs.max()) + pad + 1)
            box_idx = np.nonzero((r_ >= r0) & (r_ < r1) & (c_ >= c0) & (c_ < c1))[0]
            if not len(box_idx):
                continue
            box_idx_t = torch.as_tensor(box_idx, dtype=torch.long, device=dev)
            rb, cb = r_[box_idx] - r0, c_[box_idx] - c0
            W_box = np.zeros((K, r1 - r0, c1 - c0), np.float32)
            S_box = np.zeros((K, r1 - r0, c1 - c0), np.float32)
            W_box[:, rb, cb] = Wt[:, box_idx_t].cpu().numpy()
            S_box[:, rb, cb] = cos_stack[:, box_idx_t].cpu().numpy()
            # En iyi görünümün geçerli (ten) olduğu her kulak texel'inde yamalı geçiş yerine tutarlı biçimde kazanması
            if float(view_q[k_best]) > 0.0:
                S_box[k_best] = np.where(W_box[k_best] > 1e-6, S_box[k_best] + 2.0, S_box[k_best])
            W_box = winner_take_all_weights(
                W_box,
                ear_grid[r0:r1, c0:c1],
                scores=S_box,
                valid=valid[r0:r1, c0:c1],
                transition_px=3.0,
            )
            Wt[:, box_idx_t] = torch.as_tensor(W_box[:, rb, cb], dtype=Wt.dtype, device=dev)
    if MULTIBAND:
        # İki bantlı harmanlama (Brown & Lowe): düşük frekans (renk/ışık tonu) geniş yumuşak ağırlıklarla → dikiş ve
        # fotoğraflar arası renk sıçraması kaybolur; yüksek frekans (gözenek, kıl) en iyi gören fotoğraftan → netlik.
        blended_grid, seen_grid = _two_band_blend(C, Wt, vi_idx, S, dev)
        tex = blended_grid
        known = seen_grid & valid
    else:
        W2 = Wt ** BLEND_POW
        wsum = W2.sum(0)
        blended = (C * W2[..., None]).sum(0) / wsum.clamp(min=1e-8)[..., None]
        seen = wsum > 1e-6
        tex = np.zeros((S, S, 3), np.float32)
        known = np.zeros((S, S), bool)
        bl = blended.cpu().numpy()
        sn = seen.cpu().numpy()
        tex[vi_idx[sn, 0], vi_idx[sn, 1]] = bl[sn]
        known[vi_idx[sn, 0], vi_idx[sn, 1]] = True

    # Görülmeyen bölgeler (kafa arkası, çene altı): rengi UV haritasında değil MESH üzerinde yay.
    # UV dikişinin iki yanı mesh'te komşu olduğundan sonuç dikişte kesintisiz olur (UV'de inpaint zikzak bırakıyordu).
    unknown_valid = valid & ~known
    if unknown_valid.any():
        tex = _fill_unseen_on_mesh(tex, known, unknown_valid, raster, np.asarray(faces), len(verts))
        # Saçlı bölge (kafa derisi) boşlukları yalnız saçlı bölgenin GÖRÜLEN renklerinden dolsun: profil fotoğrafı
        # yokken kulak arkası çok yatık görülür ve kulağın kırmızımsı teni / yüz teni saça sızıp leke yapıyordu
        if masks and "scalp" in masks and len(masks["scalp"]):
            try:
                F_np = np.asarray(faces)
                sc = np.zeros(len(verts), bool)
                sc[np.asarray(masks["scalp"])] = True
                for k in ("left_ear", "right_ear", "face", "forehead", "neck"):
                    if k in masks:
                        sc[np.asarray(masks[k])] = False
                sc_face = sc[F_np].sum(1) >= 2
                fidc = np.clip(raster.face_id, 0, len(F_np) - 1)
                sc_t = valid & sc_face[fidc]
                # Kulak maskesinin kafa derisine taşan dış halkası da (kulak iç kısmı hariç) yalnız saç/kafa derisi
                # renginden dolsun → kulak çevresinde pembe testere dişi kalmaz
                ring = np.zeros(len(verts), bool)
                for k in ("left_ear", "right_ear"):
                    if k in masks and len(masks[k]):
                        ev_k = np.zeros(len(verts), bool)
                        ev_k[np.asarray(masks[k])] = True
                        ring |= ev_k & ~_ear_inner_verts(ev_k, F_np)
                tgt_t = valid & ((sc | ring)[F_np].sum(1) >= 2)[fidc]
                ks, us = known & sc_t, unknown_valid & tgt_t
                min_ks = max(80, int(500 * (S / 2048.0) ** 2))
                if ks.sum() > min_ks and us.any():
                    tex = _fill_unseen_on_mesh(tex, ks, us, raster, F_np, len(verts))
            except Exception as e:
                print("SAÇ BÖLGESİ DOLGU HATASI:", repr(e))
        # Kulakların görülmeyen (arka/kenar) kısımları yalnız o kulağın kendi görülen ten renginden dolsun:
        # aksi halde genel dolgu komşu koyu saçı kulak kenarına/arkasına sızdırıp kirli koyu sınır yapıyordu.
        if masks:
            F_np = np.asarray(faces)
            min_ke = max(20, int(80 * (S / 2048.0) ** 2))
            for ek in ("left_ear", "right_ear"):
                if ek not in masks or not len(masks[ek]):
                    continue
                try:
                    ev = np.zeros(len(verts), bool)
                    ev[np.asarray(masks[ek])] = True
                    # Yalnız kulağın İÇ kısmı: kulak maskesi kafa derisine taşan bir kenar halkası içerir; saç gördüğü
                    # için boş kalan o halka kulak teniyle dolunca kulak çevresinde pembe "testere dişleri" oluşuyordu.
                    # Kulak dışı bir köşeye değen kulak köşeleri (2 halka) hedef dışı → onları saç/genel dolgu doldurur.
                    ef = _ear_inner_verts(ev, F_np)[F_np].all(1)
                    et = valid & ef[np.clip(raster.face_id, 0, len(F_np) - 1)]
                    ke, ue = known & et, unknown_valid & et
                    if ke.sum() > min_ke and ue.any():
                        tex = _fill_unseen_on_mesh(tex, ke, ue, raster, F_np, len(verts))
                except Exception as e:
                    print("KULAK DOLGU HATASI:", repr(e))
    # Göz küresinin kapak arkasında kalan kısmı: dolgu orayı ten rengine çekiyordu → yandan bakınca göz aralığında
    # "deri renkli küre + ikinci kirpik çizgisi" görünüyordu. O gözün kendi göz akı rengiyle (hafif gölgeli) doldur.
    if masks:
        for k in ("left_eyeball", "right_eyeball"):
            if k not in masks:
                continue
            esel = np.zeros(len(verts), bool)
            esel[masks[k]] = True
            ftex = esel[np.asarray(faces)].sum(1) >= 2
            g = np.zeros((S, S), bool)
            g[valid] = ftex[raster.face_id[valid]]
            seen_e = g & known
            if seen_e.sum() < 30:
                continue
            col = tex[seen_e]
            lum = col.mean(1)
            sclera = np.median(col[lum >= np.percentile(lum, 70)], 0) * 0.85
            hid = (g & ~known).astype(np.float32)
            a = np.clip(cv2.GaussianBlur(hid, (0, 0), 3) * 1.5, 0, 1)
            a = np.maximum(a, hid)[..., None] * g[..., None]
            tex = tex * (1 - a) + sclera[None, None, :] * a
            # Üst kapak gölgesi: gerçek gözde kürenin üst kısmı kapağın/kirpiğin gölgesinde kalır; yoksa göz
            # "yapay açık" görünür → kürenin üst bölgesini yumuşakça %18'e kadar koyulaştır
            ev = np.asarray(verts)[masks[k]]
            c_e, r_e = ev.mean(0), float(np.linalg.norm(ev - ev.mean(0), axis=1).mean())
            if r_e > 1e-4:
                Pg = np.zeros((S, S), np.float32)
                Pg[vi_idx[:, 0], vi_idx[:, 1]] = (P[:, 1].cpu().numpy() - c_e[1]) / r_e
                up = np.clip((Pg - 0.10) / 0.45, 0, 1)
                up = up * up * (3 - 2 * up) * g
                tex = tex * (1 - 0.18 * up[..., None])
    # Burun deliği içi ve kanat–yanak oluğu: fotoğraflar buraları görmez ya da çok yatık görür, dolgu ten rengi
    # bırakıyordu ("deri renkli oyuk"). Ortam kapanmasına göre yalnız DERİN yerleri yerel ten tonuna uyarlı sıcak
    # kırmızımsı-kahveyle yumuşakça gölgele; kenar (rim) ve açık yüzeylere dokunma.
    nose_skin_ref: np.ndarray | None = None
    col_grid: np.ndarray | None = None          # burun direği (iki delik arası) UV maskesi — AO gölgesinden muaf
    nose_ao_grid: np.ndarray | None = None      # burun bölgesi texel AO'su (delik içi boyaması yalnız gerçek çukurda)
    if NOSE_AO and masks and "nose" in masks and len(masks["nose"]):
        try:
            F_np = np.asarray(faces)
            reg = np.zeros(len(verts), bool)
            reg[masks["nose"]] = True
            for _ in range(3):                                   # 3 halka genişlet (kanat dibi, üst dudak, yanak)
                touch = reg[F_np].any(1)
                reg[F_np[touch].ravel()] = True
            ao = vertex_ao(np.asarray(verts), F_np, np.nonzero(reg)[0], device=dev)
            ao_t = (torch.as_tensor(ao, device=dev)[tri] * bar).sum(1).cpu().numpy()
            aog = np.ones((S, S), np.float32)
            aog[vi_idx[:, 0], vi_idx[:, 1]] = ao_t
            nose_ao_grid = aog
            # Burun maskesi içinde (delik tabanı sığ ve aşağı açık → ao ~0.5–0.8) daha geniş eşik; dışında yalnız derin
            nm = np.zeros(len(verts), np.float32)
            nm[masks["nose"]] = 1.0
            nm_t = (torch.as_tensor(nm, device=dev)[tri] * bar).sum(1).cpu().numpy()
            nmg = np.zeros((S, S), np.float32)
            nmg[vi_idx[:, 0], vi_idx[:, 1]] = nm_t
            if NOSTRIL_CLEAN and tip_y is not None and not nostril_photo:
                # Burun deliklerini geometriyle tutarlı yap: burun tabanında (n_y < -0.3, burun ucu altı)
                # açık yüzeydeki (AO > ~0.75) fotoğraf kaynaklı koyu lekeleri yerel tenle değiştir, düşük AO
                # delik içini koru; ardından aşağıdaki AO koyulaştırması delikleri tam geometrik konumda oluşturur.
                ny_grid = np.zeros((S, S), np.float32)
                ny_grid[vi_idx[:, 0], vi_idx[:, 1]] = N[:, 1].cpu().numpy()
                y_grid = np.full((S, S), tip_y + 1.0, np.float32)
                y_grid[vi_idx[:, 0], vi_idx[:, 1]] = P[:, 1].cpu().numpy()
                tex = clean_nostril_blobs(tex, nmg, ny_grid, y_grid, aog, tip_y, valid=valid)
                # Burun direği (iki delik arası): gerçek delikler 3B deliklerden daha içeride kalınca ön/45°
                # fotoğraflardaki delik koyuluğu direğin iki yanına şerit olarak basılıyordu ("4 delik" görüntüsü).
                # Direk yanları yana baktığından ve deliğe yakın (düşük AO) olduğundan yukarıdaki temizlik
                # yakalamıyordu → direk maskesinde (delik boşluğu hariç) direğin kendi açık teninden belirgin koyu
                # texel'ler yerel direk teniyle doldurulur.
                cav = masks.get("_nostril_w")
                _dbg["col_cav"] = -1.0 if cav is None else float(np.sum(np.asarray(cav) > 0.05))
                if cav is not None:
                    try:
                        cw_v = np.asarray(cav, np.float32)
                        vv_c = np.asarray(verts)
                        nidx_c = np.asarray(masks["nose"])
                        cav_v = np.nonzero(cw_v > 0.05)[0]
                        lft = cav_v[vv_c[cav_v, 0] > 0]
                        rgt = cav_v[vv_c[cav_v, 0] < 0]
                        if len(lft) >= 3 and len(rgt) >= 3:
                            x_hi = float(np.percentile(vv_c[lft, 0], 15)) + 0.0015
                            x_lo = float(np.percentile(vv_c[rgt, 0], 85)) - 0.0015
                            y_lo = float(vv_c[cav_v, 1].min()) - 0.003
                            nv = vv_c[nidx_c]
                            col_sel = nidx_c[(nv[:, 0] > x_lo) & (nv[:, 0] < x_hi) & (nv[:, 1] < tip_y)
                                             & (nv[:, 1] > y_lo) & (cw_v[nidx_c] < 0.05)]
                            _dbg["col_verts"] = float(len(col_sel))
                            if len(col_sel) >= 6:
                                col_v = np.zeros(len(verts), np.float32)
                                col_v[col_sel] = 1.0
                                if "lips" in masks and len(masks["lips"]):
                                    col_v[np.asarray(masks["lips"])] = 0.0
                                cg = np.zeros((S, S), np.float32)
                                cg[vi_idx[:, 0], vi_idx[:, 1]] = (torch.as_tensor(col_v, device=dev)[tri] * bar).sum(1).cpu().numpy()
                                col_grid = cg
                                _before = tex.copy()
                                tex = clean_nostril_blobs(
                                    tex, cg, np.full((S, S), -1.0, np.float32), np.full((S, S), tip_y - 1.0, np.float32),
                                    np.ones((S, S), np.float32), tip_y, valid=valid, dark_ratio=0.80,
                                )
                                _dbg["col_texels"] = float((cg > 0.5).sum())
                                _dbg["col_changed"] = float((np.abs(tex - _before).max(-1) > 0.02).sum())
                    except Exception as e:
                        _dbg["col_error"] = 1.0
                        print("BURUN DİREĞİ TEMİZLİK HATASI:", repr(e))
            # Gölgelendirme öncesi açık burun ten rengini ölç (kapkara olmayan ten-uyarlı gölge referansı)
            open_nose = valid & (nmg > 0.5) & (aog > 0.78)
            if int(open_nose.sum()) < 50:
                open_nose = valid & (nmg > 0.3)
            if int(open_nose.sum()) >= 10:
                nose_skin_ref = np.median(tex[open_nose], axis=0).astype(np.float32)
            else:
                nose_skin_ref = np.array([0.62, 0.44, 0.36], np.float32)
            hi = 0.68 + 0.06 * nmg
            lo = 0.20 + 0.08 * nmg
            k = np.clip((hi - aog) / (hi - lo), 0, 1)
            if col_grid is not None:
                # Direk yanları derin deliğe komşu olduğu için AO düşük çıkar → gölge iki koyu şerit ("4 delik")
                # yapıyordu; delik içi zaten boşluk boyamasıyla koyulaşır, direk teni korunur.
                k = k * (1.0 - np.clip(cv2.GaussianBlur(col_grid, (0, 0), 2.0) * 1.6, 0.0, 1.0))
            k = k * k * (3 - 2 * k)
            k = cv2.GaussianBlur(k.astype(np.float32), (0, 0), 3)
            # Kapkara değil: yerel ten rengine bağlı sıcak kırmızımsı-kahve gölge (kenar ten kalır)
            ao_inner = np.clip(nose_skin_ref * np.array([0.44, 0.28, 0.23], np.float32), 0.05, 0.90)
            dark = tex * 0.48 * 0.5 + ao_inner[None, None, :] * 0.5
            ao_str = 0.58 if "bottom" in slots else 0.70
            a = (ao_str * k)[..., None]
            tex = tex * (1 - a) + np.minimum(dark, tex) * a
        except Exception as e:  # gölge eklenemezse doku olduğu gibi kalır
            print("BURUN AO HATASI:", repr(e))
    # Derinleştirilmiş burun deliği boşluğu: kenar (rim) ten renginde, vestibül pembe/sıcak gölgeli ten,
    # en derin merkez ise yerel ten parlaklığının ≈0.25–0.35'i düzeyinde sıcak kırmızımsı-kahve
    if masks is not None and masks.get("_nostril_w") is not None:
        try:
            nw = np.asarray(masks["_nostril_w"], np.float32)
            nw_t = (torch.as_tensor(nw, device=dev)[tri] * bar).sum(1).cpu().numpy()
            ng = np.zeros((S, S), np.float32)
            ng[vi_idx[:, 0], vi_idx[:, 1]] = nw_t
            if nose_ao_grid is not None:
                # Boşluk ağırlığı direğin yan yüzüne taşabiliyor; orası açık yüzey (AO yüksek) olduğu halde
                # delik içi gibi koyu boyanıp "4 delik" görüntüsü yapıyordu → yalnız gerçekten çukur yerde boya.
                _ng0 = float((ng > 0.3).sum())
                ng = ng * _smoothstep((0.86 - nose_ao_grid) / 0.30)
                _dbg["cav_px_before"] = _ng0
                _dbg["cav_px_after"] = float((ng > 0.3).sum())
            medial_paint = None
            # Deliğin direğe bakan iç (medial) duvarı: alttan bakınca direğin yan yüzü gibi görünür; gerçekte
            # girişte ten rengidir. Boşluk boyaması orada iki koyu çubuk ("4 delik") yapıyordu → iç duvarda
            # (deliğin merkezinden orta hatta daha yakın ve yana, deliğe dönük normal) boyama kademeli zayıflar.
            try:
                cav_v = np.nonzero(nw > 0.05)[0]
                vv_m = np.asarray(verts)
                cx_l = vv_m[cav_v[vv_m[cav_v, 0] > 0], 0]
                cx_r = vv_m[cav_v[vv_m[cav_v, 0] < 0], 0]
                if len(cx_l) >= 3 and len(cx_r) >= 3:
                    xg = np.zeros((S, S), np.float32)
                    nxg = np.zeros((S, S), np.float32)
                    xg[vi_idx[:, 0], vi_idx[:, 1]] = P[:, 0].cpu().numpy()
                    nxg[vi_idx[:, 0], vi_idx[:, 1]] = N[:, 0].cpu().numpy()
                    sgn = np.sign(xg)
                    c_abs = np.where(xg > 0, float(np.abs(cx_l.mean())), float(np.abs(cx_r.mean())))
                    medial_pos = _smoothstep((c_abs - np.abs(xg) + 0.0005) / 0.0025)
                    facing = _smoothstep((sgn * nxg + 0.05) / 0.35)
                    medial_w = medial_pos * facing
                    _m0 = float((ng > 0.3).sum())
                    # İç duvar boşluk boyamasından çıkarılır ve aşağıda direğin kendi teniyle (hafif gölgeli) boyanır:
                    # yalnız silmek altındaki fotoğraf koyuluğunu açığa çıkarıyor, giriş tonu ise kırmızı şerit yapıyordu
                    medial_paint = medial_w * _smoothstep(ng / 0.10)     # iç duvarın boşluk sayılan kısmı
                    ng = ng * (1.0 - medial_w)
                    _dbg["cav_medial_w"] = float((medial_w > 0.5).sum())
            except Exception as e:
                print("DELİK İÇ DUVAR HATASI:", repr(e))
            if nose_skin_ref is None:
                if "nose" in masks and len(masks["nose"]):
                    nm_fb = np.zeros(len(verts), np.float32)
                    nm_fb[masks["nose"]] = 1.0
                    nmg_fb = np.zeros((S, S), np.float32)
                    nmg_fb[vi_idx[:, 0], vi_idx[:, 1]] = (torch.as_tensor(nm_fb, device=dev)[tri] * bar).sum(1).cpu().numpy()
                    sel_fb = valid & (nmg_fb > 0.3) & (ng < 0.05)
                    nose_skin_ref = (
                        np.median(tex[sel_fb], axis=0).astype(np.float32)
                        if int(sel_fb.sum()) >= 10
                        else np.array([0.62, 0.44, 0.36], np.float32)
                    )
                else:
                    nose_skin_ref = np.array([0.62, 0.44, 0.36], np.float32)
            if nostril_photo:
                _sh = shade_nostril_cavity(tex, ng, nose_skin_ref, valid=valid)
                tex = 0.75 * tex + 0.25 * _sh
            else:
                tex = shade_nostril_cavity(tex, ng, nose_skin_ref, valid=valid)
            if medial_paint is not None and float(medial_paint.max()) > 1e-3:
                mp = cv2.GaussianBlur(medial_paint.astype(np.float32), (0, 0), 1.2)
                a_m = np.clip(0.92 * mp, 0.0, 1.0)[..., None]
                tex = tex * (1.0 - a_m) + (nose_skin_ref * 0.86)[None, None, :] * a_m
        except Exception as e:
            print("DELİK İÇİ BOYAMA HATASI:", repr(e))
    # Saç ayrıntısı: kafa tepesi/arkası fotoğraflarda görünmez ya da çok yatık görünür → düz "kask" yerine
    # fotoğraflardaki net bir saç parçasından alınan tel dokusunu (yüksek frekans) işle. Ana renk dolgudan gelir.
    if masks and "scalp" in masks:
        try:
            maxw = np.zeros((S, S), np.float32)
            maxw[vi_idx[:, 0], vi_idx[:, 1]] = Wt.max(0).values.cpu().numpy()
            nape = None
            ear_ids = [np.asarray(masks[k]) for k in ("left_ear", "right_ear") if k in masks and len(masks[k])]
            if ear_ids:
                # Ense: kulak memesi hizasının altı ve kulakların arkası gerçekte saç değil ten → fotoğrafların iyi
                # görmediği yerde boyun tenine yumuşakça geç (saç dokusu boyna inip "kürk" gibi görünüyordu)
                vv = np.asarray(verts)
                eids = np.concatenate(ear_ids)
                y_lobe = float(vv[eids, 1].min())
                z_ear = float(vv[eids, 2].mean())
                nv = np.clip((y_lobe + 0.004 - vv[:, 1]) / 0.02, 0, 1)
                nv = nv * nv * (3 - 2 * nv) * np.clip((z_ear - vv[:, 2]) / 0.01, 0, 1)
                # Nokta nokta karar: ense adayı her noktayı onu gören fotoğraflara izdüşür; segmentasyonda SAÇ'a düşüyorsa
                # saç kalır, TEN'e düşüyorsa tene geçer. (Sabit yükseklik kuralı kısa saçı enseye kadar inen kişide kulak
                # arkasını pembe ten yamasına çeviriyordu.) Hiç oy yoksa saç kalır.
                nids = np.nonzero(nv > 0.02)[0]
                hairness = np.ones(len(vv), np.float32)
                if len(nids):
                    from .fit_fast import project_points
                    vn_np = VN.cpu().numpy()
                    hair_v = np.zeros(len(nids)); skin_v = np.zeros(len(nids))
                    for view in views:
                        seg_v = getattr(view, "seg", None)
                        cam_v = cameras.get(view.slot)
                        if seg_v is None or cam_v is None:
                            continue
                        Rv, tv = np.asarray(cam_v["R"]), np.asarray(cam_v["t"])
                        cpos = -Rv.T @ tv
                        to_c = cpos[None, :] - vv[nids]
                        facing = (vn_np[nids] * to_c).sum(1) / np.maximum(np.linalg.norm(to_c, axis=1), 1e-9)
                        pp = np.round(project_points(vv[nids], cam_v)).astype(int)
                        Hs, Ws = seg_v.shape[:2]
                        ok = (pp[:, 0] >= 0) & (pp[:, 0] < Ws) & (pp[:, 1] >= 0) & (pp[:, 1] < Hs) & (facing > 0.1)
                        cls = np.full(len(nids), -1)
                        cls[ok] = seg_v[pp[ok, 1], pp[ok, 0]]
                        wv = np.clip(facing, 0, 1)
                        hair_v += (cls == 1) * wv
                        skin_v += np.isin(cls, (2, 3)) * wv
                    tot = hair_v + skin_v
                    hairness[nids] = np.where(tot > 0.05, hair_v / np.maximum(tot, 1e-9), 1.0)
                nv = nv * np.clip((0.6 - hairness) / 0.4, 0, 1)
                tri_np, bar_np = tri.cpu().numpy(), bar.cpu().numpy()
                nape = np.zeros((S, S), np.float32)
                nape[vi_idx[:, 0], vi_idx[:, 1]] = (nv[tri_np] * bar_np).sum(1)
                weak_n = np.clip(1.0 - maxw / 0.12, 0, 1)
                a_n = cv2.GaussianBlur(nape * weak_n, (0, 0), 3)
                neck_c = None
                if "neck" in masks and len(masks["neck"]):
                    nsel = np.zeros(len(vv), np.float32)
                    nsel[masks["neck"]] = 1
                    ng = np.zeros((S, S), np.float32)
                    ng[vi_idx[:, 0], vi_idx[:, 1]] = (nsel[tri_np] * bar_np).sum(1)
                    good = (ng > 0.9) & (maxw > 0.3)
                    if good.sum() > 200:
                        neck_c = np.median(tex[good], 0) * 0.92
                if neck_c is not None and a_n.max() > 0:
                    tex = tex * (1 - a_n[..., None]) + neck_c[None, None, :] * a_n[..., None]
                else:
                    nape = None
            tex = _add_hair_detail(tex, valid, maxw, raster, np.asarray(faces), np.asarray(verts), uv, masks["scalp"],
                                   views, cameras, nape=nape)
        except Exception as e:  # ayrıntı eklenemezse düz dolgu kalır
            print("SAÇ AYRINTISI HATASI:", repr(e))
    # Boyun/çene altı bölgesini yumuşat (kalan çizgi ve lekeler gitsin); yalnız bölge içinde normalize bulanıklık
    st = np.zeros((S, S), np.float32)
    st[vi_idx[:, 0], vi_idx[:, 1]] = strict.cpu().numpy().astype(np.float32)
    if st.any():
        st_soft = cv2.GaussianBlur(st, (0, 0), 3)
        has_bottom = "bottom" in slots
        sig = 4 if has_bottom else 7
        num = cv2.GaussianBlur(tex * st[..., None], (0, 0), sig)
        den = cv2.GaussianBlur(st, (0, 0), sig)[..., None]
        smooth_col = num / np.maximum(den, 1e-6)
        # Alttan fotoğraf çene altını dik görür → ayrıntısı korunur (aşırı bulanıklık koyu leke yapıyordu)
        a = np.clip(st_soft, 0, 1)[..., None] * (0.45 if has_bottom else 0.85)
        tex = np.where(valid[..., None], tex * (1 - a) + smooth_col * a, tex)
    out = (np.clip(tex, 0, 1) * 255).astype(np.uint8)
    # UV adaları dışını genişlet (mipmap/filtrelemede dikiş görünmesin)
    out = _dilate(out, valid, iters=8)
    coverage.update({f"_dbg_{k}": v for k, v in _dbg.items()})   # tanı: meta.json texture_coverage içinde
    return TextureResult(image=out, coverage=coverage, seconds=time.time() - t0)


def _ear_inner_verts(ear_v: np.ndarray, faces: np.ndarray, rings: int = 2) -> np.ndarray:
    """Kulak maskesinin iç köşeleri: kulak dışı bir köşeye `rings` halka içinde değmeyen kulak köşeleri."""
    inner = np.asarray(ear_v, bool).copy()
    F = np.asarray(faces)
    for _ in range(rings):
        touch = np.zeros(len(inner), bool)
        touch[F[(~inner[F]).any(1)].ravel()] = True
        inner &= ~touch
    return inner


def _fill_unseen_on_mesh(tex: np.ndarray, known: np.ndarray, unknown: np.ndarray, raster: UVRaster,
                         faces: np.ndarray, n_verts: int, iters: int = 400) -> np.ndarray:
    """Görülen texel'lerden vertex renkleri → bilinmeyen vertex'lere mesh komşuluğuyla yayılım → görülmeyen
    texel'ler barisentrik vertex rengiyle doldurulur."""
    import scipy.sparse as sp

    tex = tex.copy()
    fk, bk, ck = raster.face_id[known], raster.bary[known], tex[known]
    vsum = np.zeros((n_verts, 3))
    vw = np.zeros(n_verts)
    for j in range(3):
        idx = faces[fk, j]
        w = bk[:, j].astype(np.float64)
        vw += np.bincount(idx, weights=w, minlength=n_verts)
        for ch in range(3):
            vsum[:, ch] += np.bincount(idx, weights=w * ck[:, ch], minlength=n_verts)
    vknown = vw > 0.5
    col = np.zeros((n_verts, 3))
    col[vknown] = vsum[vknown] / vw[vknown, None]
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n_verts, n_verts)).tocsr()
    have = vknown.copy()
    for _ in range(iters):
        if have.all():
            break
        s_ = A @ (col * have[:, None])
        cnt = A @ have.astype(np.float64)
        upd = (~have) & (cnt > 0)
        if not upd.any():
            break
        col[upd] = s_[upd] / cnt[upd, None]
        have |= upd
    if not have.all():
        col[~have] = np.median(col[have], axis=0) if have.any() else 0.6
    # Bilinmeyen vertex renklerini yumuşat (ani lekeler olmasın)
    deg = np.asarray(A.sum(1)).reshape(-1)
    for _ in range(25):
        avg = (A @ col) / np.maximum(deg, 1)[:, None]
        col[~vknown] = 0.5 * col[~vknown] + 0.5 * avg[~vknown]
    fu, bu = raster.face_id[unknown], raster.bary[unknown]
    tex[unknown] = (col[faces[fu]] * bu[..., None]).sum(1)
    return tex


def _hair_exemplar(views, cameras) -> tuple[np.ndarray, float] | None:
    """Fotoğraflardaki en büyük tam-saç karesinden yüksek frekanslı, döşenebilir saç ayrıntısı + piksel boyu (m)."""
    from .segment import HAIR

    best = None
    for view in views:
        seg = getattr(view, "seg", None)
        cam = cameras.get(view.slot)
        if seg is None or cam is None:
            continue
        hair = cv2.erode((seg == HAIR).astype(np.uint8), np.ones((9, 9), np.uint8))
        if hair.sum() < 400:
            continue
        dist = cv2.distanceTransform(hair, cv2.DIST_L2, 5)
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        half = int(dist[y, x] * 0.7)
        if half < 20:
            continue
        if best is None or half > best[0]:
            best = (half, view, x, y, cam)
    if best is None:
        return None
    half, view, x, y, cam = best
    src = getattr(view, "image_hi", None)
    if src is None:
        src = view.image
    sc = src.shape[1] / view.image.shape[1]
    x0, x1 = int((x - half) * sc), int((x + half) * sc)
    y0, y1 = int((y - half) * sc), int((y + half) * sc)
    patch = src[max(y0, 0):y1, max(x0, 0):x1].astype(np.float32) / 255.0
    if patch.shape[0] < 32 or patch.shape[1] < 32:
        return None
    sigma = max(patch.shape[0] / 10.0, 3.0)
    detail = patch - cv2.GaussianBlur(patch, (0, 0), sigma)
    # Aynalayarak döşenebilir yap (kenarlarda kesinti olmasın)
    tile = np.concatenate([np.concatenate([detail, detail[:, ::-1]], 1),
                           np.concatenate([detail[::-1], detail[::-1, ::-1]], 1)], 0)
    # Piksel başına metre: saç kafa yüzeyinde, derinlik ~ kamera mesafesi
    px_m = float(np.linalg.norm(cam["t"])) / cam["f"] / sc
    return tile, px_m


def _add_hair_detail(tex, valid, maxw, raster, faces, verts, uv, scalp, views, cameras, weak_w: float = 0.12,
                     gain: float = 0.6, nape: np.ndarray | None = None):
    ex = _hair_exemplar(views, cameras)
    if ex is None:
        return tex
    tile, px_m = ex
    S = tex.shape[0]
    n_v = len(verts)
    in_scalp = np.zeros(n_v, bool)
    in_scalp[scalp] = True
    hair_face = in_scalp[faces].sum(1) >= 2
    fid = raster.face_id
    hair_tex = valid & hair_face[np.clip(fid, 0, len(faces) - 1)]
    # Zayıf görülen (yatık/hiç görülmeyen) texel'lerde ayrıntı tam, iyi görülenlerde sıfır
    weak = np.clip(1.0 - maxw / weak_w, 0.0, 1.0) * hair_tex
    weak = cv2.GaussianBlur(weak.astype(np.float32), (0, 0), 4)
    if nape is not None:
        weak = weak * (1.0 - np.clip(nape, 0, 1))      # ensede saç teli yok
    if weak.max() <= 0:
        return tex
    # Texel boyu (m): saç yüzlerinde 3B alan / UV alanı
    hf = np.nonzero(hair_face)[0]
    a3 = 0.5 * np.linalg.norm(np.cross(verts[faces[hf, 1]] - verts[faces[hf, 0]],
                                       verts[faces[hf, 2]] - verts[faces[hf, 0]]), axis=1).sum()
    t = uv.vt[uv.ft[hf]] * S
    a2 = 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) -
                      (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1])).sum()
    texel_m = float(np.sqrt(a3 / max(a2, 1e-9)))
    step = texel_m / px_m                      # örnek piksel / texel
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    th, tw = tile.shape[:2]
    # Döşeme tekrarını (aynalama simetrisini) gizle: yavaş değişen rastgele kaydırma alanı (domain warping)
    rng = np.random.default_rng(7)
    # (genlik sınırlı: kaydırmanın eğimi tel sıklığını en fazla ~%20 değiştirsin, teller gerilip sıkışmasın)
    g = max(S // 400, 3)
    warp_x = cv2.resize(rng.uniform(0, 0.15 * tw, (g, g)).astype(np.float32), (S, S), interpolation=cv2.INTER_CUBIC)
    warp_y = cv2.resize(rng.uniform(0, 0.15 * th, (g, g)).astype(np.float32), (S, S), interpolation=cv2.INTER_CUBIC)
    mx = np.mod(xx * step + warp_x, tw).astype(np.float32)
    my = np.mod(yy * step + warp_y, th).astype(np.float32)
    det = cv2.remap(tile, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return np.clip(tex + gain * det * weak[..., None], 0, 1)


def _dilate(img: np.ndarray, valid: np.ndarray, iters: int = 8) -> np.ndarray:
    img = img.copy()
    mask = valid.copy()
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(iters):
        grown = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
        ring = grown & ~mask
        if not ring.any():
            break
        blur = cv2.blur(img * mask[..., None], (3, 3)).astype(np.float32)
        cnt = cv2.blur(mask.astype(np.float32), (3, 3))[..., None]
        img[ring] = (blur[ring] / np.maximum(cnt[ring], 1e-6)).astype(np.uint8)
        mask = grown
    return img
