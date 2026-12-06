"""Burun gerçeklik ölçümü: modeli her fotoğrafın kendi kamerasından çizip fotoğrafla karşılaştırır.

python nose_eval.py <api_base> <job_id> <foto_klasörü> <çıktı_klasörü> slot=dosya [slot=dosya ...]
  slot: front, right45, left45, bottom, right90, left90 (45/90 için iki aday verilebilir: right45=z1|z4)
Çıktı: <job>_burun.jpg (görsel sayfa) + <job>_burun.json (profil burun silueti hatası mm)
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_cmp import font, load_glb, vertex_normals  # noqa: E402
import render_cmp  # noqa: E402

LONG = 1024


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def load_photo(p: Path):
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    w, h = im.size
    s = LONG / max(w, h)
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    return np.asarray(im)


def render_cam(prims, cam, W, H):
    """Sunucu kamerasıyla (Xc = P R^T + t; u = f X/Z + cx) render."""
    R = np.asarray(cam["R"], np.float64)
    t = np.asarray(cam["t"], np.float64)
    # render_cmp.render look_at kullanıyor → R,t'yi doğrudan vermek için küçük sarmalayıcı
    orig = render_cmp.look_at
    render_cmp.look_at = lambda eye, target, up=(0, 1, 0): (R, t)
    try:
        # render() fpx'i fov'dan hesaplar ve merkez W/2,H/2 varsayar → f ve cx,cy'ye göre fov + kaydırma
        img, mask = _render_with_intrinsics(prims, cam, W, H)
    finally:
        render_cmp.look_at = orig
    return img, mask


def _render_with_intrinsics(prims, cam, W, H):
    # Daha büyük tuvalde merkezli render alıp (cx,cy) ofsetine göre kırp
    f = float(cam["f"])
    cx, cy = float(cam["cx"]), float(cam["cy"])
    pad_x = int(abs(cx - W / 2)) + 2
    pad_y = int(abs(cy - H / 2)) + 2
    WW, HH = W + 2 * pad_x, H + 2 * pad_y
    fov = 2 * np.degrees(np.arctan(0.5 * HH / f))
    img, mask = render_cmp.render(prims, None, None, (WW, HH), fov_deg=fov)
    ox = int(round(WW / 2 - cx))
    oy = int(round(HH / 2 - cy))
    return img[oy:oy + H, ox:ox + W], mask[oy:oy + H, ox:ox + W]


def person_mask(photo):
    """Düz duvar arka planlı fotoğrafta kişi maskesi (kenarlara bağlı açık/düşük doygunluklu bölge = arka plan)."""
    p = photo.astype(np.int16)
    v = p.max(-1)
    sat = p.max(-1) - p.min(-1)
    bg_c = (v > 120) & (sat < 32)
    lab, n = ndimage.label(bg_c)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    bg = np.isin(lab, list(border))
    pm = ~bg
    pm = ndimage.binary_opening(pm, iterations=2)
    pm = ndimage.binary_fill_holes(pm)
    return pm


def nose_px(prims_P, nose_glb_idx, cam):
    P = prims_P[nose_glb_idx]
    Xc = P @ np.asarray(cam["R"]).T + np.asarray(cam["t"])
    z = Xc[:, 2]
    return np.stack([cam["f"] * Xc[:, 0] / z + cam["cx"], cam["f"] * Xc[:, 1] / z + cam["cy"]], 1), z


def profile_nose_error(photo_m, model_m, nose_uv, z_mean, f):
    """Burun satırlarında ön siluet kenarı farkı (model − fotoğraf), mm. + = model daha önde (burun fazla çıkık)."""
    y0 = int(np.floor(nose_uv[:, 1].min())) - 4
    y1 = int(np.ceil(nose_uv[:, 1].max())) + 4
    xc = nose_uv[:, 0].mean()
    # yüzün baktığı yön: burun ucu (en uçtaki nokta) maske merkezinden hangi tarafta
    cols = np.nonzero(model_m.any(0))[0]
    facing = 1 if xc > (cols.min() + cols.max()) / 2 else -1
    mm_per_px = z_mean / f * 1000
    rows = []
    for y in range(max(y0, 0), min(y1, photo_m.shape[0])):
        a = np.nonzero(model_m[y])[0]
        b = np.nonzero(photo_m[y])[0]
        if not len(a) or not len(b):
            continue
        ea = a.max() if facing > 0 else -a.min()
        eb = b.max() if facing > 0 else -b.min()
        rows.append((y, (ea - eb) * mm_per_px))
    if not rows:
        return None
    ys = np.array([r[0] for r in rows])
    d = np.array([r[1] for r in rows])
    n = len(d)
    thirds = np.array_split(np.arange(n), 3)
    return {
        "rows": n,
        "mean_abs_mm": round(float(np.abs(d).mean()), 2),
        "mean_signed_mm": round(float(d.mean()), 2),
        "ust_kok_sirt_mm": round(float(d[thirds[0]].mean()), 2),
        "orta_sirt_uc_mm": round(float(d[thirds[1]].mean()), 2),
        "alt_uc_kolumella_mm": round(float(d[thirds[2]].mean()), 2),
        "max_abs_mm": round(float(np.abs(d).max()), 2),
        "mm_per_px": round(mm_per_px, 3),
        "_profile": [(int(y), round(float(v), 2)) for y, v in zip(ys, d)],
    }


def contour(mask):
    return mask & ~ndimage.binary_erosion(mask, iterations=1)


def main():
    base, job, pdir, odir = sys.argv[1:5]
    pairs = dict(a.split("=", 1) for a in sys.argv[5:])
    out = Path(odir)
    out.mkdir(parents=True, exist_ok=True)
    prims = load_glb(fetch(f"{base}/files/{job}/head.glb"))
    meta = json.loads(fetch(f"{base}/files/{job}/meta.json"))
    regions = json.loads(fetch(f"{base}/files/{job}/regions.json"))
    vmap = np.asarray(json.loads(fetch(f"{base}/files/{job}/vmap.json")))
    P_all = np.concatenate([p["P"] for p in prims]).astype(np.float64)
    nose_set = np.zeros(max(int(vmap.max()) + 1, 6000), bool)
    nose_set[np.asarray(regions["nose_mask"])] = True
    nose_glb = np.nonzero(nose_set[vmap[: len(P_all)]])[0] if len(vmap) >= len(P_all) else np.nonzero(nose_set[vmap])[0]
    cams = meta["cameras"]
    report = {"job": job, "errors_px": meta.get("errors_px"), "profile_err_px": meta.get("profile_err_px"), "views": {}}
    tiles = []
    for slot, files in pairs.items():
        if slot not in cams:
            continue
        cam = cams[slot]
        best = None
        for fn in files.split("|"):
            ph = load_photo(Path(pdir) / fn)
            H, W = ph.shape[:2]
            if abs(cam["cx"] * 2 - W) > 4 or abs(cam["cy"] * 2 - H) > 4:
                # boyut uyuşmuyorsa yine de dene (kamera merkezi görüntü merkezi varsayımı)
                pass
            img, mm = render_cam(prims, cam, W, H)
            pm = person_mask(ph)
            iou = (pm & mm).sum() / max((pm | mm).sum(), 1)
            if best is None or iou > best[0]:
                best = (iou, fn, ph, img, mm, pm)
        iou, fn, ph, img, mm, pm = best
        nuv, nz = nose_px(P_all, nose_glb, cam)
        info = {"photo": fn, "silhouette_iou": round(float(iou), 3)}
        if slot in ("right90", "left90", "right45", "left45") or slot.startswith("extra_"):
            pe = profile_nose_error(pm, mm, nuv, float(nz.mean()), float(cam["f"]))
            info["nose_profile"] = {k: v for k, v in (pe or {}).items() if not k.startswith("_")}
            info["_profile_rows"] = (pe or {}).get("_profile")
        report["views"][slot] = info
        # burun çevresi kırpma
        x0, y0 = nuv.min(0)
        x1, y1 = nuv.max(0)
        cxn, cyn = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0) * 0.95 + 20
        bx = (int(max(cxn - half, 0)), int(max(cyn - half, 0)), int(min(cxn + half, W)), int(min(cyn + half, H)))
        blend = (0.5 * ph + 0.5 * np.where(mm[..., None], img, ph)).astype(np.uint8)
        over = ph.copy()
        c_m = ndimage.binary_dilation(contour(mm), iterations=1)
        c_p = ndimage.binary_dilation(contour(pm), iterations=1)
        over[c_p] = [40, 200, 60]       # fotoğraf silueti yeşil
        over[c_m] = [230, 40, 160]      # model silueti mor
        crops = [Image.fromarray(a).crop(bx).resize((300, 300), Image.LANCZOS) for a in (ph, img, blend, over)]
        tiles.append((slot, info, crops))
    # sayfa
    Wt = 4 * 300 + 5 * 8
    Ht = 70 + len(tiles) * (300 + 40)
    sheet = Image.new("RGB", (Wt, Ht), (250, 251, 252))
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), f"Burun gerçeklik kontrolü — iş {job}", fill=(20, 40, 50), font=font(22, True))
    d.text((8, 40), "gerçek fotoğraf | model (aynı kamera) | %50 bindirme | siluet: yeşil=gerçek, mor=model",
           fill=(80, 80, 80), font=font(14))
    y = 70
    for slot, info, crops in tiles:
        lab = f"{slot}  ({info['photo']})  siluet IoU {info['silhouette_iou']}"
        npf = info.get("nose_profile")
        if npf:
            lab += (f"   burun profili: ort |fark| {npf.get('mean_abs_mm')} mm, işaretli {npf.get('mean_signed_mm')} mm "
                    f"(kök/sırt {npf.get('ust_kok_sirt_mm')}, uç {npf.get('orta_sirt_uc_mm')}, "
                    f"alt/kolumella {npf.get('alt_uc_kolumella_mm')})")
        d.text((8, y + 6), lab, fill=(30, 50, 60), font=font(14, True))
        for k, c in enumerate(crops):
            sheet.paste(c, (8 + k * 308, y + 32))
        y += 340
    fn = out / f"{job}_burun.jpg"
    sheet.save(fn, quality=90)
    (out / f"{job}_burun.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    slim = {s: {k: v for k, v in i.items() if not k.startswith("_")} for s, i in report["views"].items()}
    print(json.dumps({"file": str(fn), "errors_px": report["errors_px"], "profile_err_px": report["profile_err_px"],
                      "views": slim}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
