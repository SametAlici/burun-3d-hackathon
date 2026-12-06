"""Alttan bakış burun deliği karşılaştırması: gerçek foto koyu delik alanı vs modellerin (aynı kamera) koyu delik alanı.
python nostril_eval.py <api> <foto> <çıktı.jpg> <job1> <job2> ...
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nose_eval import contour, fetch, load_photo, render_cam  # noqa: E402
from render_cmp import font, load_glb  # noqa: E402

api, photo, out_fn, *jobs = sys.argv[1:]
ph = load_photo(Path(photo))
H, W = ph.shape[:2]


def lum(a):
    a = a.astype(np.float32) / 255.0
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def dark_mask(img, roi):
    L = ndimage.uniform_filter(lum(img), 3)
    ref = np.percentile(L[roi], 80)
    m = (L < 0.55 * ref) & roi
    m = ndimage.binary_opening(m, iterations=1)
    return m


models = []
for j in jobs:
    prims = load_glb(fetch(f"{api}/files/{j}/head.glb"))
    meta = json.loads(fetch(f"{api}/files/{j}/meta.json"))
    vm = np.asarray(json.loads(fetch(f"{api}/files/{j}/vmap.json")))
    nm = np.asarray(json.loads(fetch(f"{api}/files/{j}/regions.json"))["nose_mask"])
    P = np.concatenate([p["P"] for p in prims]).astype(np.float64)
    s = np.zeros(vm.max() + 1, bool)
    s[nm] = True
    nose = s[vm[: len(P)]]
    cam = meta["cameras"]["bottom"]
    img, mk = render_cam(prims, cam, W, H)
    tip_y = P[nose][np.argmax(P[nose][:, 2]), 1]
    base = nose & (P[:, 1] < tip_y - 0.001)
    Xc = P[base] @ np.asarray(cam["R"]).T + np.asarray(cam["t"])
    uv = np.stack([cam["f"] * Xc[:, 0] / Xc[:, 2] + cam["cx"], cam["f"] * Xc[:, 1] / Xc[:, 2] + cam["cy"]], 1)
    models.append((j, img, mk, uv, meta.get("nostril")))

# ortak ROI: ilk modelin burun tabanı noktalarının dışbükey zarfı (biraz genişletilmiş)
from PIL import ImageDraw as _D  # noqa: E402

uv0 = models[0][3]
roi_img = Image.new("L", (W, H), 0)
try:
    from scipy.spatial import ConvexHull

    hull = ConvexHull(uv0)
    _D.Draw(roi_img).polygon([tuple(uv0[i]) for i in hull.vertices], fill=1)
except Exception:
    x0, y0 = uv0.min(0)
    x1, y1 = uv0.max(0)
    _D.Draw(roi_img).rectangle([x0, y0, x1, y1], fill=1)
roi = ndimage.binary_dilation(np.asarray(roi_img) > 0, iterations=6)
dp = dark_mask(ph, roi)
res = {}
x0, y0 = np.argwhere(roi).min(0)[::-1]
x1, y1 = np.argwhere(roi).max(0)[::-1]
pad = 20
bx = (max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W), min(y1 + pad, H))
crops = [("gerçek", ph, None)]
over = ph.copy()
over[ndimage.binary_dilation(contour(dp))] = [40, 200, 60]
cols = [[230, 50, 40], [170, 40, 200], [40, 120, 230]]
for k, (j, img, mk, uv, ninfo) in enumerate(models):
    ri = np.where(mk[..., None], img, 245).astype(np.uint8)
    dm = dark_mask(ri, roi & mk)
    iou = (dm & dp).sum() / max((dm | dp).sum(), 1)
    res[j] = {"iou": round(float(iou), 3), "alan_orani": round(float(dm.sum() / max(dp.sum(), 1)), 2),
              "from_photo": (ninfo or {}).get("from_photo"), "photo_reason": (ninfo or {}).get("photo_reason")}
    crops.append((f"{j}  IoU {iou:.2f}", ri, None))
    over[ndimage.binary_dilation(contour(dm))] = cols[k % 3]
crops.append(("koyu delik hatları: yeşil gerçek, kırmızı 1., mor 2.", over, None))
cw = 330
sheet = Image.new("RGB", (len(crops) * (cw + 8) + 8, cw + 60), (250, 251, 252))
d = ImageDraw.Draw(sheet)
d.text((8, 6), "Alttan bakış — burun delikleri", fill=(20, 40, 50), font=font(18, True))
for k, (cap, a, _) in enumerate(crops):
    c = Image.fromarray(np.asarray(a, np.uint8)).crop(bx)
    c = c.resize((cw, int(cw * c.size[1] / c.size[0])), Image.LANCZOS).crop((0, 0, cw, cw))
    sheet.paste(c, (8 + k * (cw + 8), 50))
    d.text((12 + k * (cw + 8), 32), cap, fill=(40, 40, 40), font=font(12, True))
sheet.save(out_fn, quality=90)
print(json.dumps(res, ensure_ascii=False))
