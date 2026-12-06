"""Gerçek | eski | yeni burun yan yana (aynı fotoğraf kamerası), siluetler: yeşil=gerçek, kırmızı=eski, mor=yeni."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nose_eval import contour, fetch, load_photo, nose_px, person_mask, profile_nose_error, render_cam  # noqa: E402
from render_cmp import font, load_glb  # noqa: E402

base, j_old, j_new, pdir, out_fn = sys.argv[1:6]
pairs = dict(a.split("=", 1) for a in sys.argv[6:])


def load(job):
    prims = load_glb(fetch(f"{base}/files/{job}/head.glb"))
    meta = json.loads(fetch(f"{base}/files/{job}/meta.json"))
    regions = json.loads(fetch(f"{base}/files/{job}/regions.json"))
    vmap = np.asarray(json.loads(fetch(f"{base}/files/{job}/vmap.json")))
    P = np.concatenate([p["P"] for p in prims]).astype(np.float64)
    ns = np.zeros(max(int(vmap.max()) + 1, 6000), bool)
    ns[np.asarray(regions["nose_mask"])] = True
    return prims, meta, P, np.nonzero(ns[vmap[: len(P)]])[0]


A = load(j_old)
B = load(j_new)
tiles = []
summary = {}
for slot, fn in pairs.items():
    ph = load_photo(Path(pdir) / fn)
    H, W = ph.shape[:2]
    pm = person_mask(ph)
    res = []
    for prims, meta, P, nidx in (A, B):
        cam = meta["cameras"][slot]
        img, mm = render_cam(prims, cam, W, H)
        nuv, nz = nose_px(P, nidx, cam)
        pe = profile_nose_error(pm, mm, nuv, float(nz.mean()), float(cam["f"])) if slot != "front" and slot != "bottom" else None
        res.append((img, mm, nuv, pe))
    nuv = res[1][2]
    x0, y0 = nuv.min(0)
    x1, y1 = nuv.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * 0.8 + 16
    bx = (int(max(cx - half, 0)), int(max(cy - half, 0)), int(min(cx + half, W)), int(min(cy + half, H)))
    over = ph.copy()
    for m, c in ((pm, [40, 200, 60]), (res[0][1], [230, 50, 40]), (res[1][1], [170, 40, 200])):
        over[ndimage.binary_dilation(contour(m), iterations=1)] = c
    ims = [ph, np.where(res[0][1][..., None], res[0][0], 245), np.where(res[1][1][..., None], res[1][0], 245), over]
    crops = [Image.fromarray(np.asarray(a, np.uint8)).crop(bx).resize((320, 320), Image.LANCZOS) for a in ims]
    e_old = res[0][3]["mean_abs_mm"] if res[0][3] else None
    e_new = res[1][3]["mean_abs_mm"] if res[1][3] else None
    summary[slot] = (e_old, e_new)
    tiles.append((slot, e_old, e_new, crops))

TR = {"front": "Ön", "right45": "Sağ 45°", "left45": "Sol 45°", "right90": "Sağ profil", "left90": "Sol profil",
      "bottom": "Alttan"}
Wt = 4 * 320 + 5 * 8
Ht = 96 + len(tiles) * 360
sheet = Image.new("RGB", (Wt, Ht), (250, 251, 252))
d = ImageDraw.Draw(sheet)
d.text((8, 8), "Burun: gerçek fotoğraf | eski model | yeni model | siluetler", fill=(20, 40, 50), font=font(24, True))
d.text((8, 42), "Siluet: yeşil = gerçek, kırmızı = eski, mor = yeni. Sayı: burun dış hattının gerçekten ortalama sapması (mm).",
       fill=(80, 80, 80), font=font(14))
d.text((8, 64), f"eski iş {j_old}  →  yeni iş {j_new}", fill=(120, 120, 120), font=font(13))
y = 96
for slot, eo, en, crops in tiles:
    lab = TR.get(slot, slot)
    if eo is not None:
        lab += f"   burun hattı sapması: eski {eo:.2f} mm  →  yeni {en:.2f} mm"
    d.text((8, y + 6), lab, fill=(30, 50, 60), font=font(16, True))
    for k, (c, cap) in enumerate(zip(crops, ("gerçek", "eski", "yeni", "siluetler"))):
        x = 8 + k * 328
        sheet.paste(c, (x, y + 32))
        d.text((x + 6, y + 36), cap, fill=(255, 255, 255) if k == 0 else (40, 40, 40), font=font(14, True))
    y += 360
sheet.save(out_fn, quality=90)
print(json.dumps(summary))
