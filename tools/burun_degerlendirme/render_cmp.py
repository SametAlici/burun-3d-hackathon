"""Önce/sonra GLB karşılaştırması: aynı kameralardan dokulu yazılımsal render + fark haritası.

Kullanım: python render_cmp.py <api_base> <out_dir> <etiket> <önce_job> <sonra_job> [başlık notu]
"""
from __future__ import annotations

import io
import json
import math
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


# ---------------------------------------------------------------- GLB okuma
def load_glb(data: bytes):
    magic, ver, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67
    off = 12
    js, bin_ = None, None
    while off < length:
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk)
        elif ctype == 0x004E4942:
            bin_ = chunk
        off += 8 + clen
    comp = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def acc(i):
        a = js["accessors"][i]
        bv = js["bufferViews"][a["bufferView"]]
        dt = comp[a["componentType"]]
        n = ncomp[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0)
        cnt = a["count"]
        if stride and stride != n * np.dtype(dt).itemsize:
            raw = np.frombuffer(bin_, np.uint8, count=stride * cnt, offset=start).reshape(cnt, stride)
            arr = raw[:, : n * np.dtype(dt).itemsize].copy().view(dt).reshape(cnt, n)
        else:
            arr = np.frombuffer(bin_, dt, count=cnt * n, offset=start).reshape(cnt, n)
        return arr.astype(np.float32) if dt == np.float32 else arr

    def image(tex_i):
        tex = js["textures"][tex_i]
        img = js["images"][tex["source"]]
        bv = js["bufferViews"][img["bufferView"]]
        b = bin_[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
        return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), np.float32) / 255.0

    prims = []
    for mesh in js["meshes"]:
        for p in mesh["primitives"]:
            at = p["attributes"]
            P = acc(at["POSITION"])
            UV = acc(at["TEXCOORD_0"]) if "TEXCOORD_0" in at else None
            F = acc(p["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in p else np.arange(len(P)).reshape(-1, 3)
            tex, base = None, np.array([0.8, 0.75, 0.72], np.float32)
            if "material" in p:
                pbr = js["materials"][p["material"]].get("pbrMetallicRoughness", {})
                if "baseColorTexture" in pbr:
                    tex = image(pbr["baseColorTexture"]["index"])
                if "baseColorFactor" in pbr:
                    base = np.array(pbr["baseColorFactor"][:3], np.float32)
            prims.append(dict(P=P, UV=UV, F=F, tex=tex, base=base))
    return prims


def vertex_normals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    vn = np.zeros_like(P)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- kamera + raster
def look_at(eye, target, up=(0, 1, 0)):
    eye, target, up = map(lambda a: np.asarray(a, np.float64), (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, (0, 0, 1))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, -u, f])          # kamera: x sağ, y aşağı, z ileri
    return R, -R @ eye


def render(prims, eye, target, size=(560, 640), fov_deg=22.0, light=(-0.4, 0.6, 0.7)):
    W, H = size
    R, t = look_at(eye, target)
    fpx = 0.5 * H / math.tan(math.radians(fov_deg) / 2)
    zbuf = np.full(H * W, np.inf)
    col = np.ones((H * W, 3), np.float32) * np.array([0.96, 0.97, 0.98], np.float32)
    L = np.asarray(light, np.float64)
    L /= np.linalg.norm(L)
    Lc = L  # dünya çerçevesinde ışık (kamerayla birlikte değil → tüm görünümlerde aynı stüdyo ışığı)
    for pr in prims:
        P = pr["P"].astype(np.float64)
        F = pr["F"]
        N = vertex_normals(P, F)
        Xc = P @ R.T + t
        z = Xc[:, 2]
        u = fpx * Xc[:, 0] / np.maximum(z, 1e-4) + W / 2
        v = fpx * Xc[:, 1] / np.maximum(z, 1e-4) + H / 2
        # arka yüz eleme
        a, b, c = F[:, 0], F[:, 1], F[:, 2]
        area = (u[b] - u[a]) * (v[c] - v[a]) - (u[c] - u[a]) * (v[b] - v[a])
        keep = (z[a] > 0.01) & (z[b] > 0.01) & (z[c] > 0.01) & (np.abs(area) > 1e-9)
        Fk = F[keep]
        if not len(Fk):
            continue
        ua, ub, uc = u[Fk[:, 0]], u[Fk[:, 1]], u[Fk[:, 2]]
        va, vb, vc = v[Fk[:, 0]], v[Fk[:, 1]], v[Fk[:, 2]]
        x0 = np.floor(np.minimum(np.minimum(ua, ub), uc)).astype(np.int64)
        y0 = np.floor(np.minimum(np.minimum(va, vb), vc)).astype(np.int64)
        x1 = np.ceil(np.maximum(np.maximum(ua, ub), uc)).astype(np.int64)
        y1 = np.ceil(np.maximum(np.maximum(va, vb), vc)).astype(np.int64)
        span = np.maximum(x1 - x0, y1 - y0) + 1
        onscreen = (x1 >= 0) & (y1 >= 0) & (x0 < W) & (y0 < H)
        for K in (2, 4, 8, 16, 32, 64):
            sel = np.where(onscreen & (span <= K) & (span > K // 2 if K > 2 else span <= K))[0]
            if not len(sel):
                continue
            for s0 in range(0, len(sel), max(1, 400000 // (K * K))):
                ids = sel[s0: s0 + max(1, 400000 // (K * K))]
                gx, gy = np.meshgrid(np.arange(K), np.arange(K))
                px = x0[ids, None] + gx.ravel()[None]
                py = y0[ids, None] + gy.ravel()[None]
                cx, cy = px + 0.5, py + 0.5
                A, B, C = (ua[ids, None], va[ids, None]), (ub[ids, None], vb[ids, None]), (uc[ids, None], vc[ids, None])
                den = (B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1])
                w0 = ((B[1] - C[1]) * (cx - C[0]) + (C[0] - B[0]) * (cy - C[1])) / den
                w1 = ((C[1] - A[1]) * (cx - C[0]) + (A[0] - C[0]) * (cy - C[1])) / den
                w2 = 1 - w0 - w1
                ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (px >= 0) & (py >= 0) & (px < W) & (py < H)
                ti, pi = np.nonzero(ins)
                if not len(ti):
                    continue
                tri = Fk[ids[ti]]
                b0, b1, b2 = w0[ti, pi], w1[ti, pi], w2[ti, pi]
                # perspektif doğru enterpolasyon
                iz = b0 / z[tri[:, 0]] + b1 / z[tri[:, 1]] + b2 / z[tri[:, 2]]
                zz = 1 / iz
                pix = py[ti, pi] * W + px[ti, pi]
                order = np.lexsort((zz, pix))
                pix_s = pix[order]
                first = np.ones(len(pix_s), bool)
                first[1:] = pix_s[1:] != pix_s[:-1]
                o = order[first]
                pix_o = pix[o]
                closer = zz[o] < zbuf[pix_o]
                o, pix_o = o[closer], pix_o[closer]
                if not len(o):
                    continue
                zbuf[pix_o] = zz[o]
                tr = tri[o]
                pw = np.stack([b0[o] / z[tr[:, 0]], b1[o] / z[tr[:, 1]], b2[o] / z[tr[:, 2]]], 1) * zz[o, None]
                n = (N[tr] * pw[..., None]).sum(1)
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
                if pr["tex"] is not None and pr["UV"] is not None:
                    uvp = (pr["UV"][tr] * pw[..., None]).sum(1)
                    th, tw = pr["tex"].shape[:2]
                    tx = np.clip((uvp[:, 0] % 1.0) * (tw - 1), 0, tw - 1)
                    ty = np.clip((uvp[:, 1] % 1.0) * (th - 1), 0, th - 1)
                    x_0, y_0 = np.floor(tx).astype(int), np.floor(ty).astype(int)
                    x_1, y_1 = np.minimum(x_0 + 1, tw - 1), np.minimum(y_0 + 1, th - 1)
                    fx, fy = (tx - x_0)[:, None], (ty - y_0)[:, None]
                    T = pr["tex"]
                    alb = (T[y_0, x_0] * (1 - fx) * (1 - fy) + T[y_0, x_1] * fx * (1 - fy)
                           + T[y_1, x_0] * (1 - fx) * fy + T[y_1, x_1] * fx * fy)
                else:
                    alb = np.broadcast_to(pr["base"], (len(o), 3))
                ndl = np.clip(n @ Lc, 0, 1)
                # kameraya dönük doldurma ışığı
                fill = np.clip(n @ (-R[2]), 0, 1)
                shade = 0.55 + 0.30 * ndl + 0.20 * fill
                col[pix_o] = np.clip(alb * shade[:, None], 0, 1)
    return (col.reshape(H, W, 3) * 255).astype(np.uint8), np.isfinite(zbuf).reshape(H, W)


# ---------------------------------------------------------------- görünümler
def views_for(prims):
    P = np.concatenate([p["P"] for p in prims])
    # yüz bölgesi: en öndeki %25 (burun/yüz) — hedef noktası
    zcut = np.quantile(P[:, 2], 0.80)
    face = P[P[:, 2] > zcut]
    tip = P[np.argmax(P[:, 2])]
    ctr = np.array([np.median(P[:, 0]), np.median(face[:, 1]) - 0.005, np.median(P[:, 2])])
    d = 0.62
    def sph(yaw, pitch, dist=d, tgt=ctr):
        yr, pr = math.radians(yaw), math.radians(pitch)
        return tgt + dist * np.array([math.sin(yr) * math.cos(pr), math.sin(pr), math.cos(yr) * math.cos(pr)]), tgt
    nose_t = tip + np.array([0, -0.004, -0.015])
    return [
        ("Ön", *sph(0, 0)),
        ("Sağ 45°", *sph(-45, 0)),
        ("Sol 45°", *sph(45, 0)),
        ("Sağ profil 90°", *sph(-90, 0)),
        ("Sol profil 90°", *sph(90, 0)),
        ("Alttan", *sph(0, -55)),
        ("Burun yakın – profil", *sph(-90, 0, 0.26, nose_t)),
        ("Burun yakın – alttan", *sph(0, -50, 0.24, nose_t)),
        ("Göz/kaş yakın", *sph(0, 0, 0.26, np.array([ctr[0], tip[1] + 0.035, tip[2] - 0.03]))),
    ]


def diff_map(a, b, ma, mb):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).sum(-1).astype(np.float32)
    geo = ma ^ mb
    d = np.clip(d / 90.0, 0, 1)
    base = (0.35 * a.mean(-1) + 0.65 * 245).astype(np.float32)
    out = np.stack([base, base, base], -1)
    hot = np.stack([255 * np.ones_like(d), 255 * (1 - d), 255 * (1 - d)], -1)  # beyaz → kırmızı
    out = out * (1 - d[..., None]) + hot * d[..., None] * 0.9 + out * 0.1 * d[..., None]
    out[geo] = [30, 90, 220]   # siluet farkı mavi
    return out.clip(0, 255).astype(np.uint8), float(d[ma | mb].mean() * 100)


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def main():
    base, out_dir, label, ja, jb = sys.argv[1:6]
    note = sys.argv[6] if len(sys.argv) > 6 else ""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    A = load_glb(fetch(f"{base}/files/{ja}/head.glb"))
    B = load_glb(fetch(f"{base}/files/{jb}/head.glb"))
    ma = json.loads(fetch(f"{base}/files/{ja}/meta.json"))
    mb = json.loads(fetch(f"{base}/files/{jb}/meta.json"))
    vws = views_for(A)
    cell = (420, 480)
    rows = []
    stats = []
    for name, eye, tgt in vws:
        ia, mka = render(A, eye, tgt, cell)
        ib, mkb = render(B, eye, tgt, cell)
        dm, score = diff_map(ia, ib, mka, mkb)
        stats.append((name, score))
        rows.append((name, ia, ib, dm, score))
    pad, head_h, lab_w = 10, 34, 0
    Wt = 3 * cell[0] + 4 * pad
    Ht = 120 + len(rows) * (cell[1] + head_h + pad)
    sheet = Image.new("RGB", (Wt, Ht), (250, 251, 252))
    dr = ImageDraw.Draw(sheet)
    dr.text((pad, 12), f"{label} — önce (main) / sonra (yeni dal) / fark haritası", fill=(20, 40, 50), font=font(26, True))
    def errs(m):
        e = m.get("errors_px", {})
        return "  ".join(f"{k}:{v}" for k, v in e.items())
    dr.text((pad, 50), f"ÖNCE  {ja}  süre {ma['timings'].get('total', 0):.1f} sn   hizalama px → {errs(ma)}",
            fill=(60, 60, 60), font=font(15))
    dr.text((pad, 72), f"SONRA {jb}  süre {mb['timings'].get('total', 0):.1f} sn   hizalama px → {errs(mb)}",
            fill=(59, 122, 134), font=font(15, True))
    if note:
        dr.text((pad, 94), note, fill=(120, 60, 40), font=font(14))
    y = 120
    for name, ia, ib, dm, score in rows:
        for k, (img, tag) in enumerate(((ia, "önce"), (ib, "sonra"), (dm, f"fark  (ortalama %{score:.1f})"))):
            x = pad + k * (cell[0] + pad)
            dr.text((x + 4, y + 6), f"{name} · {tag}", fill=(30, 50, 60), font=font(17, True))
            sheet.paste(Image.fromarray(img), (x, y + head_h))
        y += cell[1] + head_h + pad
    fn = out / f"{label.replace(' ', '_')}_karsilastirma.jpg"
    sheet.save(fn, quality=90)
    print(json.dumps({"file": str(fn), "diff_pct": {n: round(s, 2) for n, s in stats},
                      "before": {"errors_px": ma.get("errors_px"), "total": ma["timings"].get("total"),
                                 "warnings": ma.get("warnings"), "budget": ma.get("budget")},
                      "after": {"errors_px": mb.get("errors_px"), "total": mb["timings"].get("total"),
                                "warnings": mb.get("warnings"), "budget": mb.get("budget")}},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
