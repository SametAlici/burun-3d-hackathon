"""Karışık adlı fotoğrafları (ör. WhatsApp zip'i) açılarına göre front/right45/left45 + video olarak adlandırır.

Kullanım (backend klasöründen):
    python scripts/prepare_samples.py "/mnt/c/nose_foto/WhatsApp Unknown ....zip" ../samples/kisi1
    python scripts/prepare_samples.py /mnt/c/nose_foto/kisi1_karisik ../samples/kisi1

Kurallar (tıbbi standart): sağ = kişinin sağ yanı kameraya dönük, burun görüntüde sağa bakar (bizim yaw < 0).
Yüz bulunamayan fotoğraflar (arka, tam profil) ve çok eğik olanlar (alttan) atlanır.
Ön fotoğraf yoksa uyarır: pipeline, video varsa ön kareyi videodan alır.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d.landmarks import analyze, load_image  # noqa: E402

IMG = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
VID = {".mp4", ".mov", ".m4v", ".3gp"}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    tmp = None
    if src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp())
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        src = tmp
    files = sorted(p for p in src.rglob("*") if p.is_file() and not p.name.startswith("."))
    rows = []
    for p in files:
        if p.suffix.lower() in IMG:
            v = analyze("x", load_image(p))
            rows.append((p, v))
    print(f"{'dosya':45s} {'yüz':>4s} {'yaw':>7s} {'pitch':>6s} {'netlik':>7s}")
    for p, v in rows:
        print(f"{p.name[-45:]:45s} {'var' if v.lmk is not None else 'YOK':>4s} {v.yaw:+7.1f} {v.pitch:+6.1f} {v.sharpness:7.1f}")
    usable = [(p, v) for p, v in rows if v.lmk is not None and abs(v.pitch) <= 25]
    chosen: dict[str, Path] = {}
    fronts = [(p, v) for p, v in usable if abs(v.yaw) < 15]
    if fronts:
        chosen["front"] = min(fronts, key=lambda pv: abs(pv[1].yaw) - 0.01 * pv[1].sharpness)[0]
    rights = [(p, v) for p, v in usable if -70 <= v.yaw <= -15]
    if rights:
        chosen["right45"] = min(rights, key=lambda pv: abs(pv[1].yaw + 45))[0]
    lefts = [(p, v) for p, v in usable if 15 <= v.yaw <= 70]
    if lefts:
        chosen["left45"] = min(lefts, key=lambda pv: abs(pv[1].yaw - 45))[0]
    bottoms = [(p, v) for p, v in rows if v.lmk is not None and v.pitch < -25]
    if bottoms:
        chosen["bottom"] = min(bottoms, key=lambda pv: pv[1].pitch)[0]
    for slot, p in chosen.items():
        shutil.copy(p, dst / f"{slot}{p.suffix.lower() if p.suffix.lower() != '.jpeg' else '.jpg'}")
        print(f"→ {slot:8s} = {p.name}")
    vids = [p for p in files if p.suffix.lower() in VID]
    if vids:
        shutil.copy(vids[0], dst / f"video{vids[0].suffix.lower()}")
        print(f"→ video    = {vids[0].name}")
    skipped = [p.name for p, v in rows if p not in chosen.values()]
    if skipped:
        print("atlanan (yüz yok / alttan / fazlalık):", ", ".join(skipped))
    for slot in ("front", "right45", "left45"):
        if slot not in chosen:
            extra = " (video var: ön kare videodan alınacak)" if slot == "front" and vids else ""
            print(f"UYARI: {slot} bulunamadı{extra}")
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print("hazır:", dst)


if __name__ == "__main__":
    main()
