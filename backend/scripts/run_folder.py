"""Bir klasördeki fotoğraflarla uçtan uca çalıştırır (sunucusuz).

Kullanım (backend klasöründen):
    python scripts/run_folder.py ../samples/kisi1 [--mode fast] [--repeat 2]
Çıktı: ../out/run/<klasör adı>/ (head.glb, meta.json, overlays/) — yüz içerir, commit ETMEYİN.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nose3d import config  # noqa: E402
from nose3d.landmarks import SLOTS  # noqa: E402
from nose3d.pipeline import Engine, UserError  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--mode", default="full", choices=["full", "fast"])
    ap.add_argument("--repeat", type=int, default=2, help="ilk çalıştırma ısınma sayılır; sonuncunun süresi raporlanır")
    args = ap.parse_args()
    folder = Path(args.folder)
    inputs = {}
    for slot in SLOTS:
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            if (folder / f"{slot}{ext}").exists():
                inputs[slot] = folder / f"{slot}{ext}"
                break
    for ext in (".mp4", ".mov", ".m4v", ".MP4", ".MOV"):
        if (folder / f"video{ext}").exists():
            inputs["video"] = folder / f"video{ext}"
            break
    print("girdiler:", {k: v.name for k, v in inputs.items()})
    eng = Engine()
    out = config.OUT_DIR / "run" / folder.name
    meta = None
    for i in range(args.repeat):
        try:
            meta = eng.reconstruct(inputs, out, mode=args.mode, save_overlays=(i == args.repeat - 1))
        except UserError as e:
            print("KULLANICI HATASI:", e.messages)
            sys.exit(2)
        print(f"çalıştırma {i + 1}: toplam {meta['timings']['total']:.2f} sn")
    summary = {k: meta.get(k) for k in ("mode_used", "timings", "warnings", "errors_px", "yaw", "n_verts_glb",
                                        "textured", "texture_coverage")}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"Çıktılar: {out}  (overlays/ klasöründeki görüntülere bakın)")


if __name__ == "__main__":
    main()
