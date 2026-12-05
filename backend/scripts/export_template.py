"""FLAME şablon kafasını GLB olarak dışa aktarır ve varlıkları kontrol eder.

Kullanım (backend klasöründen):  python scripts/export_template.py
Çıktı: ../out/template.glb (yüz içermez; ön uç geliştirme için kullanılabilir)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from nose3d import config  # noqa: E402
from nose3d.flame import FLAME, find_model_file, load_masks, load_mediapipe_embedding, load_uv  # noqa: E402
from nose3d.mesh_io import export_glb  # noqa: E402


def main():
    model_file = find_model_file()
    print("FLAME modeli:", model_file)
    flame = FLAME()
    v = flame().detach().cpu().numpy()[0]
    f = flame.faces.cpu().numpy()
    print(f"vertex={len(v)} üçgen={len(f)} n_shape={flame.n_shape} n_expr={flame.n_expr}")
    ext = v.max(0) - v.min(0)
    print(f"boyut (m): genişlik={ext[0]:.3f} yükseklik={ext[1]:.3f} derinlik={ext[2]:.3f}")
    nose_tip = v[np.argmax(v[:, 2])]
    print("en önde nokta (burun ucu olmalı):", np.round(nose_tip, 4))
    masks = load_masks()
    print("maskeler:", {k: len(i) for k, i in masks.items()})
    emb = load_mediapipe_embedding()
    print("MediaPipe gömmesi:", len(emb.mp_idx), "nokta; ilk 10 MediaPipe indeksi:", emb.mp_idx[:10].tolist())
    uv = load_uv()
    print("UV:", "yok" if uv is None else f"vt={uv.vt.shape} ft={uv.ft.shape}")
    out = config.OUT_DIR / "template.glb"
    vmap = export_glb(out, v, f, uv=uv)
    print(f"yazıldı: {out} ({out.stat().st_size / 1e6:.2f} MB, GLB vertex={len(vmap)})")
    if "nose" in masks:
        nm = masks["nose"]
        print(f"burun maskesi: {len(nm)} vertex, burun ucu maskede mi: {int(np.argmax(v[:, 2])) in set(nm.tolist())}")


if __name__ == "__main__":
    main()
