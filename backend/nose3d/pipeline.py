"""Uçtan uca akış: fotoğraflar → dokulu/gri FLAME kafa (GLB) + meta. Modeller bir kez yüklenir (Engine)."""
from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config
from .fit_fast import fit_fast, project_points
from .flame import FLAME, landmarks_3d, load_masks, load_mediapipe_embedding, load_model_arrays, load_uv
from .landmarks import REQUIRED, SLOT_TR, analyze_set, draw_overlay, load_image
from .mesh_io import export_glb


class UserError(Exception):
    """Kullanıcıya gösterilecek (Türkçe) hata."""

    def __init__(self, messages: list[str]):
        super().__init__("; ".join(messages))
        self.messages = messages


class Engine:
    def __init__(self, arrays: dict | None = None, emb=None, uv=None, masks=None):
        t = time.time()
        self.device = config.device()
        self.flame = FLAME(arrays if arrays is not None else load_model_arrays()).to(self.device)
        self.emb = emb if emb is not None else load_mediapipe_embedding()
        self.uv = uv if uv is not None else load_uv()
        self.masks = masks if masks is not None else load_masks()
        self.lock = threading.Lock()
        self.raster = None
        if self.uv is not None and len(self.uv.ft) == len(self.flame.faces):
            from .texture import rasterize_uv

            t_r = time.time()
            self.raster = rasterize_uv(self.uv)
            print(f"UV rasterizasyonu hazır ({time.time() - t_r:.1f} sn, {self.raster.size}px)")
        gpu = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu"
        self.info = {"device": str(self.device), "gpu": gpu, "uv": self.uv is not None,
                     "masks": sorted(self.masks.keys()), "landmarks": int(len(self.emb.mp_idx))}
        print(f"Engine hazır ({time.time() - t:.1f} sn): {self.info}")
        # MediaPipe modelini şimdiden yükle (ilk istekte gecikme olmasın)
        from .landmarks import get_landmarker

        get_landmarker()

    def reconstruct(self, inputs: dict[str, Path], job_dir: Path, mode: str = "full",
                    save_overlays: bool = False) -> dict:
        with self.lock:
            return self._reconstruct(inputs, Path(job_dir), mode, save_overlays)

    def _reconstruct(self, inputs, job_dir, mode, save_overlays):
        t0 = time.time()
        timings: dict[str, float] = {}
        warnings: list[str] = []

        missing = [SLOT_TR[s] for s in REQUIRED if s not in inputs]
        if missing:
            raise UserError([f"Eksik fotoğraf: {', '.join(missing)}."])

        images = {slot: load_image(p) for slot, p in inputs.items() if slot in SLOT_TR}
        timings["load"] = time.time() - t0

        t = time.time()
        views, notes = analyze_set(images)
        timings["landmarks"] = time.time() - t
        warnings += notes
        for v in views.values():
            warnings += v.warnings
        no_face = [SLOT_TR[s] for s in REQUIRED if views[s].lmk is None]
        if no_face:
            raise UserError([f"{n}: Yüz bulunamadı. Yüzün net göründüğü, iyi ışıklı bir fotoğraf yükleyin."
                             for n in no_face])

        t = time.time()
        fit = fit_fast(list(views.values()), self.flame, self.emb)
        timings["fit"] = time.time() - t

        mode_used = "fast"
        if mode == "full":
            # Görev 6–7 (doku, siluet, burun kontürü) eklenince burada çalışacak; hata olursa hızlı mod sonucu kalır.
            pass

        texture = None
        coverage: dict[str, float] = {}
        if self.raster is not None:
            t = time.time()
            try:
                from PIL import Image

                from .texture import bake_texture

                tex = bake_texture(fit.verts, self.flame.faces.cpu().numpy(), self.uv,
                                   [v for v in views.values() if v.lmk is not None], fit.cameras,
                                   raster=self.raster, device=self.device)
                texture = Image.fromarray(tex.image)
                coverage = tex.coverage
            except Exception as e:  # doku başarısız olsa da gri model teslim edilir
                warnings.append("Doku oluşturulamadı; model dokusuz gösteriliyor.")
                print("DOKU HATASI:", repr(e))
            timings["texture"] = time.time() - t
        else:
            warnings.append("UV haritası bulunamadı; model dokusuz.")

        t = time.time()
        job_dir.mkdir(parents=True, exist_ok=True)
        if texture is not None and save_overlays:
            texture.save(job_dir / "texture.png")
        vmap = export_glb(job_dir / "head.glb", fit.verts, self.flame.faces.cpu().numpy(), uv=self.uv,
                          texture=texture)
        (job_dir / "vmap.json").write_text(json.dumps(vmap.tolist()))
        # Burun bölgesi: elle hazırlanmış dosya varsa o, yoksa FLAME'in "nose" maskesi (arayüz araçları bunu kullanır)
        regions: dict = {}
        if config.REGIONS_FILE.exists():
            regions = json.loads(config.REGIONS_FILE.read_text())
        if "nose_mask" not in regions and "nose" in self.masks:
            regions["nose_mask"] = self.masks["nose"].tolist()
        (job_dir / "regions.json").write_text(json.dumps(regions))
        timings["export"] = time.time() - t

        if save_overlays:
            self._save_overlays(views, fit, job_dir / "overlays")

        timings["total"] = time.time() - t0
        meta = {
            "mode_used": mode_used,
            "timings": {k: round(v, 3) for k, v in timings.items()},
            "warnings": warnings,
            "errors_px": {k: round(v, 2) for k, v in fit.errors_px.items()},
            "texture_coverage": {k: round(v, 3) for k, v in coverage.items()},
            "textured": texture is not None,
            "yaw": {s: round(v.yaw, 1) for s, v in views.items() if v.lmk is not None},
            "shape": fit.shape.tolist(),
            "expr": fit.expr.tolist(),
            "jaw": fit.jaw.tolist(),
            "cameras": fit.cameras,
            "n_verts_glb": int(len(vmap)),
        }
        (job_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        return meta

    def _save_overlays(self, views, fit, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            v = torch.as_tensor(fit.verts, device=self.device)[None]
            lm = landmarks_3d(v, self.flame.faces, torch.as_tensor(self.emb.face_idx, device=self.device),
                              torch.as_tensor(self.emb.bary, device=self.device))[0].cpu().numpy()
        for slot, view in views.items():
            if slot not in fit.cameras:
                continue
            pts = project_points(lm, fit.cameras[slot])
            img = draw_overlay(view, pts)
            # Mesh kenarlarını da çiz (şekil uyumu gözle görülsün)
            vp = project_points(fit.verts, fit.cameras[slot]).astype(np.int32)
            for a, b in self.flame.faces.cpu().numpy()[::6, :2]:
                cv2.line(img, tuple(vp[a]), tuple(vp[b]), (255, 160, 60), 1)
            cv2.imwrite(str(out / f"{slot}.jpg"), img)
