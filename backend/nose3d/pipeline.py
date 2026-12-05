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
from .landmarks import EYE_MP_IDX, NOSE_MP_IDX, REQUIRED, SLOT_TR, analyze_set, draw_overlay, load_image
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
                     "masks": sorted(self.masks.keys()), "landmarks": int(len(self.emb.mp_idx)),
                     "eye_landmarks": int(sum(int(i) in EYE_MP_IDX for i in self.emb.mp_idx)),
                     "nose_landmarks": int(sum(int(i) in NOSE_MP_IDX for i in self.emb.mp_idx))}
        print(f"Engine hazır ({time.time() - t:.1f} sn): {self.info}")
        # MediaPipe modelini şimdiden yükle (ilk istekte gecikme olmasın)
        from .landmarks import get_landmarker

        get_landmarker()
        # Segmentasyon modelini de şimdiden yükle (ilk istekte indirme/derleme gecikmesi olmasın)
        try:
            from .segment import get_segmenter

            get_segmenter()
        except Exception as e:  # segmentasyon yoksa tam mod profil adımı atlanır
            print("Segmentasyon modeli yüklenemedi:", repr(e))

    def reconstruct(self, inputs: dict[str, Path], job_dir: Path, mode: str = "full",
                    save_overlays: bool = False) -> dict:
        with self.lock:
            try:
                return self._reconstruct(inputs, Path(job_dir), mode, save_overlays)
            except UserError:
                raise
            except Exception:
                # Sigorta: tam mod beklenmedik bir yerde (fit, alt bölümleme, dışa aktarma…) patlarsa hızlı modla
                # yeniden üret — asla sıfır çıktı verme
                import traceback

                traceback.print_exc()
                if mode == "fast":
                    raise
                meta = self._reconstruct(inputs, Path(job_dir), "fast", save_overlays)
                meta.setdefault("warnings", []).append("Tam kalite başarısız oldu; hızlı modla üretildi.")
                return meta

    def _reconstruct(self, inputs, job_dir, mode, save_overlays):
        t0 = time.time()
        timings: dict[str, float] = {}
        warnings: list[str] = []

        video_path = inputs.get("video")
        missing = [SLOT_TR[s] for s in REQUIRED if s not in inputs]
        # Video varsa eksik ön fotoğrafı videodan tamamlayabiliriz; yoksa zorunlu üçlü şart
        if missing and not (video_path and missing == [SLOT_TR["front"]]):
            raise UserError([f"Eksik fotoğraf: {', '.join(missing)}."])

        images_hi = {}
        for slot, p in inputs.items():
            if slot not in SLOT_TR:
                continue
            try:
                images_hi[slot] = load_image(p, long_side=config.TEX_IMAGE_LONG_SIDE)
            except Exception:
                raise UserError([f"{SLOT_TR[slot]}: Fotoğraf açılamadı. JPG veya PNG olarak yeniden yükleyin."])
        images = {}
        for slot, im in images_hi.items():
            h, w = im.shape[:2]
            s_ = config.IMAGE_LONG_SIDE / max(h, w)
            images[slot] = cv2.resize(im, (round(w * s_), round(h * s_)), interpolation=cv2.INTER_AREA) if s_ < 1 else im
        timings["load"] = time.time() - t0

        t = time.time()
        views, notes = analyze_set(images)
        for slot, v in views.items():
            v.image_hi = images_hi.get(slot)
        timings["landmarks"] = time.time() - t
        warnings += notes
        for v in views.values():
            warnings += v.warnings

        # Video: ek açılar (+5 bonus) ve gerekirse ön kare
        video_views = []
        if video_path:
            t = time.time()
            try:
                from .video import select_video_views

                photo_yaws = [v.yaw for v in views.values() if v.lmk is not None]
                pick = select_video_views(video_path, photo_yaws)
                video_views = pick.views
                front = views.get("front")
                if (front is None or front.lmk is None) and pick.front is not None:
                    pick.front.slot = "front"
                    pick.front.weight = 1.0
                    views["front"] = pick.front
                    warnings = [w for w in warnings if not w.startswith(SLOT_TR["front"])]
                    warnings.append("Ön fotoğraf videodan alındı.")
                    video_views = [v for v in video_views if abs(v.yaw - pick.front.yaw) >= 10]
                timings["video"] = time.time() - t
            except Exception as e:  # video sorunlu olsa da fotoğraflarla devam
                print("VİDEO HATASI:", repr(e))
                warnings.append("Video işlenemedi; yalnız fotoğraflar kullanıldı.")

        no_face = [SLOT_TR[s] for s in REQUIRED if s in views and views[s].lmk is None]
        if "front" not in views:
            no_face.insert(0, SLOT_TR["front"])
        if no_face:
            raise UserError([f"{n}: Yüz bulunamadı. Yüzün net göründüğü, iyi ışıklı bir fotoğraf yükleyin."
                             for n in no_face])
        fit_views = [v for v in views.values() if v.lmk is not None] + video_views
        if "bottom" in views and views["bottom"].lmk is None:
            warnings.append("Alttan fotoğrafta yüz bulunamadı; bu fotoğraf kullanılmadı (çeneyi biraz daha az kaldırın).")

        t = time.time()
        fit = fit_fast(fit_views, self.flame, self.emb)
        timings["fit"] = time.time() - t

        # Profil fotoğrafları (±90°): yüz noktası olmadığından siluetle kullanılır (tam mod)
        profile_views = []
        mode_used = "fast"
        profile_err: dict[str, float] = {}
        if mode == "full":
            t = time.time()
            try:
                from .fit_profile import ProfileView, refine_with_profiles
                from .segment import profile_edge

                for slot in ("right90", "left90"):
                    v = views.get(slot)
                    if v is None or v.lmk is not None:
                        continue
                    edge = profile_edge(v.image, image_hi=v.image_hi)
                    if edge is None:
                        warnings.append(f"{SLOT_TR[slot]}: Profil çizgisi çıkarılamadı; bu fotoğraf kullanılmadı.")
                        continue
                    pv = ProfileView(slot=slot, image=v.image, edge=edge)
                    pv.image_hi = v.image_hi
                    profile_views.append(pv)
                timings["segment"] = time.time() - t
                # tam modda her zaman (profil yoksa da burun/göz kapağı ince ayarı landmark'larla yapılır)
                t = time.time()
                ref = refine_with_profiles(fit, fit_views, profile_views, self.flame, self.emb, self.masks)
                fit = ref.fit
                profile_err = ref.profile_err_px
                mode_used = "full"
                timings["refine"] = time.time() - t
            except Exception as e:  # tam mod başarısızsa hızlı mod sonucu teslim edilir
                import traceback

                traceback.print_exc()
                print("TAM MOD HATASI:", repr(e))
                profile_views = []

        # Metrik ölçek kontrolü (iris ~11,7 mm). Yalnız %10'dan büyük sapmada düzelt (iris ölçümü gürültülü)
        scale_info = {"iris_mm": None, "scale": 1.0, "n": 0, "applied": False}
        try:
            from .scale import apply_scale, iris_scale

            scale_info.update(iris_scale(fit_views, fit.cameras, fit.verts, self.masks))
            s = scale_info["scale"]
            if scale_info["n"] >= 3 and abs(s - 1.0) > 0.10:
                s = float(np.clip(s, 0.8, 1.25))
                fit.verts, fit.cameras = apply_scale(fit.verts, fit.cameras, s)
                scale_info["applied"] = True
                scale_info["scale"] = s
        except Exception as e:
            print("ÖLÇEK KONTROLÜ HATASI:", repr(e))

        # Segmentasyon (saç hacmi ve doku maskesi için) — her görünüm bir kez
        hair_info: dict = {"applied": False}
        t = time.time()
        try:
            from .segment import segment

            for v in fit_views:
                if getattr(v, "seg", None) is None:
                    v.seg = segment(v.image)
            for pv in profile_views:
                pv.seg = pv.edge.mask
        except Exception as e:
            print("SEGMENTASYON HATASI:", repr(e))
        timings["segment_all"] = time.time() - t

        # Fotometrik ince ayar: kafayı her fotoğrafın açısından gölgeli render edip fotoğrafla karşılaştırarak yüz
        # şeklini (burun sırtı, uç/kanat, yanak, göz çukuru) düzelt. Başarısız/kötüleşirse girdi aynen korunur.
        photo_info = {"ok": False, "reason": "kapalı"}
        use_photo = config.PHOTOMETRIC if getattr(self, "photometric_override", None) is None \
            else self.photometric_override
        if use_photo and mode == "full" and self.uv is not None:
            t = time.time()
            try:
                from .photometric import refine_photometric

                new_v, photo_info = refine_photometric(
                    fit.verts, self.flame.faces.cpu().numpy(), self.uv, fit_views + profile_views, fit.cameras,
                    self.masks, self.emb, self.device, iters=config.PHOTOMETRIC_ITERS, log=print)
                if photo_info.get("ok"):
                    fit.verts = np.asarray(new_v, np.float32)
            except Exception as e:
                photo_info = {"ok": False, "reason": repr(e)[:200]}
            timings["photometric"] = time.time() - t

        # Kulaklar: FLAME kulağını fotoğraftaki gerçek kulağın yerine/boyutuna taşı (çift kulak hayaletini önler)
        ear_info = {"applied": False}
        if config.EAR_FIT and mode == "full":
            t = time.time()
            try:
                from .ear_fit import fit_ears

                new_v, ear_info = fit_ears(fit.verts, self.flame.faces.cpu().numpy(), fit_views + profile_views,
                                           fit.cameras, self.masks, log=print)
                fit.verts = np.asarray(new_v, np.float32)
            except Exception as e:
                ear_info = {"applied": False, "error": repr(e)}
            timings["ears"] = time.time() - t

        # Saç hacmi: kafa derisini fotoğraflardaki saç siluetine kadar dışarı it (yüz bölgesi sabit)
        if config.HAIR and mode == "full":
            t = time.time()
            try:
                from .hair import apply_hair, estimate_hair

                faces_np0 = self.flame.faces.cpu().numpy()
                hr = estimate_hair(fit.verts, faces_np0, fit_views + profile_views, fit.cameras, self.masks)
                if hr.n_samples >= 30:
                    fit.verts = apply_hair(fit.verts, faces_np0, hr.offsets).astype(np.float32)
                    hair_info = {"applied": True, "n_samples": hr.n_samples, "median_mm": round(hr.median_mm, 1),
                                 "max_mm": round(float(hr.offsets.max()) * 1000, 1)}
                else:
                    hair_info = {"applied": False, "n_samples": hr.n_samples}
            except Exception as e:
                import traceback

                traceback.print_exc()
                print("SAÇ HATASI:", repr(e))
            timings["hair"] = time.time() - t

        texture = None
        coverage: dict[str, float] = {}
        if self.raster is not None:
            t = time.time()
            try:
                from PIL import Image

                from .texture import bake_texture

                # Hizası daha kötü olan görünümler dokuya daha az katılsın (hayalet/çift görüntüyü azaltır)
                errs = dict(fit.errors_px)
                errs.update(profile_err)
                for v in fit_views + profile_views:
                    e = errs.get(v.slot)
                    if e is not None and np.isfinite(e):
                        v.weight = float(getattr(v, "weight", 1.0)) / (1.0 + (e / 5.0) ** 2)
                tex = bake_texture(fit.verts, self.flame.faces.cpu().numpy(), self.uv, fit_views + profile_views,
                                   fit.cameras, masks=self.masks,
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
        faces_np = self.flame.faces.cpu().numpy()
        uv_exp = self.uv
        try:  # dudak arasındaki deliği kapat (zemin beyaz çizgi olarak görünmesin)
            from .flame import UVLayout as _UVL
            from .mouth import close_mouth

            f2, ft2 = close_mouth(fit.verts, faces_np, None if self.uv is None else self.uv.ft, self.masks.get("lips"))
            if len(f2) > len(faces_np):
                faces_np = f2
                if self.uv is not None:
                    uv_exp = _UVL(self.uv.vt, ft2)
        except Exception as e:
            print("AĞIZ KAPATMA HATASI:", repr(e))
        subdiv_file = job_dir / "subdiv.json"
        if config.SUBDIV and uv_exp is not None and len(uv_exp.ft) == len(faces_np):
            # Pürüzsüz yüzey/siluet: 1 seviye Loop alt bölümleme (~4x üçgen). Arayüz burun araçlarını FLAME noktalarında
            # hesaplar; yeni (kenar) noktalara iki ebeveynin ortalamasıyla taşır → subdiv.json
            from .flame import UVLayout
            from .subdivide import loop_subdivide

            try:
                sd = loop_subdivide(fit.verts, faces_np, uv_exp.vt, uv_exp.ft)
                vmap = export_glb(job_dir / "head.glb", sd.verts, sd.faces, uv=UVLayout(sd.vt, sd.ft),
                                  texture=texture)
                subdiv_file.write_text(json.dumps({"n_base": int(len(fit.verts)),
                                                   "parents": sd.parents.reshape(-1).astype(int).tolist()}))
            except Exception as e:  # alt bölümleme başarısızsa düz FLAME mesh ile dışa aktar
                print("ALT BÖLÜMLEME HATASI:", repr(e))
                vmap = export_glb(job_dir / "head.glb", fit.verts, faces_np, uv=uv_exp, texture=texture)
                subdiv_file.unlink(missing_ok=True)
        else:
            vmap = export_glb(job_dir / "head.glb", fit.verts, faces_np, uv=uv_exp, texture=texture)
            subdiv_file.unlink(missing_ok=True)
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
            self._save_overlays({v.slot: v for v in fit_views + profile_views}, fit, job_dir / "overlays")

        timings["total"] = time.time() - t0
        meta = {
            "mode_used": mode_used,
            "timings": {k: round(v, 3) for k, v in timings.items()},
            "warnings": warnings,
            "errors_px": {k: round(v, 2) for k, v in fit.errors_px.items()},
            "profile_err_px": {k: round(v, 2) for k, v in profile_err.items()},
            "texture_coverage": {k: round(v, 3) for k, v in coverage.items()},
            "textured": texture is not None,
            "yaw": {v.slot: round(v.yaw, 1) for v in fit_views},
            "video_views": len(video_views),
            "scale_check": scale_info,
            "hair": hair_info,
            "ears": ear_info,
            "photometric": photo_info,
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
        mid = None
        for slot, view in views.items():
            if slot not in fit.cameras:
                continue
            if hasattr(view, "edge"):  # profil görünümü: siluet kenarı (yeşil) + model orta hattı (mor)
                from .fit_profile import midline_indices
                from .segment import draw_edge

                if mid is None:
                    mid = midline_indices(fit.verts, self.masks)
                img = draw_edge(view.image, view.edge, project_points(fit.verts[mid], fit.cameras[slot]))
                cv2.imwrite(str(out / f"{slot}.jpg"), img)
                continue
            pts = project_points(lm, fit.cameras[slot])
            img = draw_overlay(view, pts)
            # Mesh kenarlarını da çiz (şekil uyumu gözle görülsün)
            vp = project_points(fit.verts, fit.cameras[slot]).astype(np.int32)
            for a, b in self.flame.faces.cpu().numpy()[::6, :2]:
                cv2.line(img, tuple(vp[a]), tuple(vp[b]), (255, 160, 60), 1)
            cv2.imwrite(str(out / f"{slot}.jpg"), img)
