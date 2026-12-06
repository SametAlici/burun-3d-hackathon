"""Uçtan uca akış: fotoğraflar → dokulu/gri FLAME kafa (GLB) + meta. Modeller bir kez yüklenir (Engine)."""
from __future__ import annotations

import json
import shutil
import threading
import time
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

from . import config
from .fit_fast import fit_fast, project_points
from .flame import FLAME, landmarks_3d, load_masks, load_mediapipe_embedding, load_model_arrays, load_uv
from .landmarks import EYE_MP_IDX, NOSE_MP_IDX, REQUIRED, SLOT_TR, View, analyze_set, draw_overlay, load_image
from .mesh_io import export_glb

MAX_EXTRA_VIEWS = 12
EXTRA_DUP_DEG = 4.0
EXTRA_FRONT_MAX_YAW = 15.0


def _extra_label(slot: str) -> str:
    """'extra_3' → 'Ek fotoğraf 3'."""
    if slot.startswith("extra_"):
        return f"Ek fotoğraf {slot.split('_', 1)[1]}"
    return SLOT_TR.get(slot, slot)


def _extra_sort_key(name: str) -> tuple[int, str]:
    if name.startswith("extra_"):
        tail = name.split("_", 1)[1]
        if tail.isdigit():
            return (int(tail), name)
    return (10**9, name)


def _format_extra_warnings(slot: str, view_warnings: list[str]) -> list[str]:
    label = _extra_label(slot)
    prefix = f"{slot}:"
    return [f"{label}:{w[len(prefix):]}" if w.startswith(prefix) else w for w in view_warnings]


def filter_duplicate_extra_views(
    existing_views: list[View],
    extra_views: list[View],
    dup_deg: float = EXTRA_DUP_DEG,
) -> list[View]:
    """Mevcut landmark'lı bir görünüme yaw ve pitch ≤ dup_deg içinde ve netliği daha düşük/eşit ek fotoğrafları eler."""
    base = [v for v in existing_views if v.lmk is not None]
    indexed = [(i, v) for i, v in enumerate(extra_views) if v.lmk is not None]
    # Aynı açıdaki iki ek fotoğraftan en neti kalsın diye yüksek netlikten düşüğe sırala
    indexed.sort(key=lambda iv: (-float(iv[1].sharpness), iv[0]))
    kept_indexed: list[tuple[int, View]] = []
    for i, cand in indexed:
        is_dup = False
        for ref in base:
            if (
                abs(cand.yaw - ref.yaw) <= dup_deg
                and abs(cand.pitch - ref.pitch) <= dup_deg
                and cand.sharpness <= ref.sharpness
            ):
                is_dup = True
                break
        if not is_dup:
            for _, ref in kept_indexed:
                if (
                    abs(cand.yaw - ref.yaw) <= dup_deg
                    and abs(cand.pitch - ref.pitch) <= dup_deg
                    and cand.sharpness <= ref.sharpness
                ):
                    is_dup = True
                    break
        if not is_dup:
            kept_indexed.append((i, cand))
    kept_indexed.sort(key=lambda iv: iv[0])
    return [v for _, v in kept_indexed]


def assign_extra_landmark_views(
    slot_views: dict[str, View],
    extra_views: list[View],
    dup_deg: float = EXTRA_DUP_DEG,
    front_max_yaw: float = EXTRA_FRONT_MAX_YAW,
) -> tuple[View | None, list[View], list[View], list[dict[str, Any]], list[str]]:
    """Ek fotoğrafların landmark'lı olanlarını ön-yedek veya ek fit görünümü olarak sınıflandırır.

    Dönüş: (front_replacement, accepted_extra_lmk, faceless_extras, extra_meta, warnings)
    """
    lmk_extras = [v for v in extra_views if v.lmk is not None]
    faceless_extras = [v for v in extra_views if v.lmk is None]
    extra_meta: list[dict[str, Any]] = []
    warnings: list[str] = []

    front_replacement: View | None = None
    front_orig_slot: str | None = None
    cur_front = slot_views.get("front")
    if cur_front is None or cur_front.lmk is None:
        front_cands = [v for v in lmk_extras if abs(v.yaw) < front_max_yaw]
        if front_cands:
            best = max(front_cands, key=lambda v: float(v.sharpness) - 4.0 * abs(float(v.yaw)))
            front_orig_slot = best.slot
            front_replacement = dc_replace(best, slot="front", weight=1.0)
            extra_meta.append({
                "name": front_orig_slot,
                "used_as": "front",
                "yaw": round(float(best.yaw), 1),
                "pitch": round(float(best.pitch), 1),
            })
            warnings.append(f"Ön fotoğraf ek fotoğraftan ({_extra_label(front_orig_slot)}) alındı.")
            warnings.extend(_format_extra_warnings(front_orig_slot, best.warnings))

    existing_lmk = [v for s, v in slot_views.items() if v.lmk is not None and not (front_replacement is not None and s == "front")]
    if front_replacement is not None:
        existing_lmk.append(front_replacement)

    remaining_lmk = [v for v in lmk_extras if v.slot != front_orig_slot]
    accepted_extra_lmk = filter_duplicate_extra_views(existing_lmk, remaining_lmk, dup_deg=dup_deg)
    for v in accepted_extra_lmk:
        extra_meta.append({
            "name": v.slot,
            "used_as": "fit",
            "yaw": round(float(v.yaw), 1),
            "pitch": round(float(v.pitch), 1),
        })
        warnings.extend(_format_extra_warnings(v.slot, v.warnings))

    return front_replacement, accepted_extra_lmk, faceless_extras, extra_meta, warnings


def assign_extra_profile_views(
    faceless_extras: list[View],
    occupied_profiles: set[str],
    profile_edge_fn: Callable[..., Any],
) -> tuple[list[tuple[str, View, Any]], list[dict[str, Any]], list[str]]:
    """Yüz noktası bulunamayan ek fotoğrafları segmentasyon + profile_edge ile boş profil slotlarına atar.

    facing > 0 → right90, facing < 0 → left90. Boş slot yoksa veya yön belirlenemezse uyarı verir.
    """
    occupied = set(occupied_profiles)
    assigned: list[tuple[str, View, Any]] = []
    extra_meta: list[dict[str, Any]] = []
    warnings: list[str] = []
    for v in faceless_extras:
        edge = None
        try:
            edge = profile_edge_fn(v.image, image_hi=v.image_hi)
        except Exception:
            edge = None
        facing = getattr(edge, "facing", 0) if edge is not None else 0
        target_slot = "right90" if facing > 0 else "left90" if facing < 0 else None
        if target_slot is not None and target_slot not in occupied:
            occupied.add(target_slot)
            assigned.append((target_slot, v, edge))
            extra_meta.append({
                "name": v.slot,
                "used_as": target_slot,
                "yaw": 90.0 if target_slot == "right90" else -90.0,
                "pitch": 0.0,
            })
        else:
            warnings.append(f"{_extra_label(v.slot)}: yüz bulunamadı; kullanılmadı.")
    return assigned, extra_meta, warnings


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
        self.region_mat = None
        self.region_mat_png = None
        if self.uv is not None and len(self.uv.ft) == len(self.flame.faces):
            from .texture import rasterize_uv

            t_r = time.time()
            self.raster = rasterize_uv(self.uv)
            print(f"UV rasterizasyonu hazır ({time.time() - t_r:.1f} sn, {self.raster.size}px)")
        try:
            if self.uv is not None:
                import io
                from PIL import Image
                from .flame import UVLayout
                from .texture import build_region_mat_map

                material_uv = UVLayout(self.uv.vt, self.uv.ft, self.flame.faces.cpu().numpy())
                self.region_mat = build_region_mat_map(material_uv, self.masks)
                if self.region_mat is not None:
                    encoded = io.BytesIO()
                    Image.fromarray(self.region_mat).save(encoded, format="PNG")
                    self.region_mat_png = encoded.getvalue()
        except Exception as e:
            print("BÖLGE MALZEME HARİTASI OLUŞTURULAMADI:", repr(e))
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

    def reconstruct(self, inputs: dict[str, Path | list[Path]], job_dir: Path, mode: str = "full",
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
        # Süre bütçesi: tam mod yavaşlarsa hızlı moda DÜŞMEZ — ağır ince ayarlar kısaltılır/atlanır, doku her zaman yapılır
        budget_s = float(config.TIME_BUDGET_S)
        budget = {"budget_s": budget_s, "truncated": [], "skipped": []}
        refine_deadline = t0 + 0.55 * budget_s         # profil/şekil ince ayarı en geç burada biter
        photo_start_max = t0 + 0.60 * budget_s         # fotometrik ince ayar bundan sonra başlamaz

        video_path = inputs.get("video")
        raw_extra = inputs.get("extra")
        if isinstance(raw_extra, (list, tuple)):
            extra_paths: list[Path] = [p for p in raw_extra if p is not None]
        elif raw_extra is not None:
            extra_paths = [raw_extra]
        else:
            extra_paths = []
        if len(extra_paths) > MAX_EXTRA_VIEWS:
            dropped = len(extra_paths) - MAX_EXTRA_VIEWS
            extra_paths = extra_paths[:MAX_EXTRA_VIEWS]
            warnings.append(f"En fazla {MAX_EXTRA_VIEWS} ek fotoğraf kullanılabilir; {dropped} fotoğraf atlandı.")

        missing = [SLOT_TR[s] for s in REQUIRED if s not in inputs]
        # Video varsa eksik ön/çapraz fotoğraflar videodan tamamlanır (yalnız videodan üretim);
        # yalnız ek fotoğraf varsa yalnız ön fotoğraf tamamlanabilir; ikisi de yoksa zorunlu üçlü şart
        if missing and not video_path and not (extra_paths and missing == [SLOT_TR["front"]]):
            raise UserError([f"Eksik fotoğraf: {', '.join(missing)}."])

        images_hi = {}
        for slot, p in inputs.items():
            if slot not in SLOT_TR:
                continue
            try:
                images_hi[slot] = load_image(p, long_side=config.TEX_IMAGE_LONG_SIDE)
            except Exception:
                raise UserError([f"{SLOT_TR[slot]}: Fotoğraf açılamadı. JPG veya PNG olarak yeniden yükleyin."])
        extra_slots: list[str] = []
        for idx, p in enumerate(extra_paths, start=1):
            slot = f"extra_{idx}"
            extra_slots.append(slot)
            try:
                images_hi[slot] = load_image(p, long_side=config.TEX_IMAGE_LONG_SIDE)
            except Exception:
                raise UserError([f"Ek fotoğraf {idx}: Fotoğraf açılamadı. JPG veya PNG olarak yeniden yükleyin."])
        images = {}
        for slot, im in images_hi.items():
            h, w = im.shape[:2]
            s_ = config.IMAGE_LONG_SIDE / max(h, w)
            images[slot] = cv2.resize(im, (round(w * s_), round(h * s_)), interpolation=cv2.INTER_AREA) if s_ < 1 else im
        timings["load"] = time.time() - t0

        t = time.time()
        all_views, notes = analyze_set(images)
        for slot, v in all_views.items():
            v.image_hi = images_hi.get(slot)
        views = {s: v for s, v in all_views.items() if s in SLOT_TR}
        extra_raw_views = [all_views[s] for s in extra_slots if s in all_views]
        timings["landmarks"] = time.time() - t
        warnings += notes
        for v in views.values():
            warnings += v.warnings

        # Ek fotoğraflar: gerekirse ön yedek, yakın-kopya eleme, yüzsüzler profil denemesi için ayrılır
        front_rep, extra_lmk_views, faceless_extras, extra_meta, extra_lmk_warn = assign_extra_landmark_views(
            views, extra_raw_views
        )
        if front_rep is not None:
            views["front"] = front_rep
            warnings = [w for w in warnings if not w.startswith(SLOT_TR["front"])]
        warnings += extra_lmk_warn

        # Video: ek açılar (+5 bonus) ve gerekirse ön kare
        video_views = []
        if video_path:
            t = time.time()
            try:
                from .video import select_video_views

                photo_yaws = [v.yaw for v in views.values() if v.lmk is not None] + [v.yaw for v in extra_lmk_views]
                pick = select_video_views(video_path, photo_yaws)
                video_views = pick.views
                for slot_v, cand in (("front", pick.front), ("right45", pick.right45), ("left45", pick.left45)):
                    cur = views.get(slot_v)
                    if (cur is None or cur.lmk is None) and cand is not None:
                        video_views = [v for v in video_views if v is not cand and abs(v.yaw - cand.yaw) >= 10]
                        cand.slot = slot_v
                        cand.weight = 1.0
                        views[slot_v] = cand
                        warnings = [w for w in warnings if not w.startswith(SLOT_TR[slot_v])]
                        warnings.append(f"{SLOT_TR[slot_v]} videodan alındı.")
                timings["video"] = time.time() - t
            except Exception as e:  # video sorunlu olsa da fotoğraflarla devam
                print("VİDEO HATASI:", repr(e))
                warnings.append("Video işlenemedi; yalnız fotoğraflar kullanıldı.")

        if video_path:
            still = [s for s in ("right45", "left45") if s not in views or views[s].lmk is None]
            if still:
                raise UserError([f"{SLOT_TR[s]}: Videoda bu açı bulunamadı. Videoda başınızı yavaşça önce bir yana, "
                                 f"sonra diğer yana yaklaşık 45° çevirin ya da çapraz fotoğrafları yükleyin."
                                 for s in still])
        no_face = [SLOT_TR[s] for s in REQUIRED if s in views and views[s].lmk is None]
        if "front" not in views:
            no_face.insert(0, SLOT_TR["front"])
        if no_face:
            raise UserError([f"{n}: Yüz bulunamadı. Yüzün net göründüğü, iyi ışıklı bir fotoğraf yükleyin."
                             for n in no_face])
        fit_views = [v for v in views.values() if v.lmk is not None] + extra_lmk_views + video_views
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
                    pv = ProfileView(slot=slot, image=v.image, edge=edge, f_ratio=v.f_ratio)
                    pv.image_hi = v.image_hi
                    profile_views.append(pv)
                # Yüz bulunamayan ek fotoğraflar: yön segmentasyonla belirlenip profil slotu boşsa kullan
                occupied_profiles = {
                    s for s in ("right90", "left90")
                    if (views.get(s) is not None and views[s].lmk is not None)
                    or any(pv.slot == s for pv in profile_views)
                }
                assigned_pr, extra_pr_meta, extra_pr_warn = assign_extra_profile_views(
                    faceless_extras, occupied_profiles, profile_edge
                )
                for target_slot, ev, edge in assigned_pr:
                    pv = ProfileView(slot=target_slot, image=ev.image, edge=edge, f_ratio=ev.f_ratio)
                    pv.image_hi = ev.image_hi
                    profile_views.append(pv)
                timings["segment"] = time.time() - t
                # tam modda her zaman (profil yoksa da burun/göz kapağı ince ayarı landmark'larla yapılır)
                t = time.time()
                fit_in = fit
                ref = refine_with_profiles(fit, fit_views, profile_views, self.flame, self.emb, self.masks,
                                           deadline=refine_deadline)
                # Sigorta: bir profil fotoğrafı kötü oturduysa (uzun sakal/saç profil çizgisini bozar, yanlış kamera
                # ölçeği burnu çökertir) o profili at ve ince ayarı onsuz tekrarla
                bad = [k for k, e in (ref.profile_err_px or {}).items()
                       if e is not None and np.isfinite(e) and e > config.PROFILE_MAX_ERR_PX]
                if bad:
                    for k in bad:
                        warnings.append(f"{SLOT_TR.get(k, k)}: Profil çizgisi yüzle uyuşmadı (sakal/saç örtüyor "
                                        f"olabilir); bu profil kullanılmadı.")
                    profile_views = [pv for pv in profile_views if pv.slot not in bad]
                    ref = refine_with_profiles(fit_in, fit_views, profile_views, self.flame, self.emb, self.masks,
                                               deadline=refine_deadline)
                if time.time() > refine_deadline:
                    budget["truncated"].append("refine")
                fit = ref.fit
                profile_err = ref.profile_err_px
                mode_used = "full"
                extra_meta.extend(extra_pr_meta)
                warnings.extend(extra_pr_warn)
                timings["refine"] = time.time() - t
            except Exception as e:  # tam mod başarısızsa hızlı mod sonucu teslim edilir
                import traceback

                traceback.print_exc()
                print("TAM MOD HATASI:", repr(e))
                profile_views = []
                for ev in faceless_extras:
                    warnings.append(f"{_extra_label(ev.slot)}: yüz bulunamadı; kullanılmadı.")
        else:
            for ev in faceless_extras:
                warnings.append(f"{_extra_label(ev.slot)}: yüz bulunamadı; kullanılmadı.")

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
        if use_photo and mode == "full" and self.uv is not None and time.time() > photo_start_max:
            use_photo = False
            photo_info = {"ok": False, "reason": "süre bütçesi"}
            budget["skipped"].append("photometric")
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
        hair_offsets = np.zeros(len(fit.verts), dtype=np.float32)
        if config.HAIR and mode == "full":
            t = time.time()
            try:
                from .hair import apply_hair, estimate_hair

                faces_np0 = self.flame.faces.cpu().numpy()
                hr = estimate_hair(fit.verts, faces_np0, fit_views + profile_views, fit.cameras, self.masks)
                if hr.n_samples >= 30:
                    fit.verts = apply_hair(fit.verts, faces_np0, hr.offsets).astype(np.float32)
                    hair_offsets = hr.offsets.astype(np.float32)
                    hair_info = {"applied": True, "n_samples": hr.n_samples, "median_mm": round(hr.median_mm, 1),
                                 "max_mm": round(float(hr.offsets.max()) * 1000, 1)}
                else:
                    hair_info = {"applied": False, "n_samples": hr.n_samples}
            except Exception as e:
                import traceback

                traceback.print_exc()
                print("SAÇ HATASI:", repr(e))
            timings["hair"] = time.time() - t

        # Boyun: FLAME'in alt boyundaki omuz genişlemesi alttan bakışta "gıdı" gibi görünüyordu → gerçek boyun
        # genişliğine yumuşakça daralt (yüz/çene/kulak sabit; doku bundan sonra işlenir)
        neck_info = {"applied": False}
        if config.NECK_TAPER and mode == "full":
            t = time.time()
            try:
                from .neck import taper_neck

                new_v, neck_info = taper_neck(fit.verts, self.flame.faces.cpu().numpy(), self.masks,
                                              fit_views + profile_views, fit.cameras, log=print)
                fit.verts = np.asarray(new_v, np.float32)
            except Exception as e:
                neck_info = {"applied": False, "error": repr(e)[:200]}
            timings["neck"] = time.time() - t

        # Burun delikleri: FLAME delikleri çok sığ → alttan bakışta oval açıklık yerine ince hilal görünüyordu.
        # Delik tabanını içeri it (kenar sabit); dokudaki AO gölgesi sonra tam açıklık gibi koyulaştırır.
        nostril_info = {"applied": False}
        cavity_w = None
        if config.NOSTRIL_DEEPEN and mode == "full":
            t = time.time()
            try:
                from .nostril import deepen_nostrils

                bv = views.get("bottom")
                use_bottom = bool(config.NOSTRIL_FROM_BOTTOM) and bv is not None and bv.lmk is not None \
                    and "bottom" in fit.cameras
                new_v, nostril_info = deepen_nostrils(
                    fit.verts, self.flame.faces.cpu().numpy(), self.masks, device=self.device, log=print,
                    bottom_image=bv.image if use_bottom else None,
                    bottom_cam=fit.cameras.get("bottom") if use_bottom else None,
                    bottom_err=fit.errors_px.get("bottom") if use_bottom else None)
                fit.verts = np.asarray(new_v, np.float32)
                cavity_w = nostril_info.pop("cavity_w", None)
            except Exception as e:
                nostril_info = {"applied": False, "error": repr(e)[:200]}
            timings["nostril"] = time.time() - t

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
                        v.align_err = float(e)          # texture: kötü oturan ek/video karesi göz bölgesine katılmaz
                # Çözünürlük: yüzü küçük (uzaktan / boydan / düşük çözünürlüklü) fotoğraflar dokuyu bulandırıp çift göz
                # gölgesi yapıyordu → dokuya katkı, yüzün yüksek çözünürlüklü görüntüdeki piksel genişliğiyle orantılı
                # (en büyük yüzlü görünüme göre oranın karesi). Geometriye katkıları değişmez.
                sizes = {}
                for v in fit_views:
                    if getattr(v, "lmk", None) is not None:
                        hi = getattr(v, "image_hi", None)
                        sc_hi = (hi.shape[1] / v.image.shape[1]) if hi is not None else 1.0
                        sizes[v.slot] = float(np.ptp(np.asarray(v.lmk)[:, 0])) * sc_hi
                if sizes:
                    smax = max(sizes.values())
                    for v in fit_views:
                        if v.slot in sizes and smax > 0:
                            r = sizes[v.slot] / smax
                            v.weight = float(getattr(v, "weight", 1.0)) * float(np.clip(r, 0.05, 1.0)) ** 2
                tex = bake_texture(fit.verts, self.flame.faces.cpu().numpy(), self.uv, fit_views + profile_views,
                                   fit.cameras,
                                   masks=(dict(self.masks, _nostril_w=cavity_w,
                                               _nostril_photo=bool(nostril_info.get("from_photo")))
                                          if cavity_w is not None else self.masks),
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
        try:
            from .flame import UVLayout as _UVL
            from .mouth import close_neck

            f2, ft2 = close_neck(fit.verts, faces_np, None if uv_exp is None else uv_exp.ft, self.masks.get("boundary"))
            faces_np = f2
            if uv_exp is not None:
                uv_exp = _UVL(uv_exp.vt, ft2)
        except Exception as e:
            print("BOYUN KAPATMA HATASI:", repr(e))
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
        from .hair import export_hair_json

        export_hair_json(job_dir / "hair.json", hair_offsets)
        region_mat_path = job_dir / "region_mat.png"
        try:
            cached_material = getattr(self, "region_mat_png", None)
            if cached_material is not None:
                region_mat_path.write_bytes(cached_material)
            else:
                region_mat_path.unlink(missing_ok=True)
        except Exception as e:
            try:
                region_mat_path.unlink(missing_ok=True)
            except OSError:
                pass
            print("BÖLGE MALZEME HARİTASI KAYDEDİLEMEDİ:", repr(e))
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

        extra_meta.sort(key=lambda item: _extra_sort_key(str(item["name"])))
        if budget["truncated"] or budget["skipped"]:
            warnings.append("İşlem uzun sürdüğü için bazı ince ayarlar kısaltıldı; model yine dokulu olarak üretildi.")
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
            "extra_views": extra_meta,
            "scale_check": scale_info,
            "hair": hair_info,
            "hair_file": (job_dir / "hair.json").exists(),
            "region_mat_file": region_mat_path.exists(),
            "ears": ear_info,
            "neck": neck_info,
            "nostril": nostril_info,
            "photometric": photo_info,
            "budget": budget,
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
