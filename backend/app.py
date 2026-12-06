"""FastAPI sunucusu. Çalıştırma (backend klasöründen):  uvicorn app:app --host 0.0.0.0 --port 8000

Sözleşme: CLAUDE.md → "API sözleşmesi".
"""
from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from nose3d import config
from nose3d.pipeline import Engine, MAX_EXTRA_VIEWS, UserError

app = FastAPI(title="Burun 3D")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ENGINE: Engine | None = None
FILES = {"head.glb": "model/gltf-binary", "regions.json": "application/json",
         "vmap.json": "application/json", "meta.json": "application/json", "texture.png": "image/png",
         "subdiv.json": "application/json", "hair.json": "application/json", "region_mat.png": "image/png"}
JOB_RE = re.compile(r"^[0-9a-f]{12}$")


def cleanup_old_jobs(max_age_h: float | None = None) -> int:
    """Gizlilik: yüz dokulu modeller (jobs/<id>) süresiz kalmasın — max_age_h saatten eski işleri sil."""
    import os
    import time as _t

    max_age_h = float(os.environ.get("NOSE_JOB_TTL_H", 24)) if max_age_h is None else max_age_h
    n = 0
    if config.JOBS_DIR.exists():
        for d in config.JOBS_DIR.iterdir():
            if d.is_dir() and JOB_RE.match(d.name) and _t.time() - d.stat().st_mtime > max_age_h * 3600:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
    return n


@app.on_event("startup")
def _startup():
    global ENGINE
    n = cleanup_old_jobs()
    if n:
        print(f"Gizlilik: {n} eski iş silindi")
    ENGINE = Engine()


@app.get("/health")
def health():
    return {"ok": ENGINE is not None, **(ENGINE.info if ENGINE else {})}


async def _save(upload: UploadFile | None, path: Path) -> Path | None:
    if upload is None or not upload.filename:
        return None
    suffix = Path(upload.filename).suffix.lower() or ".jpg"
    dst = path.with_suffix(suffix)
    with open(dst, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dst


@app.post("/reconstruct")
async def reconstruct(
    mode: str = Query("full", pattern="^(full|fast)$"),
    debug: int = Query(0),
    photo: int = Query(-1),
    cfg: str = Query(""),                         # deneme: "FACE_SIL:0,EAR_FIT:0" gibi açma/kapama (yalnız izinli anahtarlar)                       # fotometrik ince ayar: -1 = varsayılan ayar, 0 = kapalı, 1 = açık
    front: UploadFile | None = File(None),       # zorunluluk pipeline'da kontrol edilir (video/ek foto ön kareyi tamamlayabilir)
    right45: UploadFile | None = File(None),
    left45: UploadFile | None = File(None),
    right90: UploadFile | None = File(None),
    left90: UploadFile | None = File(None),
    bottom: UploadFile | None = File(None),       # alttan (çene altı / burun delikleri) — isteğe bağlı
    video: UploadFile | None = File(None),
    extra: list[UploadFile] | None = File(None),  # tekrarlı ek fotoğraflar (0..12) — isteğe bağlı
):
    if ENGINE is None:
        raise HTTPException(503, "Sunucu henüz hazır değil")
    job_id = uuid.uuid4().hex[:12]
    job_dir = config.JOBS_DIR / job_id
    in_dir = job_dir / "in"
    in_dir.mkdir(parents=True, exist_ok=True)
    extra_overflow = 0
    try:
        inputs: dict[str, Path | list[Path]] = {}
        for slot, up in (("front", front), ("right45", right45), ("left45", left45),
                         ("right90", right90), ("left90", left90), ("bottom", bottom)):
            p = await _save(up, in_dir / slot)
            if p is not None:
                inputs[slot] = p
        vp = await _save(video, in_dir / "video")
        if vp is not None:
            inputs["video"] = vp
        if extra:
            valid_extra = [up for up in extra if up is not None and up.filename]
            if len(valid_extra) > MAX_EXTRA_VIEWS:
                extra_overflow = len(valid_extra) - MAX_EXTRA_VIEWS
                valid_extra = valid_extra[:MAX_EXTRA_VIEWS]
            extra_paths: list[Path] = []
            for idx, up in enumerate(valid_extra, start=1):
                p = await _save(up, in_dir / f"extra_{idx}")
                if p is not None:
                    extra_paths.append(p)
            if extra_paths:
                inputs["extra"] = extra_paths
        if photo in (0, 1):
            ENGINE.photometric_override = photo
        saved = {}
        for item in filter(None, cfg.split(",")):
            key, _, val = item.partition(":")
            if key in ("FACE_SIL", "EAR_FIT", "HAIR", "UV_ALIGN", "PHOTOMETRIC", "NECK_TAPER", "NOSTRIL_DEEPEN",
                       "NOSE_SIL", "NOSTRIL_FROM_BOTTOM", "TEX_EYE_SOFT", "UV_ALIGN_EYE") and val in ("0", "1"):
                saved[key] = getattr(config, key)
                setattr(config, key, int(val))
            elif key in ("W_NOSE_SIL", "NOSE_SIL_BASE_FRAC", "NOSE_SIL_TOP_MM"):    # deneme: sayısal burun silueti ayarları
                try:
                    fv = float(val)
                except ValueError:
                    continue
                if 0.0 <= fv <= 100.0:
                    saved[key] = getattr(config, key)
                    setattr(config, key, fv)
        try:
            meta = await run_in_threadpool(ENGINE.reconstruct, inputs, job_dir, mode, bool(debug))
        finally:
            ENGINE.photometric_override = None
            for key, val in saved.items():
                setattr(config, key, val)
        if extra_overflow > 0:
            overflow_msg = f"En fazla {MAX_EXTRA_VIEWS} ek fotoğraf kullanılabilir; {extra_overflow} fotoğraf atlandı."
            meta.setdefault("warnings", []).append(overflow_msg)
            meta_file = job_dir / "meta.json"
            if meta_file.exists():
                meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    except UserError as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        return JSONResponse(status_code=422, content={"error": e.messages[0], "warnings": e.messages})
    finally:
        # Gizlilik: giriş fotoğrafları/video iş bitince silinir
        shutil.rmtree(in_dir, ignore_errors=True)
    base = f"/files/{job_id}"
    return {
        "job_id": job_id,
        "mode_used": meta["mode_used"],
        "glb_url": f"{base}/head.glb",
        "regions_url": f"{base}/regions.json",
        "region_mat_url": f"{base}/region_mat.png" if (job_dir / "region_mat.png").exists() else None,
        "vmap_url": f"{base}/vmap.json",
        "subdiv_url": f"{base}/subdiv.json" if (job_dir / "subdiv.json").exists() else None,
        "hair_url": f"{base}/hair.json" if (job_dir / "hair.json").exists() else None,
        "timings": meta["timings"],
        "warnings": meta["warnings"],
        "errors_px": meta["errors_px"],
    }


@app.get("/files/{job_id}/overlays/{name}")
def overlay_files(job_id: str, name: str):
    """Hata ayıklama görüntüleri (yalnız ?debug=1 ile üretilen işlerde vardır)."""
    if not JOB_RE.match(job_id) or not re.match(r"^[a-z0-9_]+\.jpg$", name):
        raise HTTPException(404)
    p = config.JOBS_DIR / job_id / "overlays" / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


@app.get("/files/{job_id}/{name}")
def files(job_id: str, name: str):
    if not JOB_RE.match(job_id) or name not in FILES:
        raise HTTPException(404)
    p = config.JOBS_DIR / job_id / name
    if not p.exists():
        if name == "hair.json" and (config.JOBS_DIR / job_id / "head.glb").exists():
            # Saç katmanı olmayan (eski) model: tarayıcıda 404 hatası yerine boş katman
            return JSONResponse({})
        raise HTTPException(404)
    return FileResponse(p, media_type=FILES[name])


# Arayüz (frontend'in derlenmiş hali, Mac'te `npm run build:backend` ile üretilir). API rotalarından SONRA bağlanır.
_STATIC = Path(__file__).resolve().parent / "static"
if (_STATIC / "index.html").exists():
    import mimetypes

    from fastapi.staticfiles import StaticFiles

    # Bazı Linux kurulumlarında .webp tanımsız → application/octet-stream gidiyor; tarayıcı SVG içinde reddedebilir
    mimetypes.add_type("image/webp", ".webp")

    app.mount("/", StaticFiles(directory=_STATIC, html=True), name="ui")
