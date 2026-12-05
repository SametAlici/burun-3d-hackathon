"""Bir kök klasör altındaki her kişi klasörünü API'ye iki senaryo ile gönderir ve sonuç tablosu basar.

Kullanım:
    python3 backend/scripts/bench_all.py samples [--api http://127.0.0.1:8000] [--mode full]

Senaryolar:
  (a) tümü   : klasördeki tüm geçerli dosyalar (front, right45, left45, right90, left90, bottom, video + ek fotoğraflar)
  (b) 3-foto : yalnızca front, right45, left45 (front yoksa ama video varsa video da gönderilir)
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

PHOTO_SLOTS: tuple[str, ...] = ("front", "right45", "left45", "right90", "left90", "bottom")
SLOT_STEMS: set[str] = set(PHOTO_SLOTS) | {"video"}
PHOTO_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
VIDEO_EXTS: set[str] = {".mp4", ".mov", ".m4v", ".webm", ".3gp", ".avi", ".mkv"}

FileMap = dict[str, Path | list[Path]]


@dataclass
class BenchRow:
    person: str
    scenario: str
    mode_used: str = "-"
    seconds: float | None = None
    mean_err_px: float | None = None
    profile_err_px: dict[str, float] = field(default_factory=dict)
    texture_coverage: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    job_id: str | None = None
    error: str | None = None


def discover_slot_files(folder: Path) -> FileMap:
    """Klasördeki tanınan slot dosyalarını ve slot dışı ek görselleri ('extra') bulur."""
    found: FileMap = {}
    if not folder.is_dir():
        return found
    by_stem: dict[str, list[Path]] = {}
    entries: list[Path] = []
    for p in sorted(folder.iterdir()):
        if p.is_file() and not p.name.startswith("."):
            entries.append(p)
            by_stem.setdefault(p.stem.lower(), []).append(p)
    for slot in PHOTO_SLOTS:
        for p in by_stem.get(slot, []):
            if p.suffix.lower() in PHOTO_EXTS:
                found[slot] = p
                break
    for p in by_stem.get("video", []):
        if p.suffix.lower() in VIDEO_EXTS:
            found["video"] = p
            break
    # Slot adlarından (front/right45/left45/right90/left90/bottom/video) farklı tüm görseller → extra
    extras = [
        p for p in entries
        if p.suffix.lower() in PHOTO_EXTS and p.stem.lower() not in SLOT_STEMS
    ]
    if extras:
        found["extra"] = extras
    return found


def build_scenarios(files: FileMap) -> list[tuple[str, FileMap]]:
    """Bir kişi klasörü için (a) tümü (ek fotoğraflar dahil) ve (b) 3-foto senaryolarını oluşturur."""
    all_files: FileMap = {k: list(v) if isinstance(v, list) else v for k, v in files.items()}
    minimal: FileMap = {}
    for slot in ("front", "right45", "left45"):
        if slot in files and isinstance(files[slot], Path):
            minimal[slot] = files[slot]
    label_b = "3-foto"
    if "front" not in minimal and "video" in files and isinstance(files["video"], Path):
        minimal["video"] = files["video"]
        label_b = "3-foto+video"
    return [("tümü", all_files), (label_b, minimal)]


def encode_multipart(files: FileMap) -> tuple[bytes, str]:
    """Yalnız standart kütüphane ile multipart/form-data gövdesi oluşturur (tekrarlı alanları destekler)."""
    boundary = f"----Burun3DBench{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for field_name, val in files.items():
        paths = val if isinstance(val, list) else [val]
        for path in paths:
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            safe_name = path.name.replace('"', "_")
            header = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{safe_name}"\r\n'
                f"Content-Type: {mime}\r\n\r\n"
            ).encode("utf-8")
            chunks.append(header)
            chunks.append(path.read_bytes())
            chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def fetch_json(url: str, timeout: float) -> dict | None:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def post_reconstruct(api: str, mode: str, files: FileMap, timeout: float) -> tuple[int, dict, float]:
    """POST /reconstruct çağrısı yapar → (http_status, json_body, geçen_sn)."""
    body, content_type = encode_multipart(files)
    url = f"{api}/reconstruct?mode={mode}"
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": content_type, "Content-Length": str(len(body))},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            elapsed = time.perf_counter() - t0
            return resp.status, json.loads(raw), elapsed
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - t0
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {"error": raw.strip() or f"HTTP {exc.code}"}
        return exc.code, payload, elapsed


def run_case(api: str, mode: str, person: str, scenario: str, files: FileMap, timeout: float) -> BenchRow:
    row = BenchRow(person=person, scenario=scenario)
    if not files:
        row.mode_used = "ATLANDI"
        row.error = "Gönderilecek dosya yok"
        return row
    try:
        status, data, elapsed = post_reconstruct(api, mode, files, timeout)
    except urllib.error.URLError as exc:
        row.mode_used = "BAĞLANTI HATASI"
        row.error = str(exc.reason)
        return row
    except TimeoutError:
        row.mode_used = "ZAMAN AŞIMI"
        row.error = f"{timeout:.0f} sn aşıldı"
        return row

    if status != 200:
        row.mode_used = f"HATA ({status})"
        row.seconds = elapsed
        row.error = str(data.get("error") or data.get("detail") or f"HTTP {status}")
        w = data.get("warnings")
        if isinstance(w, list):
            row.warnings = [str(x) for x in w]
        return row

    job_id = data.get("job_id")
    row.job_id = str(job_id) if job_id else None
    row.mode_used = str(data.get("mode_used") or "-")
    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
    total_s = timings.get("total")
    row.seconds = float(total_s) if isinstance(total_s, (int, float)) else elapsed

    errors_px = data.get("errors_px") if isinstance(data.get("errors_px"), dict) else {}
    err_vals = [float(v) for v in errors_px.values() if isinstance(v, (int, float))]
    if err_vals:
        row.mean_err_px = sum(err_vals) / len(err_vals)

    warnings = data.get("warnings")
    if isinstance(warnings, list):
        row.warnings = [str(x) for x in warnings]

    # profile_err_px ve texture_coverage POST yanıtında yoksa meta.json'dan tamamla
    prof = data.get("profile_err_px") if isinstance(data.get("profile_err_px"), dict) else None
    cov = data.get("texture_coverage") if isinstance(data.get("texture_coverage"), dict) else None
    if (prof is None or cov is None) and row.job_id:
        meta = fetch_json(f"{api}/files/{row.job_id}/meta.json", timeout=min(timeout, 30.0))
        if isinstance(meta, dict):
            if prof is None and isinstance(meta.get("profile_err_px"), dict):
                prof = meta["profile_err_px"]
            if cov is None and isinstance(meta.get("texture_coverage"), dict):
                cov = meta["texture_coverage"]
    if isinstance(prof, dict):
        row.profile_err_px = {str(k): float(v) for k, v in prof.items() if isinstance(v, (int, float))}
    if isinstance(cov, dict):
        row.texture_coverage = {str(k): float(v) for k, v in cov.items() if isinstance(v, (int, float))}
    return row


def _fmt_profile_err(d: dict[str, float]) -> str:
    if not d:
        return "-"
    return ", ".join(f"{k}:{v:.1f}" for k, v in d.items())


def _fmt_coverage(d: dict[str, float]) -> str:
    if not d:
        return "-"
    return ", ".join(f"{k}:{v * 100:.0f}%" for k, v in d.items())


def _fmt_warnings(row: BenchRow) -> str:
    if row.error:
        return f"HATA: {row.error}"
    if not row.warnings:
        return "yok"
    text = "; ".join(row.warnings)
    return text if len(text) <= 80 else text[:77] + "..."


def format_table(rows: list[BenchRow]) -> str:
    headers = [
        "kişi",
        "senaryo",
        "mode_used",
        "süre",
        "ort. errors_px",
        "profile_err_px",
        "texture_coverage",
        "uyarılar",
    ]
    grid: list[list[str]] = [headers]
    for r in rows:
        grid.append([
            r.person,
            r.scenario,
            r.mode_used,
            f"{r.seconds:.1f} sn" if r.seconds is not None else "-",
            f"{r.mean_err_px:.2f} px" if r.mean_err_px is not None else "-",
            _fmt_profile_err(r.profile_err_px),
            _fmt_coverage(r.texture_coverage),
            _fmt_warnings(r),
        ])
    widths = [max(len(line[i]) for line in grid) for i in range(len(headers))]
    lines = [" | ".join(headers[i].ljust(widths[i]) for i in range(len(headers)))]
    lines.append("-+-".join("-" * w for w in widths))
    for line in grid[1:]:
        lines.append(" | ".join(line[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def find_person_folders(root: Path) -> list[tuple[str, FileMap]]:
    """Kök altındaki kişi klasörlerini bulur; kökün kendisi tek kişi klasörüyse onu kullanır."""
    folders: list[tuple[str, FileMap]] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        files = discover_slot_files(sub)
        if any(k != "extra" for k in files):
            folders.append((sub.name, files))
    if not folders:
        direct = discover_slot_files(root)
        if any(k != "extra" for k in direct):
            folders.append((root.name, direct))
    return folders


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Kök klasördeki her kişi için API kıyaslama (tümü vs. 3-foto) çalıştırır."
    )
    ap.add_argument("root", type=Path, help="Kişi klasörlerini içeren kök dizin (ör. samples)")
    ap.add_argument("--api", default="http://127.0.0.1:8000", help="API temel adresi (varsayılan: http://127.0.0.1:8000)")
    ap.add_argument("--mode", default="full", choices=["full", "fast"], help="Yeniden oluşturma modu (varsayılan: full)")
    ap.add_argument("--timeout", type=float, default=600.0, help="İstek zaman aşımı saniye (varsayılan: 600)")
    args = ap.parse_args(argv)

    root: Path = args.root
    if not root.is_dir():
        print(f"Hata: Klasör bulunamadı: {root}", file=sys.stderr)
        return 1

    api = args.api.rstrip("/")
    persons = find_person_folders(root)
    if not persons:
        print(f"Hata: {root} altında uygun fotoğraf/video klasörü bulunamadı.", file=sys.stderr)
        return 1

    rows: list[BenchRow] = []
    for person, files in persons:
        for scenario, chosen in build_scenarios(files):
            slot_list = ", ".join(
                f"{k}({len(v)})" if isinstance(v, list) else k
                for k, v in chosen.items()
            ) if chosen else "boş"
            print(f"[{person} | {scenario}] gönderiliyor ({slot_list})...", flush=True)
            row = run_case(api, args.mode, person, scenario, chosen, args.timeout)
            rows.append(row)
            if row.job_id:
                print(f"  → {row.mode_used}, {row.seconds:.1f} sn → {api}/?job={row.job_id}", flush=True)
            else:
                print(f"  → {row.mode_used}: {row.error}", flush=True)

    print("\n" + format_table(rows))
    links = [r for r in rows if r.job_id]
    if links:
        print("\nİzleyici bağlantıları:")
        for r in links:
            print(f"  {r.person} ({r.scenario}): {api}/?job={r.job_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
