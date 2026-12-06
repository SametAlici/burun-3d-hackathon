// Pafta (F17): 6 standart görünümün öncesi/sonrası tek sayfada PNG ya da PDF.
import { jsPDF } from "jspdf";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { download } from "./exporter";
import { createStudioBackgroundTexture, STUDIO_BG_CENTER, type HeadData } from "./head";
import {
  computeMeasurements,
  findExtraAnchors,
  hasSurgicalLimitWarning,
  SURGICAL_LIMIT_WARNING,
  type Measurements,
} from "./measure";
import { applyTools, changeList, formatValue, type NoseRig, type ToolValues } from "./nose";
import { effectiveDistance, fovForDistance, frameHeadPose, VIEWS, viewPose, type PerspectiveMode } from "./views";

export interface PaftaInput {
  head: HeadData;
  before: THREE.BufferGeometry;
  after: THREE.BufferGeometry;
  rig: NoseRig;
  values: ToolValues;
  title?: string;
  /** Görüntüleyicideki malzeme ve ışık modu (pafta ekrandakiyle aynı görünsün) */
  material?: THREE.Material;
  look?: "photo" | "studio";
  /** Perspektif modu: "photo" = fotoğraf mesafesi/FOV, "clinical" = klinik uzak görünüm (0,5 m / 24°) */
  perspective?: PerspectiveMode;
  /** İsteğe bağlı hazır öncesi/sonrası ölçümleri (yoksa rig + values üzerinden hesaplanır) */
  measurements?: { before: Measurements; after: Measurements };
}

export interface PaftaMeasureCell {
  label: string;
  beforeText: string;
  afterText: string;
  changed: boolean;
}

const fmtDeg = (v: number): string => `${Math.round(v)}°`;
const fmtMm = (v: number): string => `${v.toFixed(1).replace(".", ",")} mm`;
const fmtRatio = (v: number): string => v.toFixed(2).replace(".", ",");

/** Alt ölçüm şeridi için 6 temel metriğin öncesi → sonrası metinlerini üretir. */
export function paftaMeasureRows(before: Measurements, after: Measurements): PaftaMeasureCell[] {
  return [
    {
      label: "Nazofrontal açı",
      beforeText: fmtDeg(before.nasofrontal),
      afterText: fmtDeg(after.nasofrontal),
      changed: Math.abs(after.nasofrontal - before.nasofrontal) >= 0.5,
    },
    {
      label: "Nazolabial açı",
      beforeText: fmtDeg(before.nasolabial),
      afterText: fmtDeg(after.nasolabial),
      changed: Math.abs(after.nasolabial - before.nasolabial) >= 0.5,
    },
    {
      label: "Burun uzunluğu",
      beforeText: fmtMm(before.length),
      afterText: fmtMm(after.length),
      changed: Math.abs(after.length - before.length) >= 0.05,
    },
    {
      label: "Uç projeksiyonu",
      beforeText: fmtMm(before.tipProjection),
      afterText: fmtMm(after.tipProjection),
      changed: Math.abs(after.tipProjection - before.tipProjection) >= 0.05,
    },
    {
      label: "Kanat tabanı",
      beforeText: fmtMm(before.alarWidth),
      afterText: fmtMm(after.alarWidth),
      changed: Math.abs(after.alarWidth - before.alarWidth) >= 0.05,
    },
    {
      label: "Goode oranı",
      beforeText: fmtRatio(before.goodeRatio),
      afterText: fmtRatio(after.goodeRatio),
      changed: Math.abs(after.goodeRatio - before.goodeRatio) >= 0.005,
    },
  ];
}

const FONT = "Inter, system-ui, sans-serif";
const DEFAULT_TITLE = "Burun Simülasyonu · Öncesi / Sonrası";
const FOOTER_TEXT = "Görselleştirme amaçlıdır; tıbbi tanı veya cerrahi sonuç garantisi değildir.";

const TILE_RENDER_SIZE = 640;
const SHEET_W = 3200;
const SHEET_H = 1572;
const PAD_X = 64;
const ROW_LABEL_W = 156;
const ROW_LABEL_GAP = 22;
const COL_GAP = 22;
const TILE_SIZE = 464;
const TILE_RADIUS = 16;
const GRID_X = PAD_X + ROW_LABEL_W + ROW_LABEL_GAP;
const ROW1_Y = 318;
const ROW_GAP = 40;
const ROW2_Y = ROW1_Y + TILE_SIZE + ROW_GAP;
const STRIP_Y = ROW2_Y + TILE_SIZE + 36;
const STRIP_H = 124;
const FOOTER_LINE_Y = STRIP_Y + STRIP_H + 28;
const FOOTER_TEXT_Y = FOOTER_LINE_Y + 52;

function roundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

function formatStamp(d: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}-${pad(d.getHours())}-${pad(d.getMinutes())}`;
}

function wrapBulletItems(
  ctx: CanvasRenderingContext2D,
  items: string[],
  maxWidth: number,
  maxLines: number,
): string[] {
  const sep = " · ";
  const lines: string[] = [];
  let current = "";

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const candidate = current ? `${current}${sep}${item}` : item;
    if (!current || ctx.measureText(candidate).width <= maxWidth) {
      current = candidate;
    } else if (lines.length + 1 < maxLines) {
      lines.push(current);
      current = item;
    } else {
      let truncated = `${current}${sep}${item}`;
      while (truncated.length > 1 && ctx.measureText(`${truncated}…`).width > maxWidth) {
        truncated = truncated.slice(0, -1).trimEnd();
      }
      current = `${truncated}…`;
      break;
    }
  }
  if (current) lines.push(current);
  return lines;
}

function drawRowBadge(
  ctx: CanvasRenderingContext2D,
  label: string,
  rowY: number,
  accent: boolean,
): void {
  const badgeW = ROW_LABEL_W - 8;
  const badgeH = 56;
  const x = PAD_X;
  const y = rowY + (TILE_SIZE - badgeH) / 2;

  roundedRectPath(ctx, x, y, badgeW, badgeH, 14);
  ctx.fillStyle = accent ? "#edf5f7" : "#f5f7f9";
  ctx.fill();
  ctx.lineWidth = accent ? 2.5 : 2;
  ctx.strokeStyle = accent ? "#3b7a86" : "#dfe5ea";
  ctx.stroke();

  ctx.font = `700 28px ${FONT}`;
  ctx.fillStyle = accent ? "#3b7a86" : "#475569";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(label, x + badgeW / 2, y + badgeH / 2 + 1);
}

function drawTile(
  ctx: CanvasRenderingContext2D,
  source: HTMLCanvasElement,
  x: number,
  y: number,
): void {
  ctx.save();
  roundedRectPath(ctx, x, y, TILE_SIZE, TILE_SIZE, TILE_RADIUS);
  ctx.clip();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, x, y, TILE_SIZE, TILE_SIZE);
  ctx.restore();

  roundedRectPath(ctx, x, y, TILE_SIZE, TILE_SIZE, TILE_RADIUS);
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#dfe5ea";
  ctx.stroke();
}

function canvasToBlob(canvas: HTMLCanvasElement, type: string, quality?: number): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error("Görsel dışa aktarılamadı."));
      },
      type,
      quality,
    );
  });
}

function drawMeasureStrip(
  ctx: CanvasRenderingContext2D,
  before: Measurements,
  after: Measurements,
): void {
  const rows = paftaMeasureRows(before, after);
  const stripW = SHEET_W - PAD_X * 2;
  const colW = stripW / rows.length;

  roundedRectPath(ctx, PAD_X, STRIP_Y, stripW, STRIP_H, 14);
  ctx.fillStyle = "#f8fafc";
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#dfe5ea";
  ctx.stroke();

  ctx.textBaseline = "alphabetic";
  for (let i = 0; i < rows.length; i++) {
    const colX = PAD_X + i * colW;
    if (i > 0) {
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(colX, STRIP_Y + 20);
      ctx.lineTo(colX, STRIP_Y + STRIP_H - 20);
      ctx.stroke();
    }

    const row = rows[i];
    const centerX = colX + colW / 2;

    // Üst satır: ölçüm adı
    ctx.textAlign = "center";
    ctx.font = `600 20px ${FONT}`;
    ctx.fillStyle = "#64748b";
    ctx.fillText(row.label.toLocaleUpperCase("tr-TR"), centerX, STRIP_Y + 44);

    // Alt satır: öncesi → sonrası (değiştiyse sonrası teal vurgulu)
    const arrow = "  →  ";
    ctx.font = `600 26px ${FONT}`;
    const wBefore = ctx.measureText(row.beforeText).width;
    const wArrow = ctx.measureText(arrow).width;
    ctx.font = `700 26px ${FONT}`;
    const wAfter = ctx.measureText(row.afterText).width;
    const totalW = wBefore + wArrow + wAfter;
    let cursorX = centerX - totalW / 2;

    ctx.textAlign = "left";
    ctx.font = `600 26px ${FONT}`;
    ctx.fillStyle = "#475569";
    ctx.fillText(row.beforeText, cursorX, STRIP_Y + 92);
    cursorX += wBefore;

    ctx.fillStyle = "#94a3b8";
    ctx.fillText(arrow, cursorX, STRIP_Y + 92);
    cursorX += wArrow;

    ctx.font = `700 26px ${FONT}`;
    ctx.fillStyle = row.changed ? "#2c5f69" : "#16212b";
    ctx.fillText(row.afterText, cursorX, STRIP_Y + 92);
  }
}

export async function makePafta(input: PaftaInput, format: "png" | "pdf"): Promise<void> {
  let renderer: THREE.WebGLRenderer | null = null;
  let scene: THREE.Scene | null = null;
  let beforeMesh: THREE.Mesh | null = null;
  let afterMesh: THREE.Mesh | null = null;
  let envTex: THREE.Texture | null = null;
  let roomEnv: RoomEnvironment | null = null;
  let bgTex: THREE.CanvasTexture | null = null;

  try {
    const sheet = document.createElement("canvas");
    sheet.width = SHEET_W;
    sheet.height = SHEET_H;
    const ctx = sheet.getContext("2d");
    if (!ctx) throw new Error("2D çizim bağlamı oluşturulamadı.");

    // Beyaz arka plan
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, SHEET_W, SHEET_H);

    // Üst bilgi: başlık, tarih/saat ve değişiklik listesi
    const now = new Date();
    const title = input.title?.trim() || DEFAULT_TITLE;
    const dateStr = now.toLocaleString("tr-TR", {
      day: "2-digit",
      month: "2-digit",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });

    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    ctx.font = `700 46px ${FONT}`;
    ctx.fillStyle = "#16212b";
    ctx.fillText(title, PAD_X, 112);

    ctx.textAlign = "right";
    ctx.font = `500 24px ${FONT}`;
    ctx.fillStyle = "#5a6b7a";
    ctx.fillText(dateStr, SHEET_W - PAD_X, 108);

    const changes = changeList(input.values);
    ctx.textAlign = "left";
    ctx.font = `500 24px ${FONT}`;
    if (changes.length === 0) {
      ctx.fillStyle = "#6b7c8a";
      ctx.fillText("Değişiklik yok", PAD_X, 166);
    } else {
      const items = changes.map((c) => `${c.label} ${formatValue(c.value, c.unit)}`);
      const lines = wrapBulletItems(ctx, items, SHEET_W - PAD_X * 2, 2);
      ctx.fillStyle = "#334155";
      const startY = lines.length === 1 ? 166 : 158;
      lines.forEach((line, idx) => {
        ctx.fillText(line, PAD_X, startY + idx * 34);
      });
    }

    // Üst bilgi ayırıcı çizgi
    ctx.strokeStyle = "#dfe5ea";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(PAD_X, 228);
    ctx.lineTo(SHEET_W - PAD_X, 228);
    ctx.stroke();

    // Satır etiketleri
    drawRowBadge(ctx, "Öncesi", ROW1_Y, false);
    drawRowBadge(ctx, "Sonrası", ROW2_Y, true);

    // Offscreen WebGLRenderer ve ışık kurulumu (HeadCanvas ile uyumlu)
    renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
      alpha: false,
    });
    renderer.setPixelRatio(1);
    renderer.setSize(TILE_RENDER_SIZE, TILE_RENDER_SIZE, false);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    const photo = input.look === "photo";
    const kL = photo ? 0.45 : 1;
    renderer.toneMapping = photo ? THREE.NoToneMapping : THREE.NeutralToneMapping;
    renderer.toneMappingExposure = 1.0;
    renderer.setClearColor(0xffffff, 1);

    scene = new THREE.Scene();
    bgTex = createStudioBackgroundTexture();
    scene.background = bgTex ?? new THREE.Color(STUDIO_BG_CENTER);

    // Stüdyo modunda HeadCanvas ile birebir aynı RoomEnvironment ortam ışığı (yoğunluk 0.35);
    // fotoğraf modu kendi gölgelemeli malzemesini (photoMaterial) kullandığı için ortam ışığı gerekmez.
    if (!photo) {
      const pmrem = new THREE.PMREMGenerator(renderer);
      roomEnv = new RoomEnvironment();
      envTex = pmrem.fromScene(roomEnv, 0.04).texture;
      scene.environment = envTex;
      (scene as THREE.Scene & { environmentIntensity?: number }).environmentIntensity = 0.35;
      pmrem.dispose();
    }

    const hemi = new THREE.HemisphereLight("#ffffff", "#cbbcb2", 0.55 * kL);
    scene.add(hemi);

    const fill1 = new THREE.DirectionalLight("#ffffff", 0.45 * kL);
    fill1.position.set(-0.6, 0.2, 0.6);
    scene.add(fill1);

    const fill2 = new THREE.DirectionalLight("#ffffff", 0.2 * kL);
    fill2.position.set(0, -0.5, 0.7);
    scene.add(fill2);

    const fill3 = new THREE.DirectionalLight("#ffffff", 0.5 * kL);
    fill3.position.set(0, 0.3, -0.8);
    scene.add(fill3);

    const keyLight = new THREE.DirectionalLight("#ffffff", 2.2 * kL);
    scene.add(keyLight);
    scene.add(keyLight.target);

    const mat = input.material ?? input.head.material;
    beforeMesh = new THREE.Mesh(input.before, mat);
    afterMesh = new THREE.Mesh(input.after, mat);
    scene.add(beforeMesh, afterMesh);

    const dist = effectiveDistance(input.head.photoDistance, input.perspective ?? "photo");
    const fov = fovForDistance(dist);
    const camera = new THREE.PerspectiveCamera(fov, 1, 0.01, 5);
    const keyOffset = new THREE.Vector3();

    // 6 standart görünümü çiz ve paftaya yerleştir
    for (let i = 0; i < VIEWS.length; i++) {
      const view = VIEWS[i];
      const colX = GRID_X + i * (TILE_SIZE + COL_GAP);

      // Sütun görünüm başlığı
      ctx.font = `600 26px ${FONT}`;
      ctx.fillStyle = "#334155";
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(view.label, colX + TILE_SIZE / 2, 290);

      let pose = viewPose(view.id, input.rig.base, input.rig.anchors, dist);
      if (input.head.source === "demo" && view.id !== "bottom") {
        pose = frameHeadPose(pose, input.before, 1.35, fov);
      } else {
        // Kare karede kafa kenardan kesilmesin: kamerayı hedeften %35 uzaklaştır; profil/çaprazda hedefi kafa merkezine kaydır
        const isProfile = view.id === "right90" || view.id === "left90";
        if (isProfile) pose.target.z -= 0.05;
        else if (view.id !== "front" && view.id !== "bottom") pose.target.z -= 0.03;
        const k = view.id === "bottom" ? 1.15 : isProfile ? 1.6 : 1.35;
        pose.pos.sub(pose.target).multiplyScalar(k).add(pose.target);
      }
      camera.position.copy(pose.pos);
      camera.lookAt(pose.target);
      camera.updateMatrixWorld();

      keyOffset.set(0.15, 0.25, 0).applyQuaternion(camera.quaternion);
      keyLight.position.copy(camera.position).add(keyOffset);
      keyLight.target.position.copy(pose.target);
      keyLight.target.updateMatrixWorld();

      // Öncesi
      beforeMesh.visible = true;
      afterMesh.visible = false;
      renderer.render(scene, camera);
      drawTile(ctx, renderer.domElement, colX, ROW1_Y);

      // Sonrası
      beforeMesh.visible = false;
      afterMesh.visible = true;
      renderer.render(scene, camera);
      drawTile(ctx, renderer.domElement, colX, ROW2_Y);
    }

    // Alt ölçüm şeridi (öncesi → sonrası)
    const mPair = input.measurements ?? (() => {
      const extra = findExtraAnchors(input.rig.base, input.rig.anchors);
      const afterPos = applyTools(input.rig, input.values);
      return {
        before: computeMeasurements(input.rig.base, input.rig.anchors, extra),
        after: computeMeasurements(afterPos, input.rig.anchors, extra),
      };
    })();
    drawMeasureStrip(ctx, mPair.before, mPair.after);

    // Alt bilgi ayırıcı çizgi ve yasal uyarı
    ctx.strokeStyle = "#eef2f5";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(PAD_X, FOOTER_LINE_Y);
    ctx.lineTo(SHEET_W - PAD_X, FOOTER_LINE_Y);
    ctx.stroke();

    ctx.font = `400 22px ${FONT}`;
    ctx.fillStyle = "#6b7c8a";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(FOOTER_TEXT, PAD_X, FOOTER_TEXT_Y);

    if (hasSurgicalLimitWarning(mPair.after)) {
      ctx.font = `600 22px ${FONT}`;
      ctx.fillStyle = "#b45309";
      ctx.textAlign = "right";
      ctx.fillText(`⚠ ${SURGICAL_LIMIT_WARNING}`, SHEET_W - PAD_X, FOOTER_TEXT_Y);
    }

    // İndirme
    const stamp = formatStamp(now);
    if (format === "png") {
      const blob = await canvasToBlob(sheet, "image/png");
      download(blob, `burun3d_pafta_${stamp}.png`);
    } else {
      const pdf = new jsPDF({ orientation: "landscape", unit: "mm", format: "a4" });
      const pageW = pdf.internal.pageSize.getWidth();
      const pageH = pdf.internal.pageSize.getHeight();
      const margin = 10;
      const availW = pageW - margin * 2;
      const availH = pageH - margin * 2;
      const sheetAspect = SHEET_W / SHEET_H;
      const availAspect = availW / availH;

      const imgW = sheetAspect > availAspect ? availW : availH * sheetAspect;
      const imgH = sheetAspect > availAspect ? availW / sheetAspect : availH;
      const imgX = (pageW - imgW) / 2;
      const imgY = (pageH - imgH) / 2;

      const jpegDataUrl = sheet.toDataURL("image/jpeg", 0.92);
      pdf.addImage(jpegDataUrl, "JPEG", imgX, imgY, imgW, imgH);
      pdf.save(`burun3d_pafta_${stamp}.pdf`);
    }
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err);
    alert("Pafta oluşturulamadı: " + message);
  } finally {
    if (scene) {
      scene.environment = null;
      scene.background = null;
      if (beforeMesh) scene.remove(beforeMesh);
      if (afterMesh) scene.remove(afterMesh);
    }
    if (bgTex) bgTex.dispose();
    if (envTex) envTex.dispose();
    if (roomEnv) roomEnv.dispose();
    if (renderer) {
      renderer.dispose();
      renderer.forceContextLoss();
    }
  }
}
