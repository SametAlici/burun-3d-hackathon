import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { deflateSync } from "node:zlib";
import { applyTools, displacementMm, TOOLS, zeroValues } from "../src/lib/nose";
import { baseNormals, subPositions, subScalar } from "../src/lib/head";
import { loadJobHead, type LoadedJobHead } from "./audit_tools";

// Pure-Node PNG encoder (RGBA)
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(buf: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)), false);
  return out;
}

function encodePng(w: number, h: number, rgba: Uint8Array): Buffer {
  const raw = new Uint8Array((w * 4 + 1) * h);
  for (let y = 0; y < h; y++) {
    const rowOff = y * (w * 4 + 1);
    raw[rowOff] = 0;
    raw.set(rgba.subarray(y * w * 4, (y + 1) * w * 4), rowOff + 1);
  }
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, w, false);
  dv.setUint32(4, h, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const c1 = pngChunk("IHDR", ihdr);
  const c2 = pngChunk("IDAT", deflateSync(raw));
  const c3 = pngChunk("IEND", new Uint8Array(0));
  return Buffer.concat([sig, c1, c2, c3]);
}

// Same color ramp as Editor.tsx diffColor (0 mm light gray → 0.3 mm pale cyan → 1.5 mm teal → 3 mm orange → 5 mm red)
function diffColor(mm: number): [number, number, number] {
  const stops: [number, [number, number, number]][] = [
    [0, [0.9, 0.92, 0.93]],
    [0.15, [0.85, 0.9, 0.91]],
    [0.5, [0.45, 0.72, 0.76]],
    [1.5, [0.23, 0.48, 0.53]],
    [3, [0.93, 0.55, 0.2]],
    [5, [0.8, 0.2, 0.15]],
  ];
  let i = 0;
  while (i < stops.length - 2 && mm > stops[i + 1][0]) i++;
  const [a, ca] = stops[i];
  const [b, cb] = stops[i + 1];
  const t = Math.max(0, Math.min(1, (mm - a) / (b - a)));
  return [
    ca[0] + (cb[0] - ca[0]) * t,
    ca[1] + (cb[1] - ca[1]) * t,
    ca[2] + (cb[2] - ca[2]) * t,
  ];
}

// Simple orthographic software rasterizer with Gouraud shading + z-buffer (pure model render, no textures)
function renderView(
  pos: Float32Array,
  nrm: Float32Array,
  index: Uint32Array,
  disp: Float32Array,
  view: "front" | "profile",
  center: [number, number, number],
  halfExtent: number,
  w: number,
  h: number,
  rgba: Uint8Array,
  xOff: number,
  strideW: number,
) {
  const zbuf = new Float32Array(w * h).fill(-Infinity);
  const scale = Math.min(w, h) / (2 * halfExtent);
  const cx = w * 0.5;
  const cy = h * 0.5;
  // Project world point -> (sx, sy, depth)
  const proj = (i: number): [number, number, number, number, number, number] => {
    const x = pos[3 * i] - center[0];
    const y = pos[3 * i + 1] - center[1];
    const z = pos[3 * i + 2] - center[2];
    const nx = nrm[3 * i];
    const ny = nrm[3 * i + 1];
    const nz = nrm[3 * i + 2];
    if (view === "front") {
      return [cx + x * scale, cy - y * scale, z, nx, ny, nz];
    } else {
      // Left profile (looking from -x toward +x): nose points right (+z -> +sx), depth = -x (right-handed!)
      return [cx + z * scale, cy - y * scale, -x, nz, ny, -nx];
    }
  };

  // Key light slightly above and front of camera
  const lx = -0.25, ly = 0.45, lz = 0.86;

  for (let f = 0; f < index.length; f += 3) {
    const ia = index[f], ib = index[f + 1], ic = index[f + 2];
    const pa = proj(ia), pb = proj(ib), pc = proj(ic);

    // 2D signed area (backface cull in screen space; y goes down)
    const area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
    if (area >= 0) continue; // screen y is flipped, so CCW front faces have area < 0

    const minX = Math.max(0, Math.floor(Math.min(pa[0], pb[0], pc[0])));
    const maxX = Math.min(w - 1, Math.ceil(Math.max(pa[0], pb[0], pc[0])));
    const minY = Math.max(0, Math.floor(Math.min(pa[1], pb[1], pc[1])));
    const maxY = Math.min(h - 1, Math.ceil(Math.max(pa[1], pb[1], pc[1])));
    if (minX > maxX || minY > maxY) continue;

    const shade = (p: [number, number, number, number, number, number]) => {
      const ndl = Math.max(0, p[3] * lx + p[4] * ly + p[5] * lz);
      return 0.32 + 0.68 * ndl;
    };
    const sa = shade(pa), sb = shade(pb), sc = shade(pc);
    const ca = diffColor(disp[ia]), cb = diffColor(disp[ib]), cc = diffColor(disp[ic]);

    const invArea = 1 / area;
    for (let py = minY; py <= maxY; py++) {
      const y = py + 0.5;
      for (let px = minX; px <= maxX; px++) {
        const x = px + 0.5;
        const w0 = ((pb[0] - x) * (pc[1] - y) - (pb[1] - y) * (pc[0] - x)) * invArea;
        const w1 = ((pc[0] - x) * (pa[1] - y) - (pc[1] - y) * (pa[0] - x)) * invArea;
        const w2 = 1 - w0 - w1;
        if (w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4) continue;
        const z = w0 * pa[2] + w1 * pb[2] + w2 * pc[2];
        const zi = py * w + px;
        if (z <= zbuf[zi]) continue;
        zbuf[zi] = z;

        const sh = w0 * sa + w1 * sb + w2 * sc;
        const r = Math.min(255, Math.max(0, Math.round((w0 * ca[0] + w1 * cb[0] + w2 * cc[0]) * sh * 255)));
        const g = Math.min(255, Math.max(0, Math.round((w0 * ca[1] + w1 * cb[1] + w2 * cc[1]) * sh * 255)));
        const b = Math.min(255, Math.max(0, Math.round((w0 * ca[2] + w1 * cb[2] + w2 * cc[2]) * sh * 255)));
        const off = (py * strideW + (xOff + px)) * 4;
        rgba[off] = r;
        rgba[off + 1] = g;
        rgba[off + 2] = b;
        rgba[off + 3] = 255;
      }
    }
  }
}

function renderPairPng(head: LoadedJobHead, pBase: Float32Array, outPath: string) {
  const sp = subPositions({ base: head.base, subPos: head.subPos, parents: head.parents }, pBase);
  const nrm = baseNormals(sp, head.subIndex);
  const dBase = displacementMm(head.rig, pBase);
  const dSub = subScalar(
    { base: head.base, subPos: head.subPos, parents: head.parents } as never,
    dBase,
  );

  // Center on nose/face region (between subnasale and glabella)
  const midX = head.rig.anchors.midX;
  const tipY = head.base[3 * head.rig.anchors.tip + 1];
  const tipZ = head.base[3 * head.rig.anchors.tip + 2];
  const center: [number, number, number] = [midX, tipY + 0.022, tipZ - 0.032];
  const halfExtent = 0.088; // ±8.8 cm -> shows forehead, eyes, nose, lips, cheeks clearly

  const panelW = 360;
  const panelH = 380;
  const totalW = panelW * 2 + 8;
  const rgba = new Uint8Array(totalW * panelH * 4);
  // White-gray studio background
  for (let i = 0; i < totalW * panelH; i++) {
    rgba[4 * i] = 247;
    rgba[4 * i + 1] = 249;
    rgba[4 * i + 2] = 251;
    rgba[4 * i + 3] = 255;
  }
  // Divider line
  for (let y = 0; y < panelH; y++) {
    for (let x = panelW; x < panelW + 8; x++) {
      const off = (y * totalW + x) * 4;
      rgba[off] = 225; rgba[off + 1] = 231; rgba[off + 2] = 238; rgba[off + 3] = 255;
    }
  }

  renderView(sp, nrm, head.subIndex, dSub, "profile", center, halfExtent, panelW, panelH, rgba, 0, totalW);
  renderView(sp, nrm, head.subIndex, dSub, "front", center, halfExtent, panelW, panelH, rgba, panelW + 8, totalW);

  // Add compact legend bar at bottom (0 → 5 mm)
  const barW = 180, barH = 10, bx0 = Math.floor((totalW - barW) / 2), by0 = panelH - 18;
  for (let x = 0; x < barW; x++) {
    const mm = (x / (barW - 1)) * 5;
    const [r, g, b] = diffColor(mm);
    for (let y = 0; y < barH; y++) {
      const off = ((by0 + y) * totalW + (bx0 + x)) * 4;
      rgba[off] = Math.round(r * 255);
      rgba[off + 1] = Math.round(g * 255);
      rgba[off + 2] = Math.round(b * 255);
      rgba[off + 3] = 255;
    }
  }

  writeFileSync(outPath, encodePng(totalW, panelH, rgba));
}

const outDir = path.resolve(process.cwd(), "../docs/arac_denetim");
mkdirSync(outDir, { recursive: true });

// Use Kişi 8 (6fedd6a3f57b) — the exact head where radix previously jumped to the forehead!
const head = loadJobHead("6fedd6a3f57b", "Kişi 8")!;
for (const tool of TOOLS) {
  const val = tool.kind === "symmetry" ? 100 : Math.abs(tool.max) >= Math.abs(tool.min) ? tool.max : tool.min;
  const vals = zeroValues();
  vals[tool.id] = val;
  const p = applyTools(head.rig, vals);
  const fname = `${tool.id}_${val > 0 ? "plus" : "minus"}${Math.abs(val)}.png`;
  renderPairPng(head, p, path.join(outDir, fname));
  console.log(`Saved docs/arac_denetim/${fname}`);
}
