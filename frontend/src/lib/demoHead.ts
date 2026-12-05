// FLAME/sunucu yokken arayüzü geliştirmek ve test etmek için prosedürel demo kafa.
// Kanonik çerçeve (metre, y yukarı, z ileri). Belirgin kemerli bir burnu vardır.

export interface DemoHead {
  positions: Float32Array;
  index: Uint32Array;
  colors: Float32Array;
  noseMask: number[];
}

const g = (x: number, s: number) => Math.exp(-(x * x) / (2 * s * s));
const clamp01 = (t: number) => Math.max(0, Math.min(1, t));

/** Burun yüksekliği (yüzeyden öne çıkıntı, m) — x,y yüz düzleminde. */
function noseHeight(x: number, y: number): number {
  const yN = 0.022, yT = -0.03, yS = -0.042; // nasion, uç, subnasale
  let prof = 0;
  if (y <= yN && y >= yT) {
    const t = (yN - y) / (yN - yT);
    prof = 0.004 + 0.022 * Math.pow(t, 1.25) + 0.0035 * g(t - 0.48, 0.13); // kemer
  } else if (y < yT && y >= yS) {
    const t = (yT - y) / (yT - yS);
    prof = (0.026 + 0.0035 * g(1 - 0.48, 0.13)) * (1 - t * t * (3 - 2 * t));
  } else if (y > yN) {
    prof = 0.004 * g(y - yN, 0.006);
  }
  const t = clamp01((yN - y) / (yN - yS));
  const wid = 0.0055 + 0.0085 * t;
  let h = prof * g(x, wid);
  // burun kanatları (alar lobüller)
  h += 0.0085 * g(Math.abs(x) - 0.0155, 0.0055) * g(y + 0.036, 0.0065);
  return h;
}

export function makeDemoHead(nLat = 160, nLon = 220): DemoHead {
  const a = 0.078, b = 0.108, c = 0.094;
  const pos: number[] = [];
  const col: number[] = [];
  const mask: number[] = [];
  // kutuplar hariç enlem halkaları + 2 kutup
  for (let i = 1; i < nLat; i++) {
    const th = (Math.PI * i) / nLat; // 0 = tepe
    for (let j = 0; j < nLon; j++) {
      const ph = (2 * Math.PI * j) / nLon;
      let x = a * Math.sin(th) * Math.sin(ph);
      let y = b * Math.cos(th);
      let z = c * Math.sin(th) * Math.cos(ph);
      let skin: [number, number, number] = [0.86, 0.69, 0.6];
      if (z > 0) {
        const front = clamp01(z / c - 0.55) / 0.45;
        const nh = noseHeight(x, y) * front;
        let d = nh;
        d += 0.0065 * g(y - 0.036, 0.007) * g(x, 0.05) * front;                 // kaş kemeri
        d -= 0.007 * (g(Math.abs(x) - 0.032, 0.011) * g(y - 0.018, 0.008)) * front; // göz çukuru
        d += 0.006 * g(y + 0.062, 0.006) * g(x, 0.022) * front;                  // dudaklar
        d += 0.004 * g(y + 0.098, 0.012) * g(x, 0.03) * front;                   // çene
        z += d;
        if (nh > 0.0007) mask.push(pos.length / 3);
        const lip = g(y + 0.062, 0.0045) * g(x, 0.02) * front;
        skin = [skin[0] - 0.05 * lip, skin[1] - 0.25 * lip, skin[2] - 0.15 * lip];
        const brow = g(y - 0.04, 0.003) * g(Math.abs(x) - 0.032, 0.014) * front;
        skin = [skin[0] - 0.45 * brow, skin[1] - 0.4 * brow, skin[2] - 0.35 * brow];
      }
      if (y > 0.055) {
        const hair = clamp01((y - 0.055) / 0.01) * (z < 0.06 ? 1 : clamp01((0.075 - z) / 0.015));
        skin = [skin[0] * (1 - hair) + 0.32 * hair, skin[1] * (1 - hair) + 0.23 * hair, skin[2] * (1 - hair) + 0.18 * hair];
      }
      pos.push(x, y, z);
      col.push(...skin);
    }
  }
  const top = pos.length / 3;
  pos.push(0, b, 0);
  col.push(0.32, 0.23, 0.18);
  const bot = top + 1;
  pos.push(0, -b, 0);
  col.push(0.86, 0.69, 0.6);

  const idx: number[] = [];
  const ring = (i: number, j: number) => (i - 1) * nLon + (j % nLon);
  for (let i = 1; i < nLat - 1; i++) {
    for (let j = 0; j < nLon; j++) {
      const a0 = ring(i, j), a1 = ring(i, j + 1), b0 = ring(i + 1, j), b1 = ring(i + 1, j + 1);
      idx.push(a0, b0, a1, a1, b0, b1);
    }
  }
  for (let j = 0; j < nLon; j++) {
    idx.push(top, ring(1, j), ring(1, j + 1));
    idx.push(bot, ring(nLat - 1, j + 1), ring(nLat - 1, j));
  }
  return { positions: new Float32Array(pos), index: new Uint32Array(idx), colors: new Float32Array(col), noseMask: mask };
}
