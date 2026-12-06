import { readFileSync, existsSync } from "node:fs";
import path from "node:path";
import {
  applyTools,
  buildRig,
  displacementMm,
  measuredEffect,
  TOOLS,
  zeroValues,
  type NoseRig,
} from "../src/lib/nose";
import { computeMeasurements, findExtraAnchors } from "../src/lib/measure";
import { subPositions } from "../src/lib/head";

// Gerçek iş klasörlerinin (head.glb, regions.json, vmap.json, subdiv.json) bulunduğu dizin.
// Yüz verisi repoya konmaz; çalıştırırken JOBS_DIR=/yol/jobs ile verin.
const JOBS_DIR = process.env.JOBS_DIR ?? path.resolve(process.cwd(), "jobs");

export const JOBS = [
  { id: "638f6adcee9a", label: "Kişi 1" },
  { id: "a9c023f175cc", label: "Kişi 2" },
  { id: "7edb499171e6", label: "Kişi 3" },
  { id: "9c90b7354bda", label: "Kişi 7" },
  { id: "6fedd6a3f57b", label: "Kişi 8" },
] as const;

export interface LoadedJobHead {
  id: string;
  label: string;
  base: Float32Array;
  subPos: Float32Array;
  subIndex: Uint32Array;
  parents: Int32Array | null;
  vmap: Int32Array;
  noseMask: number[] | null;
  nGlb: number;
  rig: NoseRig;
}

function parseGlbPositionsAndIndices(glbPath: string): {
  positions: Float32Array;
  indices: Uint32Array;
} {
  const buf = readFileSync(glbPath);
  if (buf.readUInt32LE(0) !== 0x46546c67) throw new Error(`Not a GLB: ${glbPath}`);
  const jsonLen = buf.readUInt32LE(12);
  const json = JSON.parse(buf.subarray(20, 20 + jsonLen).toString("utf8"));
  const binStart = 20 + jsonLen + 8;

  const prim = json.meshes[0].primitives[0];
  const posAcc = json.accessors[prim.attributes.POSITION];
  const posBv = json.bufferViews[posAcc.bufferView];
  const posOff = binStart + (posBv.byteOffset ?? 0) + (posAcc.byteOffset ?? 0);
  const positions = new Float32Array(posAcc.count * 3);
  for (let i = 0; i < posAcc.count * 3; i++) positions[i] = buf.readFloatLE(posOff + i * 4);

  const idxAcc = json.accessors[prim.indices];
  const idxBv = json.bufferViews[idxAcc.bufferView];
  const idxOff = binStart + (idxBv.byteOffset ?? 0) + (idxAcc.byteOffset ?? 0);
  const indices = new Uint32Array(idxAcc.count);
  if (idxAcc.componentType === 5125) {
    for (let i = 0; i < idxAcc.count; i++) indices[i] = buf.readUInt32LE(idxOff + i * 4);
  } else {
    for (let i = 0; i < idxAcc.count; i++) indices[i] = buf.readUInt16LE(idxOff + i * 2);
  }
  return { positions, indices };
}

export function loadJobHead(id: string, label: string): LoadedJobHead | null {
  const dir = path.join(JOBS_DIR, id);
  const glbPath = path.join(dir, "head.glb");
  if (!existsSync(glbPath)) return null;

  const { positions: P, indices: gi } = parseGlbPositionsAndIndices(glbPath);
  const nGlb = P.length / 3;
  const vmapPath = path.join(dir, "vmap.json");
  const vmapRaw: number[] = existsSync(vmapPath) ? JSON.parse(readFileSync(vmapPath, "utf8")) : [];
  const vmap =
    vmapRaw.length === nGlb ? Int32Array.from(vmapRaw) : Int32Array.from({ length: nGlb }, (_, i) => i);

  let nSub = 0;
  for (let i = 0; i < vmap.length; i++) nSub = Math.max(nSub, vmap[i] + 1);

  const subPos = new Float32Array(nSub * 3);
  for (let i = 0; i < vmap.length; i++) {
    subPos[3 * vmap[i]] = P[3 * i];
    subPos[3 * vmap[i] + 1] = P[3 * i + 1];
    subPos[3 * vmap[i] + 2] = P[3 * i + 2];
  }

  const subIndex = new Uint32Array(gi.length);
  for (let k = 0; k < gi.length; k++) subIndex[k] = vmap[gi[k]];

  const subdivPath = path.join(dir, "subdiv.json");
  const sd: { n_base?: number; parents?: number[] } = existsSync(subdivPath)
    ? JSON.parse(readFileSync(subdivPath, "utf8"))
    : {};
  let parents: Int32Array | null = null;
  let nBase = nSub;
  if (sd.parents && sd.n_base && sd.parents.length === 2 * nSub) {
    parents = Int32Array.from(sd.parents);
    nBase = sd.n_base;
  }

  const base = subPos.slice(0, nBase * 3);
  const regPath = path.join(dir, "regions.json");
  const regions: { nose_mask?: number[] } = existsSync(regPath)
    ? JSON.parse(readFileSync(regPath, "utf8"))
    : {};
  const noseMask = regions.nose_mask ?? null;

  const rig = buildRig(base, noseMask, { index: subIndex, parents });
  return { id, label, base, subPos, subIndex, parents, vmap, noseMask, nGlb, rig };
}

export type ZoneId =
  | "alin"
  | "glabella"
  | "nasion"
  | "sirt"
  | "uc"
  | "kanatlar"
  | "kolumella"
  | "ust_dudak"
  | "yanaklar"
  | "gozler";

export const ZONE_LABELS: Record<ZoneId, string> = {
  alin: "Alın (kaş üstü)",
  glabella: "Glabella (kaş arası)",
  nasion: "Nasion / Kök",
  sirt: "Burun sırtı",
  uc: "Burun ucu",
  kanatlar: "Kanatlar",
  kolumella: "Kolumella",
  ust_dudak: "Üst dudak",
  yanaklar: "Yanaklar",
  gozler: "Gözler/kapak",
};

export const ZONES_ORDER: ZoneId[] = [
  "alin",
  "glabella",
  "nasion",
  "sirt",
  "uc",
  "kanatlar",
  "kolumella",
  "ust_dudak",
  "yanaklar",
  "gozler",
];

// Ground-truth anatomical FLAME 5023 reference vertices (consistent across all FLAME heads):
// v3564 = nasal tip (pronasale)
// v3542 = true anatomical nasion (deepest midline point between eyes)
// v3551 = subnasale (bottom midline of FLAME nose_mask)
// v3548 = rhinion (mid-dorsum)
// v3508 = supratip
// v3704 / v3495 = glabella prominence (eyebrow level, ~10-15 mm above nasion)
// v3540 / v3786 / v3524 / v3550 = forehead (above eyebrow line, >16 mm above nasion)
// Note: eyeball meshes in FLAME 5023 are vertex indices >= 3931 (two spheres of ~546 verts each)!
// Let's verify eyeball vertex indices too, and classify front-of-face vertices accurately!

export function buildAnatomicalZones(h: LoadedJobHead): Record<ZoneId, number[]> {
  const base = h.base;
  const n = h.rig.n;
  const mask = new Set(h.noseMask ?? []);
  const midX = h.rig.anchors.midX;

  // True anatomical landmarks on FLAME 5023 (independent of buggy computeAnchors!)
  const yNas = base[3 * 3542 + 1];
  const zNas = base[3 * 3542 + 2];
  const yTip = base[3 * 3564 + 1];
  const zTip = base[3 * 3564 + 2];
  const ySub = base[3 * 3551 + 1];
  const zSub = base[3 * 3551 + 2];
  // Glabella upper edge ≈ eyebrow line = y of v3495 (or yNas + 15 mm)
  const yBrow = Math.max(base[3 * 3495 + 1], yNas + 0.015);
  // Top of nose_mask midline = v3560 (~6-7 mm below nasion)
  const yMaskTop = base[3 * 3560 + 1];
  // Supratip level (~6 mm above tip)
  const ySupra = base[3 * 3508 + 1];

  // Note: FLAME 5023 vertices 3931..5022 are eyeballs (left & right eyeball spheres)!
  // Let's also detect eyelid vertices geometrically around the eye sockets.
  const zones: Record<ZoneId, number[]> = {
    alin: [],
    glabella: [],
    nasion: [],
    sirt: [],
    uc: [],
    kanatlar: [],
    kolumella: [],
    ust_dudak: [],
    yanaklar: [],
    gozler: [],
  };

  for (let i = 0; i < n; i++) {
    const x = base[3 * i];
    const y = base[3 * i + 1];
    const z = base[3 * i + 2];
    const ax = Math.abs(x - midX);

    // Exclude back of head / neck / ears
    if (z < zNas - 0.035) continue;

    // Eyeballs in FLAME (v >= 3931)
    if (i >= 3931) {
      zones.gozler.push(i);
      continue;
    }

    // 1) Alın (above eyebrow line, y > yBrow + 2 mm, front of face)
    if (y > yBrow + 0.002 && ax < 0.065 && z > zNas - 0.03) {
      zones.alin.push(i);
      continue;
    }

    // 2) Glabella (between eyebrows: y in [yNas + 5 mm, yBrow + 2 mm], |x - midX| <= 16 mm)
    if (y > yNas + 0.005 && y <= yBrow + 0.002 && ax <= 0.016) {
      zones.glabella.push(i);
      continue;
    }

    // 3) Gözler / göz kapakları (outside nose mask, lateral to nasion/glabella: |x| in [12, 48] mm, y in [yNas - 14 mm, yBrow + 2 mm])
    if (!mask.has(i) && ax >= 0.012 && ax <= 0.048 && y >= yNas - 0.014 && y <= yBrow + 0.002) {
      zones.gozler.push(i);
      continue;
    }

    // 4) Nasion / burun kökü: |x - midX| <= 12 mm, y in [yMaskTop - 1 mm, yNas + 5 mm]
    if (ax <= 0.012 && y >= yMaskTop - 0.001 && y <= yNas + 0.005) {
      zones.nasion.push(i);
      continue;
    }

    // Inside nose_mask (or very close anterior nasal surface)
    if (mask.has(i)) {
      // Kolumella: midline below tip down to subnasale
      if (ax <= 0.006 && y < yTip - 0.002 && y >= ySub - 0.002) {
        zones.kolumella.push(i);
      }
      // Burun ucu: around tip (not lateral wings, not dorsum)
      else if (ax <= 0.009 && y >= yTip - 0.004 && y <= yTip + 0.007 && z >= zSub + 0.006) {
        zones.uc.push(i);
      }
      // Kanatlar: lateral lower nose (nostrils, alar base, alar rim — at or below tip level + 3 mm)
      else if (ax > 0.006 && y <= yTip + 0.003 && y >= ySub - 0.004) {
        zones.kanatlar.push(i);
      }
      // Burun sırtı (dorsum + upper/lower lateral nasal sidewalls inside nose_mask)
      else {
        zones.sirt.push(i);
      }
      continue;
    }

    // Outside nose_mask below nose/eyes:
    // 5) Üst dudak: below subnasale, |x - midX| <= 26 mm, y in [ySub - 22 mm, ySub + 2 mm]
    if (y < ySub + 0.002 && y >= ySub - 0.022 && ax <= 0.026) {
      zones.ust_dudak.push(i);
      continue;
    }

    // 6) Yanaklar: outside nose_mask, lateral to nose and upper lip, below eyes
    if (y < yNas - 0.014 && y >= ySub - 0.025 && ax <= 0.060 && ax >= 0.010) {
      zones.yanaklar.push(i);
      continue;
    }
  }

  return zones;
}

// Expected (allowed) primary zones per tool — movement > 0.3 mm outside these counts as leakage
const ALLOWED_ZONES: Record<string, Set<ZoneId>> = {
  hump: new Set(["sirt", "nasion"]), // upper/mid bridge; slight blend to nasion edge ok, NOT glabella/forehead/eyes/cheeks/tip
  tipProjection: new Set(["uc", "kolumella", "kanatlar", "sirt"]), // tip + adjacent supratip/columella/ala blend
  tipRotation: new Set(["uc", "kolumella", "kanatlar", "sirt"]), // tip + columella + lower nose; NOT upper lip/cheeks/glabella
  tipWidth: new Set(["uc", "kanatlar", "kolumella", "sirt"]),
  alarBase: new Set(["kanatlar", "kolumella"]), // alar base; NOT cheeks/upper lip!
  dorsumWidth: new Set(["sirt", "nasion"]), // dorsum/sidewalls; NOT cheeks/eyes/glabella!
  radix: new Set(["nasion", "sirt"]), // nasion & upper dorsum transition; NOT forehead/glabella/eyes!
  length: new Set(["uc", "kolumella", "kanatlar", "sirt"]), // lower nose; NOT upper lip/cheeks/glabella!
  columella: new Set(["kolumella", "uc", "kanatlar"]), // columella; NOT upper lip!
  alarFlare: new Set(["kanatlar", "uc", "kolumella"]), // alar rims; NOT cheeks/upper lip!
  deviation: new Set(["nasion", "sirt", "uc", "kanatlar", "kolumella"]), // whole nose; NOT cheeks/lips/forehead/eyes!
  supratip: new Set(["sirt", "uc"]), // supratip break; NOT cheeks/eyes/kanatlar!
};

function runFullAudit() {
  const heads = JOBS.map((j) => loadJobHead(j.id, j.label)).filter(
    (h): h is LoadedJobHead => h !== null,
  );

  // Verify zone counts on Kişi 2
  const sampleZones = buildAnatomicalZones(heads[1]);
  console.log("=== ANATOMICAL ZONE VERTEX COUNTS (Kişi 2) ===");
  for (const z of ZONES_ORDER) {
    console.log(`  ${z.padEnd(10)} (${ZONE_LABELS[z].padEnd(20)}): ${sampleZones[z].length} verts`);
  }

  // Also check vmap / subdivision propagation fidelity for one tool
  {
    const h = heads[0];
    const pBase = applyTools(h.rig, { ...zeroValues(), tipProjection: 4 });
    const sp = subPositions({ base: h.base, subPos: h.subPos, parents: h.parents }, pBase);
    let maxSubDiff = 0;
    for (let s = 0; s < h.subPos.length / 3; s++) {
      const d = Math.hypot(
        sp[3 * s] - h.subPos[3 * s],
        sp[3 * s + 1] - h.subPos[3 * s + 1],
        sp[3 * s + 2] - h.subPos[3 * s + 2],
      ) * 1000;
      if (d > maxSubDiff) maxSubDiff = d;
    }
    console.log(`\nSubdivision check (Kişi 1, tipProjection +4mm): max subPos disp = ${maxSubDiff.toFixed(3)} mm (base tip = ${measuredEffect(h.rig, "tipProjection", 4).toFixed(3)} mm)`);
  }

  console.log("\n=== FULL 12-TOOL NUMERICAL AUDIT (5 REAL HEADS, MIN & MAX) ===");
  for (const tool of TOOLS) {
    console.log(`\n${"=".repeat(90)}`);
    console.log(`TOOL: ${tool.id} (${tool.label}) | kind=${tool.kind} | range=[${tool.min}, ${tool.max}] ${tool.unit} | view=${tool.view}`);
    console.log(`${"=".repeat(90)}`);

    const testVals = tool.min === 0 ? [tool.max] : [tool.min, tool.max];
    for (const val of testVals) {
      console.log(`\n  --- Value: ${val > 0 ? "+" : ""}${val} ${tool.unit} ---`);
      const worstZoneMax: Record<ZoneId, number> = Object.fromEntries(ZONES_ORDER.map((z) => [z, 0])) as Record<ZoneId, number>;
      const worstZoneMean: Record<ZoneId, number> = Object.fromEntries(ZONES_ORDER.map((z) => [z, 0])) as Record<ZoneId, number>;
      const worstZoneWho: Record<ZoneId, string> = Object.fromEntries(ZONES_ORDER.map((z) => [z, ""])) as Record<ZoneId, string>;

      for (const h of heads) {
        const zones = buildAnatomicalZones(h);
        const vals = zeroValues();
        vals[tool.id] = val;
        const p = applyTools(h.rig, vals);
        const disp = displacementMm(h.rig, p);
        const meas = measuredEffect(h.rig, tool.id, val);

        // Also measure true anatomical landmark displacement!
        const extra = findExtraAnchors(h.base, h.rig.anchors);
        const mB = computeMeasurements(h.base, h.rig.anchors, extra);
        const mA = computeMeasurements(p, h.rig.anchors, extra);

        // True anatomical nasion (v3542), rhinion (v3548), tip (v3564), glabella (v3704/v3495), forehead (v3786)
        const dTrueNas = disp[3542];
        const dTrueRhin = disp[3548];
        const dTrueTip = disp[3564];
        const dTrueGlab = Math.max(disp[3704], disp[3495]);
        const dForehead = disp[3786];

        const zoneStats: string[] = [];
        const leaks: string[] = [];
        for (const z of ZONES_ORDER) {
          let zMax = 0;
          let zSum = 0;
          let zMaxV = -1;
          for (const vi of zones[z]) {
            const d = disp[vi];
            zSum += d;
            if (d > zMax) {
              zMax = d;
              zMaxV = vi;
            }
          }
          const zMean = zones[z].length ? zSum / zones[z].length : 0;
          if (zMax > worstZoneMax[z]) {
            worstZoneMax[z] = zMax;
            worstZoneMean[z] = zMean;
            worstZoneWho[z] = `${h.label}(v${zMaxV})`;
          }
          if (zMax >= 0.1) {
            zoneStats.push(`${z}:${zMax.toFixed(2)}/${zMean.toFixed(2)}`);
          }
          if (!ALLOWED_ZONES[tool.id].has(z) && zMax > 0.3) {
            leaks.push(`${z}=${zMax.toFixed(2)}mm(v${zMaxV})`);
          }
        }

        // Max overall displacement vertex
        let maxAll = 0, maxAllV = -1;
        for (let i = 0; i < disp.length; i++) {
          if (disp[i] > maxAll) { maxAll = disp[i]; maxAllV = i; }
        }

        const extraInfo =
          tool.id === "tipRotation"
            ? ` ΔNL=${(mA.nasolabial - mB.nasolabial).toFixed(1)}°`
            : tool.id === "radix"
              ? ` trueNas(v3542)=${dTrueNas.toFixed(2)}mm glab=${dTrueGlab.toFixed(2)}mm forehead(v3786)=${dForehead.toFixed(2)}mm ΔNF=${(mA.nasofrontal - mB.nasofrontal).toFixed(1)}°`
              : tool.id === "hump"
                ? ` trueRhin(v3548)=${dTrueRhin.toFixed(2)}mm`
                : tool.id === "length"
                  ? ` Δlen=${(mA.length - mB.length).toFixed(2)}mm trueTip=${dTrueTip.toFixed(2)}mm`
                  : "";

        console.log(
          `    ${h.label}: measured=${meas.toFixed(2)}${tool.unit} | maxAll=${maxAll.toFixed(2)}mm(v${maxAllV})${extraInfo}`,
        );
        console.log(`      zones(max/mean mm): ${zoneStats.join(", ")}`);
        if (leaks.length > 0) {
          console.log(`      >>> LEAK (>0.3mm): ${leaks.join(", ")}`);
        }
      }

      console.log(`    [WORST ACROSS 5 HEADS for ${tool.id}=${val}]:`);
      const summary = ZONES_ORDER.filter((z) => worstZoneMax[z] >= 0.05)
        .map((z) => {
          const isLeak = !ALLOWED_ZONES[tool.id].has(z) && worstZoneMax[z] > 0.3;
          return `${isLeak ? "!!" : ""}${z}:${worstZoneMax[z].toFixed(2)}mm(${worstZoneWho[z]})`;
        })
        .join(" | ");
      console.log(`      ${summary}`);
    }
  }
}

if (process.env.AUDIT_RUN === "1") {
  runFullAudit();
}
