// 3D ölçüm katmanı (Canvas içine yerleştirilir) ve klinik aralık rozetli ölçüm tablosu.
import { Html, Line } from "@react-three/drei";
import { useMemo } from "react";
import {
  CLINICAL_RANGES,
  evaluateMeasure,
  hasSurgicalLimitWarning,
  SURGICAL_LIMIT_WARNING,
  type MeasureKey,
  type Measurements,
} from "../lib/measure";
import type { Vec3 } from "../lib/nose";

const MARKER_RADIUS = 0.0008; // 0,8 mm
const LINE_RENDER_ORDER = 10;
const MARKER_RENDER_ORDER = 11;

const fmtDeg = (v: number): string => `${Math.round(v)}°`;
const fmtMm = (v: number): string => `${v.toFixed(1).replace(".", ",")} mm`;
const fmtRatio = (v: number): string => v.toFixed(2).replace(".", ",");

export default function MeasureOverlay({
  m,
  color = "#3b7a86",
}: {
  m: Measurements;
  color?: string;
}): JSX.Element {
  const { points } = m;

  const geometryData = useMemo(() => {
    const { glabella, nasion, tip, subnasale, columella, lip, alarL, alarR } = points;

    const nasofrontalLine: Vec3[] = [glabella, nasion, tip];
    const nasolabialLine: Vec3[] = [columella, subnasale, lip];
    // Uzunluk çizgisi (kesikli) nazofrontal kolla çakışmasın diye 2 mm öne alınır
    const lengthLine: Vec3[] = [
      [nasion[0], nasion[1], nasion[2] + 0.002],
      [tip[0], tip[1], tip[2] + 0.002],
    ];
    const alarLine: Vec3[] = [alarL, alarR];

    const markers: ReadonlyArray<{ key: string; pos: Vec3 }> = [
      { key: "glabella", pos: glabella },
      { key: "nasion", pos: nasion },
      { key: "tip", pos: tip },
      { key: "subnasale", pos: subnasale },
      { key: "columella", pos: columella },
      { key: "lip", pos: lip },
      { key: "alarL", pos: alarL },
      { key: "alarR", pos: alarR },
    ];

    const labelPos = {
      nasofrontal: [nasion[0] + 0.012, nasion[1] + 0.008, nasion[2] + 0.014] as Vec3,
      length: [
        (nasion[0] + tip[0]) / 2 - 0.014,
        (nasion[1] + tip[1]) / 2 + 0.003,
        (nasion[2] + tip[2]) / 2 + 0.014,
      ] as Vec3,
      tipProjection: [tip[0] + 0.014, tip[1] + 0.003, tip[2] + 0.014] as Vec3,
      nasolabial: [subnasale[0] + 0.012, subnasale[1] - 0.01, subnasale[2] + 0.016] as Vec3,
      alarWidth: [
        alarR[0] - 0.014,
        (alarL[1] + alarR[1]) / 2 - 0.004,
        Math.max(alarL[2], alarR[2]) + 0.008,
      ] as Vec3,
    };

    return { nasofrontalLine, nasolabialLine, lengthLine, alarLine, markers, labelPos };
  }, [points]);

  const labels: ReadonlyArray<{ key: string; pos: Vec3; text: string }> = [
    { key: "nasofrontal", pos: geometryData.labelPos.nasofrontal, text: `NF ${fmtDeg(m.nasofrontal)}` },
    { key: "nasolabial", pos: geometryData.labelPos.nasolabial, text: `NL ${fmtDeg(m.nasolabial)}` },
    { key: "length", pos: geometryData.labelPos.length, text: `U ${fmtMm(m.length)}` },
    {
      key: "tipProjection",
      pos: geometryData.labelPos.tipProjection,
      text: `UP ${fmtMm(m.tipProjection)} · G ${fmtRatio(m.goodeRatio)}`,
    },
    { key: "alarWidth", pos: geometryData.labelPos.alarWidth, text: `KT ${fmtMm(m.alarWidth)}` },
  ];

  return (
    <group>
      <Line
        points={geometryData.nasofrontalLine}
        color={color}
        lineWidth={2}
        depthTest={false}
        depthWrite={false}
        renderOrder={LINE_RENDER_ORDER}
      />
      <Line
        points={geometryData.nasolabialLine}
        color={color}
        lineWidth={2}
        depthTest={false}
        depthWrite={false}
        renderOrder={LINE_RENDER_ORDER}
      />
      <Line
        points={geometryData.lengthLine}
        color={color}
        lineWidth={2}
        dashed
        dashSize={0.0025}
        gapSize={0.002}
        depthTest={false}
        depthWrite={false}
        renderOrder={LINE_RENDER_ORDER}
      />
      <Line
        points={geometryData.alarLine}
        color={color}
        lineWidth={2}
        depthTest={false}
        depthWrite={false}
        renderOrder={LINE_RENDER_ORDER}
      />

      {geometryData.markers.map((mk) => (
        <mesh key={mk.key} position={mk.pos} renderOrder={MARKER_RENDER_ORDER}>
          <sphereGeometry args={[MARKER_RADIUS, 12, 12]} />
          <meshBasicMaterial color={color} depthTest={false} depthWrite={false} />
        </mesh>
      ))}

      {labels.map((lb) => (
        <Html
          key={lb.key}
          position={lb.pos}
          center
          distanceFactor={0.14}
          zIndexRange={[20, 0]}
          pointerEvents="none"
        >
          <span className="inline-block font-mono text-[10px] leading-none whitespace-nowrap px-1.5 py-0.5 rounded-full bg-white/95 border border-line text-ink shadow-sm select-none pointer-events-none">
            {lb.text}
          </span>
        </Html>
      ))}
    </group>
  );
}

type TableRowDef = {
  label: string;
  key: MeasureKey;
  unit: "°" | "mm" | "";
  eps: number;
};

const TABLE_ROWS: ReadonlyArray<TableRowDef> = [
  { label: "Nazofrontal açı", key: "nasofrontal", unit: "°", eps: 0.5 },
  { label: "Nazolabial açı", key: "nasolabial", unit: "°", eps: 0.5 },
  { label: "Goode oranı", key: "goodeRatio", unit: "", eps: 0.005 },
  { label: "Uç projeksiyonu", key: "tipProjection", unit: "mm", eps: 0.05 },
  { label: "Burun uzunluğu", key: "length", unit: "mm", eps: 0.05 },
  { label: "Kanat tabanı genişliği", key: "alarWidth", unit: "mm", eps: 0.05 },
];

function fmtCell(v: number, unit: "°" | "mm" | ""): string {
  if (unit === "°") return fmtDeg(v);
  if (unit === "mm") return fmtMm(v);
  return fmtRatio(v);
}

/** Klinik ideal aralık rozetli ve cerrahi sınır uyarılı öncesi/sonrası ölçüm tablosu. */
export function MeasureTable({ before, after }: { before: Measurements; after: Measurements }): JSX.Element {
  const limitExceeded = hasSurgicalLimitWarning(after);
  return (
    <div>
      <table className="w-full text-sm">
        <thead>
          <tr className="label text-left">
            <th className="font-normal py-1">Ölçüm</th>
            <th className="font-normal text-right">Öncesi</th>
            <th className="font-normal text-right">Sonrası</th>
            <th className="font-normal text-right">Fark</th>
            <th className="font-normal text-right pl-2">İdeal</th>
          </tr>
        </thead>
        <tbody className="tabular-nums">
          {TABLE_ROWS.map((row) => {
            const d = after[row.key] - before[row.key];
            const changed = Math.abs(d) >= row.eps;
            const range = CLINICAL_RANGES[row.key];
            const status = evaluateMeasure(row.key, after[row.key]);
            return (
              <tr key={row.key} className="border-t border-line">
                <td className="py-1.5 pr-2">
                  <div>{row.label}</div>
                  {range?.note && (
                    <div className="text-[10px] text-slate-400 leading-tight">{range.note}</div>
                  )}
                </td>
                <td className="text-right whitespace-nowrap">{fmtCell(before[row.key], row.unit)}</td>
                <td className="text-right font-semibold whitespace-nowrap">{fmtCell(after[row.key], row.unit)}</td>
                <td className={`text-right whitespace-nowrap ${changed ? "text-teal-dark font-semibold" : "text-slate-400"}`}>
                  {changed ? (d > 0 ? "+" : "−") + fmtCell(Math.abs(d), row.unit) : "—"}
                </td>
                <td className="text-right pl-2 whitespace-nowrap">
                  {range ? (
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 font-mono text-[10px] border ${
                        status === "ideal"
                          ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                          : "bg-amber-50 text-amber-800 border-amber-300"
                      }`}
                      title={status === "ideal" ? "Klinik ideal aralıkta" : "Klinik ideal aralık dışında"}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          status === "ideal" ? "bg-emerald-500" : "bg-amber-500"
                        }`}
                      />
                      {range.rangeLabel}
                    </span>
                  ) : status === "extreme" ? (
                    <span className="inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 font-mono text-[10px] border bg-amber-50 text-amber-800 border-amber-300">
                      <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
                      Sınır dışı
                    </span>
                  ) : (
                    <span className="text-slate-300">—</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {limitExceeded && (
        <div
          role="alert"
          className="mt-2 rounded-xl border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-medium text-amber-900"
        >
          ⚠ {SURGICAL_LIMIT_WARNING}
        </div>
      )}
    </div>
  );
}
