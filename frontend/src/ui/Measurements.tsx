// 3D ölçüm katmanı (Canvas içine yerleştirilir): açı/uzunluk çizgileri, nokta işaretleri ve Türkçe etiketler.
import { Html, Line } from "@react-three/drei";
import { useMemo } from "react";
import type { Measurements } from "../lib/measure";
import type { Vec3 } from "../lib/nose";

const MARKER_RADIUS = 0.0008; // 0,8 mm
const LINE_RENDER_ORDER = 10;
const MARKER_RENDER_ORDER = 11;

const fmtDeg = (v: number): string => `${Math.round(v)}°`;
const fmtMm = (v: number): string => `${v.toFixed(1).replace(".", ",")} mm`;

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
    { key: "tipProjection", pos: geometryData.labelPos.tipProjection, text: `UP ${fmtMm(m.tipProjection)}` },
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
