import { Html } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { useCallback, useEffect, useMemo, useRef, type MutableRefObject, type PointerEvent } from "react";
import * as THREE from "three";
import { createHandleBinding, dragHandleValues, handlePosition, isProfileDirection, stepHandleValues, type HandleBinding, type NoseHandle } from "../lib/directManipulation";
import { applyTools, formatValue, type NoseRig, type ToolValues } from "../lib/nose";
import { setCameraEditing, type CamState } from "./HeadCanvas";
import "./noseHandles.css";

interface Props {
  rig: NoseRig;
  positions: Float32Array;
  values: ToolValues;
  getValues: () => ToolValues;
  cam: MutableRefObject<CamState>;
  onPreview: (values: ToolValues) => void;
  onCommit: (values: ToolValues) => void;
  onBegin: (kind: NoseHandle) => void;
}
interface Gesture {
  pointerId: number;
  element: HTMLButtonElement;
  binding: HandleBinding;
  plane: THREE.Plane;
  start: THREE.Vector3;
  last: ToolValues;
}

export default function NoseHandles(props: Props) {
  return <>{(["hump", "tip"] as const).map((kind) => <Handle key={kind} kind={kind} {...props} />)}</>;
}

function Handle({ kind, ...props }: Props & { kind: NoseHandle }) {
  const { camera, gl, get } = useThree();
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const tether = useRef<SVGLineElement>(null);
  const gesture = useRef<Gesture | null>(null);
  const latest = useRef(props);
  latest.current = props;
  const ray = useMemo(() => new THREE.Raycaster(), []);
  const direction = useMemo(() => new THREE.Vector3(), []);
  const projected = useMemo(() => [new THREE.Vector3(), new THREE.Vector3()] as const, []);
  const point = handlePosition(props.rig, props.positions, kind);
  const label = kind === "hump" ? "Kemer" : "Burun ucu";

  const intersection = (x: number, y: number, plane: THREE.Plane) => {
    const rect = gl.domElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    ray.setFromCamera(new THREE.Vector2((x - rect.left) / rect.width * 2 - 1, -(y - rect.top) / rect.height * 2 + 1), camera);
    return ray.ray.intersectPlane(plane, new THREE.Vector3());
  };

  const finish = useCallback((commit: boolean) => {
    const drag = gesture.current;
    if (!drag) return;
    gesture.current = null;
    latest.current.cam.current.cancelEdit = null;
    setCameraEditing(latest.current.cam.current, false);
    drag.element.removeAttribute("data-dragging");
    if (drag.element.hasPointerCapture(drag.pointerId)) drag.element.releasePointerCapture(drag.pointerId);
    if (commit) latest.current.onCommit(drag.last);
    else latest.current.onPreview(drag.binding.initial);
  }, []);

  useEffect(() => {
    const cancel = () => finish(false);
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && gesture.current) {
        event.preventDefault(); event.stopPropagation(); finish(false);
      }
    };
    window.addEventListener("blur", cancel);
    window.addEventListener("resize", cancel);
    window.addEventListener("keydown", escape, true);
    return () => {
      window.removeEventListener("blur", cancel);
      window.removeEventListener("resize", cancel);
      window.removeEventListener("keydown", escape, true);
      cancel();
    };
  }, [finish]);

  useFrame(() => {
    camera.getWorldDirection(direction);
    const visible = !latest.current.cam.current.anim && isProfileDirection(direction.toArray());
    if (root.current) root.current.hidden = !visible;
    if (!visible && gesture.current) finish(false);
    if (visible && button.current && tether.current) {
      const current = latest.current;
      const size = get().size;
      projected[0].fromArray(handlePosition(current.rig, current.positions, "hump")).project(camera);
      projected[1].fromArray(handlePosition(current.rig, current.positions, "tip")).project(camera);
      const dx = (projected[1].x - projected[0].x) * size.width / 2;
      const dy = -(projected[1].y - projected[0].y) * size.height / 2;
      const distance = Math.hypot(dx, dy);
      const separation = Math.max(0, (48 - distance) / 2) * (kind === "hump" ? -1 : 1);
      const anchorScreenX = (projected[kind === "hump" ? 0 : 1].x + 1) * size.width / 2;
      const padding = button.current.offsetWidth / 2 + 3;
      const rawX = distance > 0.01 ? dx / distance * separation : 0;
      const x = Math.max(padding - anchorScreenX, Math.min(size.width - padding - anchorScreenX, rawX));
      const y = distance > 0.01 ? dy / distance * separation : separation;
      button.current.style.transform = `translate(${x}px, ${y}px)`;
      const screenX = anchorScreenX + x;
      button.current.dataset.labelSide = screenX > size.width - 145 ? "left" : "right";
      tether.current.setAttribute("x2", String(x));
      tether.current.setAttribute("y2", String(y));
    }
  });

  const move = (event: PointerEvent<HTMLButtonElement>) => {
    const drag = gesture.current;
    if (!drag || event.pointerId !== drag.pointerId) return;
    event.preventDefault(); event.stopPropagation();
    const hit = intersection(event.clientX, event.clientY, drag.plane);
    if (!hit) return;
    const delta = hit.sub(drag.start);
    drag.last = dragHandleValues(drag.binding, delta.toArray());
    latest.current.onPreview(drag.last);
  };

  return <Html center position={point} zIndexRange={[8, 1]}>
    <div ref={root} hidden className="nose-handle-anchor">
      <svg className="nose-handle-tether" aria-hidden="true"><line ref={tether} x1="0" y1="0" x2="0" y2="0" /></svg>
      <button ref={button} type="button" className="nose-direct-handle" data-handle={kind}
        aria-label={`${label} tutamacı`} aria-describedby={`nose-handle-help-${kind}`}
        title={kind === "hump" ? "Kemeri ileri–geri sürükleyin. Sol/sağ oklarıyla da ayarlanır." : "İleri–geri: uç çıkıklığı. Yukarı–aşağı: kalkıklık. Ok tuşlarıyla da ayarlanır."}
        onPointerDownCapture={(event) => {
          if (!event.isPrimary || event.button !== 0 || props.cam.current.editing || props.cam.current.owner) return;
          event.preventDefault(); event.stopPropagation();
          const values = props.getValues();
          const positions = applyTools(props.rig, values);
          const plane = new THREE.Plane(new THREE.Vector3(1, 0, 0), -handlePosition(props.rig, positions, kind)[0]);
          const start = intersection(event.clientX, event.clientY, plane);
          if (!start) return;
          const binding = createHandleBinding(props.rig, kind, values, positions);
          gesture.current = { pointerId: event.pointerId, element: event.currentTarget, binding, plane, start, last: binding.initial };
          props.cam.current.cancelEdit = () => finish(false);
          props.cam.current.anim = null;
          setCameraEditing(props.cam.current, true);
          event.currentTarget.setPointerCapture(event.pointerId);
          event.currentTarget.setAttribute("data-dragging", "true");
          event.currentTarget.focus({ preventScroll: true });
          props.onBegin(kind);
        }}
        onPointerMove={move}
        onPointerUp={(event) => { if (event.pointerId === gesture.current?.pointerId) { move(event); finish(true); } }}
        onPointerCancel={(event) => { if (event.pointerId === gesture.current?.pointerId) finish(false); }}
        onLostPointerCapture={(event) => { if (event.pointerId === gesture.current?.pointerId) finish(false); }}
        onKeyDown={(event) => {
          if (props.cam.current.editing) { event.preventDefault(); event.stopPropagation(); return; }
          const next = stepHandleValues(kind, props.getValues(), event.key, event.shiftKey);
          if (!next) return;
          event.preventDefault(); event.stopPropagation();
          props.onBegin(kind); props.onPreview(next); props.onCommit(next);
        }}>
        <i aria-hidden="true" />
        <span className="nose-handle-caption" aria-hidden="true">{label}<small>{kind === "hump" ? formatValue(props.values.hump, "mm") : `${formatValue(props.values.tipProjection, "mm")} · ${formatValue(props.values.tipRotation, "°")}`}</small></span>
      </button>
      <span id={`nose-handle-help-${kind}`} className="sr-only">{kind === "hump" ? "Sol ve sağ oklar kemeri ayarlar." : "Sol ve sağ oklar çıkıklığı, yukarı ve aşağı oklar kalkıklığı ayarlar."} Shift daha büyük adım kullanır. Escape sürüklemeyi iptal eder.</span>
    </div>
  </Html>;
}
