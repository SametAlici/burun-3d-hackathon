import { applyTools, TOOL_BY_ID, type NoseRig, type ToolValues, type Vec3 } from "./nose";

export type NoseHandle = "hump" | "tip";
type HandleTool = "hump" | "tipProjection" | "tipRotation";
export interface HandleBinding {
  kind: NoseHandle;
  initial: ToolValues;
  columns: Partial<Record<HandleTool, Vec3>>;
}

export function handlePosition(rig: NoseRig, positions: Float32Array, kind: NoseHandle): Vec3 {
  const index = kind === "hump" ? rig.anchors.rhinion : rig.anchors.tip;
  return [positions[3 * index], positions[3 * index + 1], positions[3 * index + 2]];
}

export function isProfileDirection(direction: Vec3): boolean {
  const length = Math.hypot(...direction);
  return length > 0 && Math.abs(direction[0]) / length >= 0.8;
}

/** Calibrate once per gesture against the same deformation/rotation/smoothing as the sliders. */
export function createHandleBinding(rig: NoseRig, kind: NoseHandle, values: ToolValues, positions?: Float32Array): HandleBinding {
  const initial = { ...values };
  const point = handlePosition(rig, positions ?? applyTools(rig, initial), kind);
  const columns: HandleBinding["columns"] = {};
  const tools: HandleTool[] = kind === "hump" ? ["hump"] : ["tipProjection", "tipRotation"];
  for (const id of tools) {
    const tool = TOOL_BY_ID[id];
    const step = initial[id] + tool.step <= tool.max ? tool.step : -tool.step;
    const moved = handlePosition(rig, applyTools(rig, { ...initial, [id]: initial[id] + step }), kind);
    columns[id] = [(moved[0] - point[0]) / step, (moved[1] - point[1]) / step, (moved[2] - point[2]) / step];
  }
  return { kind, initial, columns };
}

function steppedValue(id: HandleTool, value: number): number {
  const { min, max, step } = TOOL_BY_ID[id];
  return Number(Math.max(min, Math.min(max, min + Math.round((value - min) / step) * step)).toFixed(6));
}

/** Pointer positions are intersected with the model YZ plane, so both profiles share these units/signs. */
export function dragHandleValues(binding: HandleBinding, delta: Vec3): ToolValues {
  const next = { ...binding.initial };
  if (!delta.every(Number.isFinite) || Math.hypot(delta[1], delta[2]) < 1e-10) return next;
  if (binding.kind === "hump") {
    const column = binding.columns.hump!;
    const length2 = column[1] ** 2 + column[2] ** 2;
    if (length2 > 1e-14) next.hump = steppedValue("hump", next.hump + (delta[1] * column[1] + delta[2] * column[2]) / length2);
  } else {
    const p = binding.columns.tipProjection!;
    const r = binding.columns.tipRotation!;
    const determinant = p[1] * r[2] - r[1] * p[2];
    if (Math.abs(determinant) < 1e-12) return next;
    const projection = (delta[1] * r[2] - r[1] * delta[2]) / determinant;
    const rotation = (p[1] * delta[2] - delta[1] * p[2]) / determinant;
    next.tipProjection = steppedValue("tipProjection", next.tipProjection + projection);
    next.tipRotation = steppedValue("tipRotation", next.tipRotation + rotation);
  }
  return next;
}

export function stepHandleValues(kind: NoseHandle, values: ToolValues, key: string, fast: boolean): ToolValues | null {
  const id: HandleTool = kind === "tip" && (key === "ArrowUp" || key === "ArrowDown") ? "tipRotation" : kind === "hump" ? "hump" : "tipProjection";
  if (!["ArrowLeft", "ArrowRight", ...(kind === "tip" ? ["ArrowUp", "ArrowDown"] : [])].includes(key)) return null;
  const sign = key === "ArrowLeft" || key === "ArrowDown" ? -1 : 1;
  return { ...values, [id]: steppedValue(id, values[id] + sign * TOOL_BY_ID[id].step * (fast ? 10 : 1)) };
}
