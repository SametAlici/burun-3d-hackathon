import { TOOLS, zeroValues, type ToolValues } from "./nose";
import { commitHistory, undoHistory, redoHistory, type HistorySnapshot } from "./toolHistory";

export const DESIGN_SLOTS = [
  { id: "A", label: "Minimal" },
  { id: "B", label: "Dengeli" },
  { id: "C", label: "Belirgin" },
] as const;
export type DesignSlotId = typeof DESIGN_SLOTS[number]["id"];
export type DesignSelection = DesignSlotId | "before";
export interface DesignDraft {
  values: ToolValues;
  history: HistorySnapshot;
}
export interface DesignState {
  selection: DesignSelection;
  slots: Record<DesignSlotId, DesignDraft | null>;
  names: Record<DesignSlotId, string>;
}
export type DesignAction =
  | { type: "select"; selection: DesignSelection }
  | { type: "rename"; id: DesignSlotId; name: string }
  | { type: "preview" | "commit"; values: ToolValues }
  | { type: "undo" | "redo" };

export const designStorageKey = (jobId: string): string => `burun3d.designSlots.v1:${encodeURIComponent(jobId)}`;
export const isDesignSlot = (value: unknown): value is DesignSlotId => value === "A" || value === "B" || value === "C";
const draft = (values: ToolValues): DesignDraft => ({
  values: { ...values }, history: { past: [], present: { ...values }, future: [] },
});
export const emptyDesigns = (): DesignState => ({
  selection: "A", slots: { A: draft(zeroValues()), B: null, C: null },
  names: Object.fromEntries(DESIGN_SLOTS.map(({ id, label }) => [id, label])) as Record<DesignSlotId, string>,
});
const cleanName = (name: string): string => name.trim().replace(/\s+/g, " ").slice(0, 40);

/** Only known, finite tool values within current tool limits can enter the deformation engine. */
function parseValues(raw: unknown): ToolValues | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const record = raw as Record<string, unknown>;
  const result = zeroValues();
  for (const tool of TOOLS) {
    const value = record[tool.id];
    if (value === undefined) continue;
    if (typeof value !== "number" || !Number.isFinite(value)) return null;
    result[tool.id] = Math.max(tool.min, Math.min(tool.max, value));
  }
  return result;
}

export function loadDesigns(jobId: string | null, storage?: Pick<Storage, "getItem">): DesignState {
  const fallback = emptyDesigns();
  if (!jobId) return fallback;
  try {
    const raw = (storage ?? localStorage).getItem(designStorageKey(jobId));
    if (!raw) return fallback;
    const saved = JSON.parse(raw);
    if (saved?.version !== 1 || !saved.slots || typeof saved.slots !== "object") return fallback;
    for (const { id } of DESIGN_SLOTS) {
      const values = parseValues(saved.slots[id]);
      if (values) fallback.slots[id] = draft(values);
      if (typeof saved.names?.[id] === "string") {
        fallback.names[id] = cleanName(saved.names[id]) || fallback.names[id];
      }
    }
    const selection: unknown = saved.selection;
    if (selection === "before" || (isDesignSlot(selection) && fallback.slots[selection])) {
      fallback.selection = selection;
    }
    return fallback;
  } catch {
    return fallback;
  }
}

/** No geometry, textures, photos or undo stacks are stored. Returns false when storage is blocked/full. */
export function saveDesigns(jobId: string | null, state: DesignState, storage?: Pick<Storage, "setItem">): boolean {
  if (!jobId) return false;
  try {
    (storage ?? localStorage).setItem(designStorageKey(jobId), JSON.stringify({
      version: 1,
      selection: state.selection,
      names: state.names,
      slots: Object.fromEntries(DESIGN_SLOTS.map(({ id }) => [id, state.slots[id]?.values ?? null])),
    }));
    return true;
  } catch {
    return false;
  }
}

export function designReducer(state: DesignState, action: DesignAction): DesignState {
  if (action.type === "rename") {
    const name = cleanName(action.name);
    return name ? { ...state, names: { ...state.names, [action.id]: name } } : state;
  }
  if (action.type === "select") {
    if (state.selection === action.selection) return state;
    const slots = { ...state.slots };
    const outgoing = state.selection === "before" ? null : slots[state.selection];
    // Finish an in-progress slider gesture before switching, keeping undo local to its slot.
    if (outgoing && state.selection !== "before") {
      slots[state.selection] = { ...outgoing, history: commitHistory(outgoing.history, outgoing.values) };
    }
    if (action.selection !== "before" && !slots[action.selection]) {
      slots[action.selection] = draft(outgoing?.values ?? zeroValues());
    }
    return { ...state, selection: action.selection, slots };
  }
  if (state.selection === "before") return state;
  const current = state.slots[state.selection]!;
  let next: DesignDraft;
  if (action.type === "preview") {
    next = { ...current, values: { ...action.values } };
  } else if (action.type === "commit") {
    next = { values: { ...action.values }, history: commitHistory(current.history, action.values) };
  } else {
    const committed = commitHistory(current.history, current.values);
    const history = action.type === "undo" ? undoHistory(committed) : redoHistory(committed);
    next = { values: history.present, history };
  }
  return { ...state, slots: { ...state.slots, [state.selection]: next } };
}
