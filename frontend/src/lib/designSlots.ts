import { TOOLS, zeroValues, type ToolValues } from "./nose";
import { commitHistory, undoHistory, redoHistory, areToolValuesEqual, type HistorySnapshot } from "./toolHistory";

export type DesignSelection = string;
export interface SavedDesign { id: string; name: string; values: ToolValues }
export interface DesignDraft { values: ToolValues; history: HistorySnapshot }
export interface DesignState { selection: DesignSelection; draft: DesignDraft; saved: SavedDesign[] }
export type DesignAction =
  | { type: "select"; selection: DesignSelection }
  | { type: "save"; id: string; name: string; values: ToolValues }
  | { type: "rename"; id: string; name: string }
  | { type: "preview" | "commit"; values: ToolValues }
  | { type: "undo" | "redo" };

// Keep the original key so the earlier slot records can migrate without losing work.
export const designStorageKey = (jobId: string): string => `burun3d.designSlots.v1:${encodeURIComponent(jobId)}`;
/** getRandomValues also works on the project's plain HTTP LAN deployment. */
export function newDesignId(): string {
  const random = crypto.getRandomValues(new Uint32Array(4));
  return `design-${Array.from(random, (part) => part.toString(16).padStart(8, "0")).join("")}`;
}
const draft = (values: ToolValues): DesignDraft => ({
  values: { ...values }, history: { past: [], present: { ...values }, future: [] },
});
export const emptyDesigns = (): DesignState => ({ selection: "draft", draft: draft(zeroValues()), saved: [] });
const cleanName = (name: string): string => name.trim().replace(/\s+/g, " ").slice(0, 40);
const validId = (id: unknown): id is string => typeof id === "string" && id.length > 0 && id.length <= 100 && id !== "before" && id !== "draft";

/** Only finite, known tool values within current tool limits enter the deformation engine. */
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

const ORIGINAL_VALUES = zeroValues();
const isEmptyLegacyDesign = (id: string, values: ToolValues): boolean =>
  /^legacy-[ABC]$/.test(id) && areToolValuesEqual(values, ORIGINAL_VALUES);

export function currentDesignValues(state: DesignState): ToolValues {
  if (state.selection === "before") return ORIGINAL_VALUES;
  return state.saved.find((item) => item.id === state.selection)?.values ?? state.draft.values;
}

export function loadDesigns(jobId: string | null, storage?: Pick<Storage, "getItem">): DesignState {
  const result = emptyDesigns();
  if (!jobId) return result;
  try {
    const raw = (storage ?? localStorage).getItem(designStorageKey(jobId));
    if (!raw) return result;
    const data = JSON.parse(raw);
    if (data?.version === 1 && data.slots && typeof data.slots === "object") {
      for (const [id, label] of [["A", "Minimal"], ["B", "Dengeli"], ["C", "Belirgin"]]) {
        const values = parseValues(data.slots[id]);
        if (values && !isEmptyLegacyDesign(`legacy-${id}`, values)) {
          result.saved.push({ id: `legacy-${id}`, name: typeof data.names?.[id] === "string" ? cleanName(data.names[id]) || label : label, values });
        }
      }
      const selected = result.saved.find((item) => item.id === `legacy-${data.selection}`);
      if (selected) { result.selection = selected.id; result.draft = draft(selected.values); }
      else if (data.selection === "before") result.selection = "before";
      return result;
    }
    if (data?.version !== 2 || !Array.isArray(data.saved)) return result;
    const values = parseValues(data.draft);
    if (values) result.draft = draft(values);
    const seen = new Set<string>();
    for (const item of data.saved) {
      if (!item || !validId(item.id) || seen.has(item.id) || typeof item.name !== "string") continue;
      const name = cleanName(item.name);
      const values = parseValues(item.values);
      if (!name || !values || isEmptyLegacyDesign(item.id, values)) continue;
      seen.add(item.id);
      result.saved.push({ id: item.id, name, values });
    }
    if (data.selection === "before" || data.selection === "draft" || result.saved.some((item) => item.id === data.selection)) {
      result.selection = data.selection;
    }
    return result;
  } catch { return result; }
}

/** Persist snapshots plus the recoverable working draft; no photos, geometry or undo stacks. */
export function saveDesigns(jobId: string | null, state: DesignState, storage?: Pick<Storage, "setItem">): boolean {
  if (!jobId) return false;
  try {
    (storage ?? localStorage).setItem(designStorageKey(jobId), JSON.stringify({
      version: 2, selection: state.selection, draft: state.draft.values, saved: state.saved,
    }));
    return true;
  } catch { return false; }
}

export function designReducer(state: DesignState, action: DesignAction): DesignState {
  if (action.type === "save") {
    const name = cleanName(action.name);
    if (!name || !validId(action.id) || state.saved.some((item) => item.id === action.id)) return state;
    return { ...state, selection: action.id, saved: [...state.saved, { id: action.id, name, values: { ...action.values } }] };
  }
  if (action.type === "rename") {
    const name = cleanName(action.name);
    return name ? { ...state, saved: state.saved.map((item) => item.id === action.id ? { ...item, name } : item) } : state;
  }
  if (action.type === "select") {
    if (action.selection !== "draft" && action.selection !== "before" && !state.saved.some((item) => item.id === action.selection)) return state;
    return { ...state, selection: action.selection };
  }
  if (state.selection === "before") return state;
  const selected = state.saved.find((item) => item.id === state.selection);
  const current = selected ? draft(selected.values) : state.draft;
  let next: DesignDraft;
  if (action.type === "preview") {
    if (areToolValuesEqual(current.values, action.values)) return state;
    next = { ...current, values: { ...action.values } };
  } else if (action.type === "commit") {
    if (selected && areToolValuesEqual(current.values, action.values)) return state;
    next = { values: { ...action.values }, history: commitHistory(current.history, action.values) };
  } else {
    if (selected) return state;
    const committed = commitHistory(current.history, current.values);
    const history = action.type === "undo" ? undoHistory(committed) : redoHistory(committed);
    next = { values: history.present, history };
  }
  return { ...state, selection: "draft", draft: next };
}
