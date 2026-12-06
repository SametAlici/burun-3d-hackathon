import { TOOLS, type ToolDef, type ToolValues } from "./nose";

export interface HistorySnapshot {
  past: ToolValues[];
  present: ToolValues;
  future: ToolValues[];
}

export const HISTORY_LIMIT = 50;

/** İki araç değeri kümesinin tüm kaydırıcılarda eşit olup olmadığını kontrol eder. */
export function areToolValuesEqual(a: ToolValues, b: ToolValues): boolean {
  return TOOLS.every((t) => a[t.id] === b[t.id]);
}

/** Tek bir kaydırıcıyı sıfırlayıp yeni durumu üretir (çift tıklama sıfırlaması için). */
export function resetSingleTool(values: ToolValues, id: ToolDef["id"]): ToolValues {
  return { ...values, [id]: 0 };
}

/** Yeni değeri geri alma geçmişine kaydeder; değişiklik yoksa geçmişi değiştirmez. */
export function commitHistory(state: HistorySnapshot, next: ToolValues): HistorySnapshot {
  if (areToolValuesEqual(state.present, next)) return state;
  return {
    past: [...state.past.slice(-(HISTORY_LIMIT - 1)), state.present],
    present: { ...next },
    future: [],
  };
}

/** Bir önceki kaydedilmiş duruma döner. */
export function undoHistory(state: HistorySnapshot): HistorySnapshot {
  if (!state.past.length) return state;
  const prev = state.past[state.past.length - 1];
  return {
    past: state.past.slice(0, -1),
    present: prev,
    future: [state.present, ...state.future],
  };
}

/** Geri alınmış bir sonraki duruma ilerler. */
export function redoHistory(state: HistorySnapshot): HistorySnapshot {
  if (!state.future.length) return state;
  const next = state.future[0];
  return {
    past: [...state.past.slice(-(HISTORY_LIMIT - 1)), state.present],
    present: next,
    future: state.future.slice(1),
  };
}

