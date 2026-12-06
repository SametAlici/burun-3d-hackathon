import { useCallback, useEffect, useReducer, useState } from "react";
import { designReducer, loadDesigns, saveDesigns, type DesignSelection, type DesignSlotId } from "../lib/designSlots";
import { zeroValues, type ToolValues } from "../lib/nose";

const ORIGINAL_VALUES = zeroValues();
const ORIGINAL_HISTORY = { past: [], present: ORIGINAL_VALUES, future: [] };

/** Editor is keyed by job_id in Studio, so every model gets its own initial state. */
export default function useDesignSlots(jobId: string | null) {
  const [state, dispatch] = useReducer(designReducer, jobId, loadDesigns);
  const [storageStatus, setStorageStatus] = useState<"saved" | "unavailable">("saved");
  useEffect(() => {
    setStorageStatus(saveDesigns(jobId, state) ? "saved" : "unavailable");
  }, [jobId, state]);
  const setValues = useCallback((values: ToolValues) => dispatch({ type: "preview", values }), []);
  const commit = useCallback((values: ToolValues) => dispatch({ type: "commit", values }), []);
  const undo = useCallback(() => dispatch({ type: "undo" }), []);
  const redo = useCallback(() => dispatch({ type: "redo" }), []);
  const select = useCallback((selection: DesignSelection) => dispatch({ type: "select", selection }), []);
  const rename = useCallback((id: DesignSlotId, name: string) => dispatch({ type: "rename", id, name }), []);
  const current = state.selection === "before" ? null : state.slots[state.selection];
  return {
    state, storageStatus, setValues, commit, undo, redo, select, rename,
    values: current?.values ?? ORIGINAL_VALUES,
    history: current?.history ?? ORIGINAL_HISTORY,
    readOnly: state.selection === "before",
  };
}
