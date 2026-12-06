import { useCallback, useEffect, useReducer, useState } from "react";
import { currentDesignValues, designReducer, loadDesigns, newDesignId, saveDesigns, type DesignSelection } from "../lib/designSlots";
import { type ToolValues } from "../lib/nose";

/** Editor is keyed by job_id in Studio; saved snapshots never change on a slider gesture. */
export default function useDesignSlots(jobId: string | null) {
  const [state, dispatch] = useReducer(designReducer, jobId, loadDesigns);
  const [storageStatus, setStorageStatus] = useState<"saved" | "unavailable">("saved");
  useEffect(() => { setStorageStatus(saveDesigns(jobId, state) ? "saved" : "unavailable"); }, [jobId, state]);
  const setValues = useCallback((values: ToolValues) => dispatch({ type: "preview", values }), []);
  const commit = useCallback((values: ToolValues) => dispatch({ type: "commit", values }), []);
  const undo = useCallback(() => dispatch({ type: "undo" }), []);
  const redo = useCallback(() => dispatch({ type: "redo" }), []);
  const select = useCallback((selection: DesignSelection) => dispatch({ type: "select", selection }), []);
  const rename = useCallback((id: string, name: string) => dispatch({ type: "rename", id, name }), []);
  const save = useCallback((name: string, values: ToolValues) => dispatch({ type: "save", id: newDesignId(), name, values }), []);
  const values = currentDesignValues(state);
  return {
    state, storageStatus, setValues, commit, undo, redo, select, rename, save, values,
    history: state.selection === "draft" ? state.draft.history : { past: [], present: values, future: [] },
    readOnly: state.selection === "before",
    label: state.selection === "before" ? "Öncesi" : state.saved.find((item) => item.id === state.selection)?.name ?? "Çalışma taslağı",
  };
}
