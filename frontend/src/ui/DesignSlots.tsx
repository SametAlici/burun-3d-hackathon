import { useEffect, useRef, useState } from "react";
import { currentDesignValues, type DesignSelection, type DesignState } from "../lib/designSlots";
import { type ToolValues } from "../lib/nose";
import "./designSlots.css";

type NameRequest = { kind: "save"; values: ToolValues } | { kind: "rename"; id: string };

export default function DesignSlots({ state, onSelect, onRename, onSave, storageStatus }: {
  state: DesignState;
  onSelect: (selection: DesignSelection) => void;
  onRename: (id: string, name: string) => void;
  onSave: (name: string, values: ToolValues) => void;
  storageStatus: "saved" | "unavailable";
}) {
  const [request, setRequest] = useState<NameRequest | null>(null);
  const [name, setName] = useState("");
  const dialog = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (request) { dialog.current?.showModal(); input.current?.focus(); input.current?.select(); }
    else dialog.current?.close();
  }, [request]);
  return (
    <aside className="design-slots-bar" aria-label="Kişiye özel tasarımlar">
      <h2 className="design-slots-title">Tasarımlar</h2>
      <button type="button" className="design-save-button" onClick={() => {
        setName(""); setRequest({ kind: "save", values: { ...currentDesignValues(state) } });
      }}>
        <svg aria-hidden="true" viewBox="0 0 20 20"><path d="M4 3h10l3 3v11H3V3h1ZM6 3v5h8V3M6 17v-6h8v6" /></svg>
        <span>Tasarımı kaydet</span>
      </button>
      <div className="design-slots-options" role="group" aria-label="Tasarım seçenekleri">
        <button type="button" className="design-slot-original" aria-pressed={state.selection === "before"}
          onClick={() => onSelect("before")}>Öncesi</button>
        <button type="button" className="design-slot-original" aria-pressed={state.selection === "draft"}
          onClick={() => onSelect("draft")}>Çalışma taslağı</button>
        {state.saved.map((item) => (
          <div className="design-slot-row" data-selected={state.selection === item.id} key={item.id}>
            <button className="design-slot-select" type="button" aria-pressed={state.selection === item.id}
              aria-label={`Tasarımı aç: ${item.name}`} title={item.name} onClick={() => onSelect(item.id)}>
              <span>{item.name}</span>
            </button>
            <button className="design-slot-rename" type="button" aria-label={`Adını değiştir: ${item.name}`} title="Adını değiştir"
              onClick={() => { setName(item.name); setRequest({ kind: "rename", id: item.id }); }}>
              <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m4 12 8-8 4 4-8 8-5 1 1-5ZM10 6l4 4" /></svg>
            </button>
          </div>
        ))}
      </div>
      {state.saved.length === 0 && <p className="design-slots-empty">Beğendiğiniz hali kaydedin, burada karşılaştırın.</p>}
      <span className={`design-slots-status${storageStatus === "unavailable" ? " is-unavailable" : ""}`} role="status"
        title={storageStatus === "saved" ? "Bu modelin kayıtları ve çalışma taslağı bu tarayıcıda saklanır. Kayıtlı tasarımlar düzenlemelerle değişmez." : "Tarayıcı kayda izin vermiyor. Tasarımlar bu oturumda kullanılabilir; sayfayı yenilemeyin."}>
        <svg aria-hidden="true" viewBox="0 0 16 16"><path d={storageStatus === "saved" ? "m3 8 3 3 7-7" : "M8 3v6M8 12v1"} /></svg>
        {storageStatus === "saved" ? "Bu cihazda" : "Kayıt yapılamadı"}
      </span>
      <dialog ref={dialog} className="design-name-dialog" aria-labelledby="design-name-title"
        onCancel={() => setRequest(null)} onClose={() => setRequest(null)}>
        <form onSubmit={(event) => {
          event.preventDefault();
          if (!name.trim() || !request) return;
          if (request.kind === "save") onSave(name, request.values);
          else onRename(request.id, name);
          setRequest(null);
        }}>
          <h2 id="design-name-title">{request?.kind === "rename" ? "Tasarım adını değiştir" : "Tasarımı kaydet"}</h2>
          <p>{request?.kind === "rename" ? "Kayıtlı tasarımın yalnızca adı değişir." : "Şu anki görünümü bir isimle saklayın. Sonraki düzenlemeler bu kaydı değiştirmez."}</p>
          <label htmlFor="saved-design-name">Tasarım adı</label>
          <input id="saved-design-name" ref={input} type="text" maxLength={40} required autoComplete="off"
            placeholder="Örn. Hafif kemer düzeltmesi" value={name} onChange={(event) => setName(event.target.value)} />
          <div className="design-name-actions">
            <button type="button" onClick={() => setRequest(null)}>Vazgeç</button>
            <button type="submit" disabled={!name.trim()}>Kaydet</button>
          </div>
        </form>
      </dialog>
    </aside>
  );
}
