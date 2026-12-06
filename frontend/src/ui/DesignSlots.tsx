import { useEffect, useRef, useState } from "react";
import { DESIGN_SLOTS, type DesignSelection, type DesignSlotId, type DesignState } from "../lib/designSlots";
import "./designSlots.css";

export default function DesignSlots({ state, onSelect, onRename, storageStatus }: {
  state: DesignState;
  onSelect: (selection: DesignSelection) => void;
  onRename: (id: DesignSlotId, name: string) => void;
  storageStatus: "saved" | "unavailable";
}) {
  const [editing, setEditing] = useState<{ id: DesignSlotId; name: string } | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const renameButtons = useRef<Partial<Record<DesignSlotId, HTMLButtonElement | null>>>({});
  useEffect(() => { if (editing) { input.current?.focus(); input.current?.select(); } }, [editing?.id]);
  const closeEditing = (id: DesignSlotId) => {
    setEditing(null);
    requestAnimationFrame(() => renameButtons.current[id]?.focus());
  };
  return (
    <aside className="design-slots-bar" aria-label="Kişiye özel tasarımlar">
      <h2 className="design-slots-title">Tasarımlar</h2>
      <div className="design-slots-options" role="group" aria-label="Tasarım seçenekleri">
        <button type="button" className="design-slot-original" aria-pressed={state.selection === "before"}
          onClick={() => { setEditing(null); onSelect("before"); }} title="Değiştirilmemiş orijinal görünüm">Öncesi</button>
        {DESIGN_SLOTS.map(({ id }) => (
          <div className="design-slot-item" key={id}>
            <div className="design-slot-row" data-selected={state.selection === id}>
              <button className="design-slot-select" type="button" aria-pressed={state.selection === id}
                aria-label={`Seçenek ${id} · ${state.names[id]}${state.slots[id] ? "" : " · Mevcut görünümden oluştur"}`}
                title={`${id} · ${state.names[id]}${state.slots[id] ? "" : " — mevcut görünümü kopyalayarak başla"}`}
                onClick={() => {
                  setEditing(null); onSelect(id);
                  if (!state.slots[id]) setEditing({ id, name: state.names[id] });
                }}>
                <strong>{id}</strong><span>{state.names[id]}</span>
              </button>
              {state.slots[id] && <button className="design-slot-rename" type="button"
                ref={(element) => { renameButtons.current[id] = element; }}
                aria-label={`Seçenek ${id} adını değiştir`} title="Adını değiştir"
                onClick={() => setEditing({ id, name: state.names[id] })}>
                <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m4 12 8-8 4 4-8 8-5 1 1-5ZM10 6l4 4" /></svg>
              </button>}
            </div>
            {editing?.id === id && <form className="design-slot-name-form" onSubmit={(event) => {
              event.preventDefault();
              if (!editing.name.trim()) return;
              onRename(id, editing.name); closeEditing(id);
            }}>
              <label htmlFor={`design-name-${id}`}>Tasarım adı</label>
              <input id={`design-name-${id}`} ref={input} type="text" maxLength={40} required
                value={editing.name} onChange={(event) => setEditing({ id, name: event.target.value })}
                onKeyDown={(event) => { if (event.key === "Escape") { event.preventDefault(); closeEditing(id); } }} />
              <div>
                <button type="submit" disabled={!editing.name.trim()} aria-label="Tasarım adını kaydet" title="Kaydet">
                  <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m4 10 4 4 8-8" /></svg>
                </button>
                <button type="button" onClick={() => closeEditing(id)} aria-label="Ad değişikliğini iptal et" title="İptal">
                  <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m5 5 10 10M5 15 15 5" /></svg>
                </button>
              </div>
            </form>}
          </div>
        ))}
      </div>
      <span className={`design-slots-status${storageStatus === "unavailable" ? " is-unavailable" : ""}`} role="status"
        title={storageStatus === "saved" ? "Bu modelin tasarımları ve isimleri bu tarayıcıda otomatik kaydedildi." : "Tarayıcı kayda izin vermiyor. Tasarımlar bu oturumda kullanılabilir; sayfayı yenilemeyin."}>
        <svg aria-hidden="true" viewBox="0 0 16 16"><path d={storageStatus === "saved" ? "m3 8 3 3 7-7" : "M8 3v6M8 12v1"} /></svg>
        {storageStatus === "saved" ? "Kaydedildi" : "Kayıt yapılamadı"}
      </span>
    </aside>
  );
}
