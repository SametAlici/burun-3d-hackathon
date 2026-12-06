import { useEffect, useRef, useState } from "react";
import { NOSE_TEMPLATES, type NoseTemplate, type TemplateAngle } from "./noseTemplates";
import NoseTemplateArtwork from "./NoseTemplateArtwork";
import "./nose-catalog.css";

interface Props {
  open: boolean;
  selectedId: string | null;
  onClose: () => void;
  onSelect: (template: NoseTemplate) => void;
}

export default function NoseTemplateCatalog({ open, selectedId, onClose, onSelect }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [draftId, setDraftId] = useState(selectedId ?? NOSE_TEMPLATES[0].id);
  const [angle, setAngle] = useState<TemplateAngle>("quarter");
  const selected = NOSE_TEMPLATES.find(template => template.id === draftId) ?? NOSE_TEMPLATES[0];

  useEffect(() => {
    if (open) {
      setDraftId(selectedId ?? NOSE_TEMPLATES[0].id);
      setAngle("quarter");
    }
  }, [open, selectedId]);

  useEffect(() => {
    const element = dialog.current;
    if (open && element && !element.open) element.showModal();
    else if (!open && element?.open) element.close();
  }, [open]);

  return <dialog ref={dialog} className="nose-catalog" aria-labelledby="nose-catalog-title" aria-describedby="nose-catalog-description"
    onCancel={event => { event.preventDefault(); onClose(); }} onClose={onClose}
    onClick={event => {
      if (event.target !== event.currentTarget) return;
      const bounds = event.currentTarget.getBoundingClientRect();
      if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) onClose();
    }}>
    <header className="nose-catalog-header">
      <div><h2 id="nose-catalog-title">Burun şablonları</h2><p id="nose-catalog-description">Farklı hatları keşfedin. Size yakın olan stili seçin.</p></div>
      <button type="button" className="nose-catalog-close" aria-label="Kataloğu kapat" onClick={onClose}><svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="m6 6 12 12M18 6 6 18" /></svg></button>
    </header>
    <div className="nose-catalog-body">
      <figure className="nose-catalog-preview">
        <div className="nose-catalog-image">
          <NoseTemplateArtwork id={selected.id} angle={angle} label={`${selected.name} stilinin gri heykel önizlemesi, ${angle === "profile" ? "profil" : "45 derece"}`} />
          <div className="nose-catalog-angles" role="group" aria-label="Şablon önizleme açısı">
            <button type="button" aria-pressed={angle === "quarter"} onClick={() => setAngle("quarter")}>45°</button>
            <button type="button" aria-pressed={angle === "profile"} onClick={() => setAngle("profile")}>Profil</button>
          </div>
          <span className="nose-catalog-preview-label">Stil önizlemesi</span>
        </div>
        <figcaption aria-live="polite"><h3>{selected.name}</h3><p>{selected.detail}</p></figcaption>
      </figure>
      <div className="nose-catalog-grid-heading"><h3>Stilleri keşfedin</h3><span>{NOSE_TEMPLATES.length} örnek stil</span></div>
      <fieldset className="nose-catalog-grid"><legend className="sr-only">Burun stili seçimi</legend>
        {NOSE_TEMPLATES.map(template => <label className="nose-template-option" key={template.id}>
          <input className="sr-only" type="radio" name="nose-template" value={template.id} checked={draftId === template.id} onChange={() => setDraftId(template.id)} />
          <span className="nose-template-card">
            <NoseTemplateArtwork id={template.id} angle="profile" />
            <span className="nose-template-name">{template.name}<svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="m5 10 3 3 7-7" /></svg></span>
            <span className="nose-template-description">{template.description}</span>
          </span>
        </label>)}
      </fieldset>
    </div>
    <footer className="nose-catalog-footer">
      <div><p className="nose-catalog-selection">{selected.name}<span>{selectedId === selected.id ? "Kayıtlı seçiminiz" : "Seçilen stil"}</span></p><p className="nose-catalog-note">Seçince araç değerleri modele uygulanır; Geri al ile dönebilirsiniz.</p></div>
      <button type="button" className="nose-catalog-confirm" onClick={() => { onSelect(selected); onClose(); }}>Stili seç<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M5 12h14m-5-5 5 5-5 5" /></svg></button>
    </footer>
  </dialog>;
}
