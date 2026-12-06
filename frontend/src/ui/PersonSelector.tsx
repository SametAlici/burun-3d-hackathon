// Kompakt kişi seçici: tüm kayıtlı işleri açılır cam panelde (mobilde tam genişlikte) listeler.
import { useEffect, useMemo, useRef, useState } from "react";
import {
  filterRecentPersons,
  sortRecentPersonsNewestFirst,
  type RecentPerson,
} from "../lib/head";

export interface PersonSelectorProps {
  persons: readonly RecentPerson[];
  currentJobId?: string | null;
  disabled?: boolean;
  onSelect: (person: RecentPerson) => void;
  onRename: (jobId: string, label: string) => void;
  onRemove: (jobId: string) => void;
  onClearAll: () => void;
}

/** İş kimliğinin kısa gösterimini üretir (ilk 8 karakter). */
export function shortJobId(jobId: string): string {
  const clean = jobId.trim();
  return clean.length > 8 ? clean.slice(0, 8) : clean;
}

/** Kayıt zamanını kısa Türkçe tarih/saat biçimine çevirir. */
export function formatPersonDate(createdAt: number): string {
  if (!Number.isFinite(createdAt) || createdAt <= 0) return "—";
  try {
    return new Date(createdAt).toLocaleString("tr-TR", {
      day: "2-digit",
      month: "2-digit",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "—";
  }
}

export default function PersonSelector({
  persons,
  currentJobId = null,
  disabled = false,
  onSelect,
  onRename,
  onRemove,
  onClearAll,
}: PersonSelectorProps): JSX.Element {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [editingJobId, setEditingJobId] = useState<string | null>(null);
  const [draftLabel, setDraftLabel] = useState("");
  const [confirmClear, setConfirmClear] = useState(false);

  const rootRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const editInputRef = useRef<HTMLInputElement>(null);

  const ordered = useMemo(() => sortRecentPersonsNewestFirst(persons), [persons]);
  const filtered = useMemo(() => filterRecentPersons(ordered, query), [ordered, query]);

  const closePanel = () => {
    setOpen(false);
    setEditingJobId(null);
    setDraftLabel("");
    setConfirmClear(false);
  };

  // Dışarı tıklama ve Escape tuşuyla kapatma
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        closePanel();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (editingJobId) {
        setEditingJobId(null);
        setDraftLabel("");
      } else if (confirmClear) {
        setConfirmClear(false);
      } else {
        closePanel();
      }
    };
    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open, editingJobId, confirmClear]);

  // Panel açıldığında arama alanına odaklan
  useEffect(() => {
    if (open && persons.length > 0) {
      const id = window.requestAnimationFrame(() => searchInputRef.current?.focus());
      return () => window.cancelAnimationFrame(id);
    }
    return undefined;
  }, [open, persons.length]);

  // Satır içi ad düzenleme açıldığında metin kutusuna odaklan ve seç
  useEffect(() => {
    if (editingJobId) {
      const id = window.requestAnimationFrame(() => {
        editInputRef.current?.focus();
        editInputRef.current?.select();
      });
      return () => window.cancelAnimationFrame(id);
    }
    return undefined;
  }, [editingJobId]);

  const startRename = (person: RecentPerson) => {
    setEditingJobId(person.jobId);
    setDraftLabel(person.label);
    setConfirmClear(false);
  };

  const commitRename = () => {
    if (!editingJobId) return;
    const trimmed = draftLabel.trim();
    if (trimmed) onRename(editingJobId, trimmed);
    setEditingJobId(null);
    setDraftLabel("");
  };

  const cancelRename = () => {
    setEditingJobId(null);
    setDraftLabel("");
  };

  return (
    <div ref={rootRef} className="person-selector">
      <button
        type="button"
        className={`person-trigger ${open ? "is-open" : ""}`}
        aria-haspopup="dialog"
        aria-expanded={open}
        disabled={disabled}
        onClick={() => {
          if (open) closePanel();
          else {
            setQuery("");
            setConfirmClear(false);
            setOpen(true);
          }
        }}
      >
        <span className="person-trigger-label">Kişiler ({persons.length})</span>
        <span className="person-trigger-caret" aria-hidden="true">▾</span>
      </button>

      {open && (
        <>
          <div className="person-backdrop" onClick={closePanel} aria-hidden="true" />
          <div
            role="dialog"
            aria-label="Kayıtlı kişiler"
            className="person-popover"
          >
            <div className="person-popover-header">
              <div className="person-search-wrap">
                <input
                  ref={searchInputRef}
                  type="search"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Ad veya iş kimliği ara…"
                  aria-label="Kayıtlı kişilerde ara"
                  className="person-search-input"
                />
                {query && (
                  <button
                    type="button"
                    className="person-search-clear"
                    onClick={() => {
                      setQuery("");
                      searchInputRef.current?.focus();
                    }}
                    aria-label="Aramayı temizle"
                  >
                    ×
                  </button>
                )}
              </div>
              <button
                type="button"
                className="person-sheet-close"
                onClick={closePanel}
                aria-label="Kişiler listesini kapat"
              >
                ×
              </button>
            </div>

            <div className="person-list" role="list">
              {persons.length === 0 ? (
                <p className="person-empty">
                  Henüz kayıtlı kişi yok. Fotoğraf yükleyip model oluşturduğunuzda burada listelenir.
                </p>
              ) : filtered.length === 0 ? (
                <p className="person-empty">Aramanızla eşleşen kayıt bulunamadı.</p>
              ) : (
                filtered.map((person) => {
                  const isCurrent = currentJobId === person.jobId;
                  const isEditing = editingJobId === person.jobId;
                  return (
                    <div
                      key={person.jobId}
                      role="listitem"
                      className={`person-row ${isCurrent ? "is-current" : ""}`}
                    >
                      {isEditing ? (
                        <form
                          className="person-edit-form"
                          onSubmit={(e) => {
                            e.preventDefault();
                            commitRename();
                          }}
                        >
                          <input
                            ref={editInputRef}
                            type="text"
                            value={draftLabel}
                            onChange={(e) => setDraftLabel(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === "Escape") {
                                e.stopPropagation();
                                cancelRename();
                              }
                            }}
                            aria-label="Yeni kişi adı"
                            className="person-edit-input"
                            maxLength={80}
                          />
                          <button
                            type="submit"
                            className="person-icon-btn is-save"
                            aria-label="Adı kaydet"
                            title="Kaydet"
                          >
                            ✓
                          </button>
                          <button
                            type="button"
                            className="person-icon-btn"
                            onClick={cancelRename}
                            aria-label="Düzenlemeyi iptal et"
                            title="İptal"
                          >
                            ×
                          </button>
                        </form>
                      ) : (
                        <>
                          <button
                            type="button"
                            className="person-row-main"
                            aria-current={isCurrent ? "page" : undefined}
                            onClick={() => {
                              closePanel();
                              onSelect(person);
                            }}
                          >
                            <span className="person-row-name">
                              {isCurrent && <i className="person-active-dot" aria-hidden="true" />}
                              <span>{person.label}</span>
                            </span>
                            <span className="person-row-meta">
                              <code title={person.jobId}>{shortJobId(person.jobId)}</code>
                              <span aria-hidden="true">·</span>
                              <time>{formatPersonDate(person.createdAt)}</time>
                            </span>
                          </button>
                          <div className="person-row-actions">
                            <button
                              type="button"
                              className="person-icon-btn"
                              onClick={(e) => {
                                e.stopPropagation();
                                startRename(person);
                              }}
                              aria-label={`${person.label} adını düzenle`}
                              title="Yeniden adlandır"
                            >
                              ✎
                            </button>
                            <button
                              type="button"
                              className="person-icon-btn is-danger"
                              onClick={(e) => {
                                e.stopPropagation();
                                onRemove(person.jobId);
                              }}
                              aria-label={`${person.label} kaydını sil`}
                              title="Listeden kaldır"
                            >
                              ×
                            </button>
                          </div>
                        </>
                      )}
                    </div>
                  );
                })
              )}
            </div>

            {persons.length > 0 && (
              <div className="person-popover-footer">
                {confirmClear ? (
                  <div className="person-confirm-row" role="alert">
                    <span>Tüm kayıtlar silinsin mi?</span>
                    <div className="person-confirm-actions">
                      <button
                        type="button"
                        className="person-confirm-yes"
                        onClick={() => {
                          onClearAll();
                          closePanel();
                        }}
                      >
                        Evet, temizle
                      </button>
                      <button
                        type="button"
                        className="person-confirm-no"
                        onClick={() => setConfirmClear(false)}
                      >
                        Vazgeç
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <span className="person-count-info">
                      {query.trim()
                        ? `${filtered.length} / ${persons.length} kayıt`
                        : `Toplam ${persons.length} kişi`}
                    </span>
                    <button
                      type="button"
                      className="person-clear-btn"
                      onClick={() => setConfirmClear(true)}
                    >
                      Listeyi temizle
                    </button>
                  </>
                )}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
