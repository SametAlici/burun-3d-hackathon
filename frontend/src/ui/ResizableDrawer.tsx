import { useEffect, useRef, useState, type ReactNode } from "react";

const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));

export default function ResizableDrawer({ open, onExpand, children }: { open: boolean; onExpand: () => void; children: ReactNode }) {
  const element = useRef<HTMLElement>(null);
  const drag = useRef<{ y: number; height: number } | null>(null);
  const [height, setHeight] = useState<number | null>(null);
  const [bounds, setBounds] = useState({ min: 224, max: 500 });
  const [resizing, setResizing] = useState(false);

  useEffect(() => {
    const drawer = element.current;
    const workspace = drawer?.closest<HTMLElement>(".workbench");
    const viewer = workspace?.querySelector<HTMLElement>(".workbench-viewer");
    if (!drawer || !workspace || !viewer) return;
    const updateBounds = () => {
      const style = getComputedStyle(drawer);
      const min = parseFloat(style.getPropertyValue("--drawer-default-height"));
      const max = Math.max(min, workspace.clientHeight - parseFloat(getComputedStyle(viewer).minHeight)
        - parseFloat(style.marginTop) - parseFloat(style.marginBottom));
      setBounds({ min, max });
      setHeight(value => value === null ? null : clamp(value, min, max));
    };
    const observer = new ResizeObserver(updateBounds);
    observer.observe(workspace);
    updateBounds();
    return () => observer.disconnect();
  }, []);

  const resize = (value: number) => setHeight(clamp(value, bounds.min, bounds.max));
  const reset = () => { setHeight(null); onExpand(); };

  return <section ref={element} className={`workbench-drawer ${open ? "is-open" : "is-closed"}${resizing ? " is-resizing" : ""}`}
    style={height === null ? undefined : { "--drawer-height": `${height}px` } as React.CSSProperties} aria-label="Düzenleme araçları">
    <div className="drawer-resize-handle" role="separator" tabIndex={0} aria-label="Araç çubuğu yüksekliği" aria-orientation="horizontal" aria-controls="workbench-controls"
      aria-valuemin={Math.round(bounds.min)} aria-valuemax={Math.round(bounds.max)} aria-valuenow={Math.round(open ? height ?? bounds.min : bounds.min)}
      aria-valuetext={`${Math.round(height ?? bounds.min)} piksel`}
      title="Genişletmek için yukarı sürükleyin. Çift tıklayarak varsayılan boyuta dönün."
      onPointerDown={event => {
        if (!event.isPrimary || event.button !== 0) return;
        event.preventDefault();
        event.currentTarget.setPointerCapture(event.pointerId);
        drag.current = { y: event.clientY, height: open ? element.current!.getBoundingClientRect().height : bounds.min };
        setResizing(true);
        onExpand();
      }}
      onPointerMove={event => { if (drag.current && event.currentTarget.hasPointerCapture(event.pointerId)) resize(drag.current.height + drag.current.y - event.clientY); }}
      onPointerUp={event => { if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId); }}
      onLostPointerCapture={() => { drag.current = null; setResizing(false); }}
      onDoubleClick={reset}
      onKeyDown={event => {
        const step = event.shiftKey ? 64 : 24;
        if (event.key === "ArrowUp" || event.key === "ArrowDown") {
          event.preventDefault(); onExpand(); resize((height ?? bounds.min) + (event.key === "ArrowUp" ? step : -step));
        } else if (event.key === "Home" || event.key === "End") {
          event.preventDefault(); onExpand(); event.key === "Home" ? reset() : resize(bounds.max);
        }
      }}><span aria-hidden="true" /></div>
    {children}
  </section>;
}
