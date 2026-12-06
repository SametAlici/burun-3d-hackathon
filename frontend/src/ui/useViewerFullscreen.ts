import { useCallback, useEffect, useRef, useState, type RefObject } from "react";

/** Native fullscreen when available; the same viewer fills the window otherwise. */
export default function useViewerFullscreen(viewer: RefObject<HTMLElement>) {
  const [fullscreen, setFullscreen] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);
  const pending = useRef(false);

  useEffect(() => {
    const element = viewer.current;
    const onChange = () => setFullscreen(document.fullscreenElement === element);
    document.addEventListener("fullscreenchange", onChange);
    return () => {
      document.removeEventListener("fullscreenchange", onChange);
      if (element && document.fullscreenElement === element) void document.exitFullscreen().catch(() => {});
    };
  }, [viewer]);

  useEffect(() => {
    if (!fullscreen) return;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const siblings: [HTMLElement, boolean][] = [];
    let child = viewer.current;
    while (child?.parentElement) {
      for (const sibling of child.parentElement.children) {
        if (sibling !== child && sibling instanceof HTMLElement) {
          siblings.push([sibling, sibling.inert]);
          sibling.inert = true;
        }
      }
      if (child.parentElement === document.body) break;
      child = child.parentElement;
    }
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !document.fullscreenElement && !viewer.current?.querySelector("dialog[open]")) setFullscreen(false);
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = overflow;
      siblings.forEach(([element, inert]) => { element.inert = inert; });
      document.removeEventListener("keydown", onKey);
      trigger.current?.focus({ preventScroll: true });
    };
  }, [fullscreen, viewer]);

  const toggleFullscreen = useCallback(async () => {
    const element = viewer.current;
    if (!element || pending.current) return;
    pending.current = true;
    try {
      if (fullscreen) {
        if (document.fullscreenElement === element) await document.exitFullscreen();
        else setFullscreen(false);
      } else {
        if (!element.requestFullscreen) throw new Error("fullscreen-unavailable");
        // Gömülü tarayıcılarda (uygulama paneli, iframe) istek reddedilebilir ya da hiç yanıt vermeyebilir:
        // 1,5 sn içinde yerel tam ekran açılmazsa pencereyi dolduran yedeğe geç (düğme kilitli kalmasın)
        await Promise.race([
          element.requestFullscreen(),
          new Promise((_, reject) => setTimeout(() => reject(new Error("fullscreen-timeout")), 1500)),
        ]);
        if (document.fullscreenElement !== element) throw new Error("fullscreen-not-entered");
      }
    } catch {
      // Keep the native view open if exit fails; entry can fall back to the window.
      if (!fullscreen) setFullscreen(true);
    } finally {
      pending.current = false;
    }
  }, [fullscreen, viewer]);

  return { fullscreen, toggleFullscreen, fullscreenTrigger: trigger };
}
