import { lazy, Suspense, useEffect, useState } from "react";
import type { HeadView } from "./WireframeHead";
import "./landing.css";

const WireframeHead = lazy(() => import("./WireframeHead"));
const Arrow = ({ diagonal = false }: { diagonal?: boolean }) => <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d={diagonal ? "M6 18 18 6M6 6h12v12" : "M4 12h15m-6-6 6 6-6 6"} stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" /></svg>;

function Profile({ variant = "front" }: { variant?: "front" | "angle" | "profile" }) {
  return <svg viewBox="0 0 80 90" fill="none" aria-hidden="true" className={`face-line face-line--${variant}`}>
    {variant === "profile" ? <path d="M29 77c2-12 1-12-3-17-4-4-6-8-5-13l-5-3 7-9c0-17 6-26 20-26 17 0 24 12 22 27-1 12-9 19-13 26l1 15M23 35l7 1m-7 17 8-1M30 78h27" /> : <>
      <path d="M22 77l2-14C13 52 13 28 20 17c8-13 30-13 39 0 7 11 6 34-5 46l3 14M18 37c-8-4-7 13 0 13m44-13c8-4 7 13 0 13M24 63c10 12 22 12 30 0M29 35h4m14 0h4M39 36l-3 14h8M32 57c5 4 11 4 16 0" />
      <path d="M21 77c10-5 27-5 37 0M20 22c12 5 27 5 40 0" opacity=".4" />
    </>}
  </svg>;
}

export default function LandingPage({ onStudio }: { onStudio: () => void }) {
  const [rotating, setRotating] = useState(() => !window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const [view, setView] = useState<HeadView>("angle");
  const [viewRequest, setViewRequest] = useState(0);
  useEffect(() => {
    const preference = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setRotating(!preference.matches);
    preference.addEventListener("change", update);
    return () => preference.removeEventListener("change", update);
  }, []);
  const studioLink = (event: React.MouseEvent<HTMLAnchorElement>) => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault(); onStudio();
  };
  const setAngle = (next: HeadView) => { setView(next); setViewRequest(value => value + 1); setRotating(false); };
  return <div className="landing">
    <header className="landing-header">
      <a className="brand" href="/" aria-label="Burun 3D anasayfa">
        <svg width="31" height="36" viewBox="0 0 31 36" fill="none" aria-hidden="true"><path d="M18 3C10 3 6 8 7 16l-4 6 6 2c0 7 4 9 11 9M18 3c7 0 11 5 10 13-1 7-6 9-6 17M15 10c-1 7-1 10-4 14h7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" /></svg>
        <span>burun<span className="brand-3d">3D</span></span>
      </a>
      <nav className="landing-nav" aria-label="Ana gezinme">
        <a href="/" aria-current="page">Anasayfa</a>
        <a href="/#/studio" onClick={studioLink}>Simülasyon Stüdyosu</a>
      </nav>
      <a className="header-cta" href="/#/studio" onClick={studioLink}>Stüdyoyu aç <Arrow diagonal /></a>
    </header>

    <main id="main-content">
      <section className="landing-hero" aria-labelledby="hero-heading">
        <div className="hero-copy">
          <h1 id="hero-heading">Kendinize yeni bir<br /><span>açıdan bakın.</span></h1>
          <p>Fotoğraflarınızdan size özel bir 3D yüz modeli.<br className="desktop-break" /> Olasılıkları keşfedin. Her açıdan, tüm detaylarıyla.</p>
          <a className="primary-cta" href="/#/studio" onClick={studioLink}>Simülasyonu keşfet <Arrow /></a>
        </div>

        <div className="head-experience">
          <div className="head-halo" aria-hidden="true" />
          <div className="head-floor" aria-hidden="true" />
          <Suspense fallback={<div className="head-status">3D önizleme hazırlanıyor…</div>}><WireframeHead rotating={rotating} view={view} viewRequest={viewRequest} /></Suspense>

          <article className="glass-card photo-card">
            <div className="card-topline"><span className="card-symbol"><svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="m8 6 1.5-2h5L16 6h3a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h3Z"/><circle cx="12" cy="12" r="4"/></svg></span><span>Size özel bir başlangıç</span></div>
            <h2>Üç fotoğraf.<br />Yepyeni bir boyut.</h2>
            <div className="photo-trio"><div><Profile variant="angle" /><span>Sol</span></div><div><Profile /><span>Ön</span></div><div><Profile variant="angle" /><span>Sağ</span></div></div>
            <p>Ön ve iki çapraz fotoğrafınız,<br />3D modelinizin başlangıcı.</p>
          </article>

          <article className="glass-card precision-card">
            <span className="live-dot precision-dot" aria-hidden="true" />
            <div className="precision-heading"><strong>12</strong><h2>araç.<br />İnce düşünülmüş.</h2></div>
            <div className="mini-adjustment"><span>Burun sırtı</span><span>mm</span><div><i /></div></div>
            <div className="mini-adjustment"><span>Uç açısı</span><span>°</span><div><i /></div></div>
            <p>Milimetre ve derece cinsinden<br />hassas düzenlemeler.</p>
          </article>

          <article className="glass-card angles-card">
            <div className="card-topline"><svg className="orbit-icon" viewBox="0 0 28 28" fill="none" aria-hidden="true"><ellipse cx="14" cy="14" rx="12" ry="5" transform="rotate(-35 14 14)" /><path d="M14 3c-8 0-8 22 0 22s8-22 0-22Z" /><circle cx="14" cy="14" r="2" /></svg><span>Tek bir açıyla yetinmeyin.</span></div>
            <h2>Her açıdan, siz.</h2>
            <p>Modeli çevirin.<br />Yeni perspektifler keşfedin.</p>
            <div className="angle-controls" role="group" aria-label="Kafa görünümü">
              {([ ["front", "Ön"], ["angle", "45°"], ["profile", "Profil"] ] as const).map(([value, label]) => <button key={value} aria-pressed={!rotating && view === value} onClick={() => setAngle(value)}>{label}</button>)}
            </div>
          </article>

          <article className="glass-card compare-card">
            <div className="compare-drawing"><Profile variant="profile" /><Profile variant="profile" /><span className="compare-divider" /></div>
            <div><h2>Farkı görün.</h2><p>Öncesi ve sonrası.<br />Aynı açı, yeni olasılıklar.</p></div>

          </article>

          <div className="model-controls">
            <span><svg width="15" height="15" viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="m6 5-4 5 4 5m8-10 4 5-4 5M2 10h16" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" /></svg> Çevirmek için sürükleyin</span>
            <button onClick={() => setRotating(!rotating)} aria-label={rotating ? "Kafanın otomatik dönüşünü durdur" : "Kafanın otomatik dönüşünü başlat"} aria-pressed={rotating}>
              {rotating ? <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M3 2v8m6-8v8" stroke="currentColor" strokeWidth="2" strokeLinecap="round" /></svg> : <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="m4 2 6 4-6 4Z" fill="currentColor" /></svg>}
            </button>
          </div>
          <span className="model-disclaimer">Etkileşimli örnek model</span>
        </div>
        <a className="discover-link" href="#nasil-calisir">Biraz daha yakından bakın <span aria-hidden="true">↓</span></a>
      </section>

      <section className="journey-section" id="nasil-calisir" aria-labelledby="journey-heading">
        <div className="journey-intro"><h2 id="journey-heading">Bir fikirden<br /><span>yeni bir perspektife.</span></h2><p>Kendinize ait detayları keşfetmek için<br className="desktop-break" /> karmaşık araçlara ihtiyacınız yok.</p></div>
        <div className="journey-steps">
          <article><span className="step-number">1</span><h3>Fotoğraflarınızı ekleyin.</h3><p>Ön, sağ ve sol çaprazdan üç fotoğrafla başlayın. Çekim rehberi size yol göstersin.</p></article>
          <article><span className="step-number">2</span><h3>Olasılıkları keşfedin.</h3><p>3D modelinizi döndürün. Burun şeklini 12 araçla, kendi temponuzda düzenleyin.</p></article>
          <article><span className="step-number">3</span><h3>Yan yana değerlendirin.</h3><p>Değişimi altı standart açıdan karşılaştırın. Modelinizi ve karşılaştırma paftanızı dışa aktarın.</p></article>
        </div>
        <div className="journey-action"><a href="/#/studio" onClick={studioLink}>Kendi perspektifinizi keşfedin <Arrow diagonal /></a><span>Fotoğraf eklemeden de demo kafayla deneyebilirsiniz.</span></div>
      </section>
    </main>
    <footer className="landing-footer"><span>burun<span className="brand-3d">3D</span></span><p>Olasılıkları görselleştirin.</p><div className="footer-notes"><small>Tıbbi tanı veya cerrahi sonuç garantisi değildir.</small><a href="/models/LeePerrySmith_License.txt" target="_blank" rel="noreferrer">Örnek model: Lee Perry-Smith · CC BY 3.0</a></div></footer>
  </div>;
}
