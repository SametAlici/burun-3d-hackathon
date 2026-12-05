import { lazy, Suspense, useEffect, useState } from "react";
import type { HeadView } from "./WireframeHead";
import { TOOLS, formatValue } from "../lib/nose";
import "./landing.css";

const WireframeHead = lazy(() => import("./WireframeHead"));
const Arrow = ({ diagonal = false }: { diagonal?: boolean }) => <svg width="19" height="19" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d={diagonal ? "M6 18 18 6M6 6h12v12" : "M4 12h15m-6-6 6 6-6 6"} stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" /></svg>;
const toolGroups = [
  { label: "Burun sırtı", ids: ["hump", "dorsumWidth", "radix", "length", "supratip", "deviation"], description: "Sırt çizgisinden burun köküne; uzunluk, kemer ve simetriyi birlikte değerlendirin." },
  { label: "Burun ucu", ids: ["tipProjection", "tipRotation", "tipWidth"], description: "Uç çıkıklığı, kalkıklık ve genişlik. Küçük bir dokunuşun farklı açılardaki etkisini görün." },
  { label: "Kanatlar", ids: ["alarBase", "alarFlare", "columella"], description: "Kanat tabanı, açıklık ve delikler arası köprüyü kendi modeliniz üzerinde keşfedin." },
];
function FaceIcon({ profile = false }: { profile?: boolean }) {
  return <svg viewBox="0 0 70 90" fill="none" aria-hidden="true">{profile ? <path d="M24 80V64C6 42 16 12 38 10s24 16 22 29l7 10-11 4c1 12-5 18-14 19v8M49 37h7M46 58l10-1" /> : <path d="M20 80V68C6 57 8 27 16 17s31-10 39 0 9 40-5 51v12M20 68c10 12 20 12 30 0M22 37h4m19 0h4M35 37l-4 15h8M27 59c5 4 11 4 17 0M14 80h42" />}</svg>;
}

export default function LandingPage({ onStudio }: { onStudio: (demo?: boolean) => void }) {
  const [rotating, setRotating] = useState(() => !window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const [view, setView] = useState<HeadView>("angle");
  const [viewRequest, setViewRequest] = useState(0);
  const [group, setGroup] = useState(0);
  useEffect(() => {
    const preference = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setRotating(!preference.matches);
    preference.addEventListener("change", update);
    return () => preference.removeEventListener("change", update);
  }, []);
  const studioLink = (demo = false) => (event: React.MouseEvent<HTMLAnchorElement>) => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault(); onStudio(demo);
  };
  const setAngle = (next: HeadView) => { setView(next); setViewRequest(value => value + 1); setRotating(false); };
  return <div className="landing">
    <a className="skip-link" href="#main-content">İçeriğe geç</a>
    <header className="landing-header">
      <a className="brand" href="/" aria-label="Burun 3D anasayfa"><svg width="31" height="36" viewBox="0 0 31 36" fill="none" aria-hidden="true"><path d="M18 3C10 3 6 8 7 16l-4 6 6 2c0 7 4 9 11 9M18 3c7 0 11 5 10 13-1 7-6 9-6 17M15 10c-1 7-1 10-4 14h7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" /></svg><span>burun<sup>3D</sup></span></a>
      <nav className="landing-nav" aria-label="Ana gezinme"><a href="/" aria-current="page">Anasayfa</a><a href="#nasil-calisir">Nasıl çalışır</a></nav>
      <a className="header-cta" href="/#/studio" onClick={studioLink()}>Stüdyoyu aç <Arrow diagonal /></a>
    </header>
    <main id="main-content">
      <section className="perspective-hero" aria-labelledby="hero-heading">
        <div className="perspective-copy">
          <h1 id="hero-heading">Yüzünüzü yeniden<br /><span>keşfedin.</span></h1>
          <p>Fotoğraflarınızdan size özel bir 3D model.<br className="desktop-break" />Her açıdan, tüm detaylarıyla.</p>
          <div className="hero-actions"><a className="primary-cta" href="/#/studio" onClick={studioLink()}>Simülasyonu keşfet <Arrow /></a><a className="demo-link" href="/?demo=1#/studio" onClick={studioLink(true)}>Demo ile dene</a></div>
        </div>
        <div className="perspective-object">
          <div className="sculpture-light" aria-hidden="true" /><div className="sculpture-shadow" aria-hidden="true" />
          <svg className="sculpture-orbit" viewBox="0 0 800 180" fill="none" aria-hidden="true"><ellipse cx="400" cy="90" rx="385" ry="65" stroke="currentColor" strokeWidth="1.1" /></svg>
          <Suspense fallback={<p className="head-status">3D önizleme hazırlanıyor…</p>}><WireframeHead rotating={rotating} view={view} viewRequest={viewRequest} /></Suspense>
          <div className="orbit-points" role="group" aria-label="Model açı noktaları"><button className="orbit-front" aria-label="Ön görünüm" onClick={() => setAngle("front")} /><button className="orbit-angle" aria-label="45 derece görünüm" onClick={() => setAngle("angle")} /><button className="orbit-profile" aria-label="Profil görünümü" onClick={() => setAngle("profile")} /></div>
          <span className="sculpture-caption">Örnek model</span>
          <div className="sculpture-controls"><div className="angle-controls" role="group" aria-label="Kafa görünümü">{([["front", "Ön"], ["angle", "45°"], ["profile", "Profil"]] as const).map(([value, label]) => <button key={value} aria-pressed={view === value && !rotating} onClick={() => setAngle(value)}>{label}</button>)}</div>
          <div className="rotation-hint"><span><svg width="23" height="14" viewBox="0 0 30 16" fill="none" aria-hidden="true"><path d="M3 8c6-4 18-4 24 0M7 3 3 8l5 3m15-8 4 5-5 3" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" /></svg>Sürükleyin, başka bir açıdan bakın</span><button className="rotation-toggle" aria-label={rotating ? "Otomatik dönüşü durdur" : "Otomatik dönüşü başlat"} aria-pressed={rotating} onClick={() => setRotating(value => !value)}><svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">{rotating ? <path d="M3 2v8m6-8v8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /> : <path d="m4 2 6 4-6 4Z" fill="currentColor" />}</svg></button></div></div>
        </div>
      </section>
      <div className="hero-proof"><span>3 fotoğrafla başlayın</span><i aria-hidden="true" /><span>12 araçla keşfedin</span><i aria-hidden="true" /><span>Öncesi ve sonrası</span></div>
      <a className="scroll-invitation" href="#nasil-calisir" aria-label="Nasıl çalıştığını keşfet"><svg width="25" height="20" viewBox="0 0 24 20" fill="none" aria-hidden="true"><path d="m5 6 7 7 7-7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></svg></a>

      <section className="home-process" id="nasil-calisir" aria-labelledby="process-title">
        <div className="section-intro"><h2 id="process-title">Üç kareyle başlar.<br /><span>Size ait bir boyuta dönüşür.</span></h2><p>Ön ve iki çapraz fotoğraf.<br />Yüzünüzün detaylarını birlikte görmenin yeni bir yolu.</p></div>
        <div className="process-layout"><div className="photo-composition" aria-label="Gerekli fotoğraf açıları"><div className="reference-photo left-photo"><FaceIcon profile /><span>Sol çapraz</span></div><div className="reference-photo front-photo"><FaceIcon /><span>Ön</span></div><div className="reference-photo right-photo"><FaceIcon profile /><span>Sağ çapraz</span></div><div className="photo-composition-caption">Aynı ışık. Nötr ifade. Üç farklı açı.</div></div>
        <ol className="process-list"><li><span>1</span><div><h3>Fotoğraflarınızı ekleyin.</h3><p>Çekim rehberini izleyin. Profil fotoğrafları ve kısa video, modeli oluştururken ek bilgi sağlar.</p></div></li><li><span>2</span><div><h3>Modelinizle tanışın.</h3><p>3D yüzünüzü çevirin; ön, çapraz, profil ve alt görünümden inceleyin.</p></div></li><li><span>3</span><div><h3>Olasılıkları karşılaştırın.</h3><p>Burun araçlarıyla düzenleyin. Öncesi ve sonrasını aynı açıdan değerlendirin.</p></div></li></ol></div>
      </section>
      <section className="home-tools" id="araclar" aria-labelledby="tools-title"><div className="tools-description"><h2 id="tools-title">Detaylarda,<br /><span>sizin kontrolünüz.</span></h2><p>Burun sırtından uç açısına, 12 araçla farklı olasılıkları keşfedin. Her düzenlemeyi milimetre, derece veya yüzde cinsinden takip edin.</p><a className="text-action" href="/?demo=1#/studio" onClick={studioLink(true)}>Araçları demo modelde deneyin <Arrow diagonal /></a></div>
        <div className="tools-preview"><div className="tool-category-controls" role="group" aria-label="Araç gruplarını keşfet">{toolGroups.map((item, index) => <button key={item.label} aria-pressed={group === index} onClick={() => setGroup(index)}>{item.label}</button>)}</div><p className="tool-group-description" aria-live="polite">{toolGroups[group].description}</p><dl className="tool-range-list">{TOOLS.filter(tool => toolGroups[group].ids.includes(tool.id)).map(tool => <div key={tool.id}><dt>{tool.label}</dt><dd>{formatValue(tool.min, tool.unit)} <span>→</span> {formatValue(tool.max, tool.unit)}</dd></div>)}</dl><span className="tools-note">Gerçek araçlar. Tanımlı aralıklar. Karar sizin.</span></div>
      </section>
      <section className="home-compare" aria-labelledby="compare-title"><div><h2 id="compare-title">Bir değişiklik.<br /><span>Altı farklı bakış.</span></h2><p>Yan yana veya perde karşılaştırmasıyla farkı görün. Ölçüm çizgilerini açın, modelinizi ve karşılaştırma paftanızı dışa aktarın.</p></div><div className="view-index" aria-label="Altı standart görünüm">{["Ön", "Sağ 45°", "Sol 45°", "Sağ profil", "Sol profil", "Alt"].map((label, index) => <div key={label}><FaceIcon profile={index === 3 || index === 4} /><span>{label}</span></div>)}</div></section>
      <section className="home-questions" aria-labelledby="questions-title"><h2 id="questions-title">Başlamadan önce.</h2><div><details><summary>Fotoğraf yüklemeden deneyebilir miyim?</summary><p>Evet. Demo modeliyle araçları, görünümleri ve karşılaştırmayı deneyebilirsiniz. Kendi yüz modelinizi oluşturmak için üç fotoğraf ve model sunucusuna bağlantı gerekir.</p></details><details><summary>Hangi dosyaları dışa aktarabilirim?</summary><p>3D model ve değişiklikler JSON dosyasını birlikte, karşılaştırma paftasını ise PNG veya PDF olarak dışa aktarabilirsiniz.</p></details><details><summary>Simülasyon neyi gösterir?</summary><p>Bu araç olasılıkları görselleştirmek içindir. Tıbbi tanı veya cerrahi sonuç garantisi sunmaz.</p></details></div></section>
      <section className="home-invitation"><div><h2>Yeni bir açıya<br />hazır mısınız?</h2><p>Önce keşfedin. Sonra kendi modelinizle deneyin.</p></div><a href="/#/studio" onClick={studioLink()}>Stüdyoyu aç <Arrow diagonal /></a></section>
    </main>
    <footer className="landing-footer"><span>burun<sup>3D</sup></span><p>Olasılıkları görselleştirin.</p><div className="footer-notes"><small>Tıbbi tanı veya cerrahi sonuç garantisi değildir.</small><a href="https://open.smk.dk/artwork/image/KAS2232" target="_blank" rel="noreferrer">David başı · SMK Open · Public Domain</a></div></footer>
  </div>;
}
