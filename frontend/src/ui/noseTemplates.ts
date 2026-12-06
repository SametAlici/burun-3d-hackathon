import type { TemplateTarget } from "../lib/templateFit";

/**
 * Burun şablonu (src/lib/templateFit.ts): sırt kemeri kişinin kendi burnu ölçülerek hedef aralığa çekilir (aralıktaysa
 * dokunulmaz); uç/uzunluk/genişlik `fixed` ölçülü değişimlerdir. Hedefler şablon görsellerinin
 * üretim tariflerinden (docs/nose-template-art-prompts.json) türetildi.
 */
export interface NoseTemplate {
  id: string;
  name: string;
  description: string;
  detail: string;
  target: TemplateTarget;
  view: "front" | "right90" | "right45";
}

export const NOSE_TEMPLATES: readonly NoseTemplate[] = [
  { id: "balanced", name: "Dengeli", description: "Sakin, dengeli hatlar", detail: "Yumuşak geçişler ve dengeli bir uç görünümü.",
    // neredeyse düz sırt (yalnız belirgin kemer/çukur yumuşar), nötr–hafif kalkık yuvarlak uç
    target: { convexityMm: [-0.3, 0.5], fixed: { tipRotation: 2, tipWidth: -0.3 } }, view: "right90" },
  { id: "straight", name: "Düz profil", description: "Daha düz bir sırt çizgisi", detail: "Burun kökünden uca uzanan sade, düz bir profil.",
    // tamamen düz, biraz uzun sırt; yüksek kök; kalkık olmayan net uç
    target: { convexityMm: [0, 0], fixed: { length: 2, radix: 0.8, tipRotation: -2, tipProjection: -0.5, tipWidth: -0.5 } }, view: "right90" },
  { id: "soft-curve", name: "Yumuşak kavis", description: "Hafif kavisli bir siluet", detail: "Yumuşak sırt kavsi ve hafifçe yükselen bir uç.",
    // belirgin sığ içbükey sırt; hafif kalkık, kısalmamış, iyi projekte yuvarlak uç
    target: { convexityMm: [-2.2, -1.8], fixed: { tipRotation: 7, tipProjection: 1.5, tipWidth: -0.3 } }, view: "right90" },
  { id: "lifted", name: "Kalkık uç", description: "Yukarı yönelen uç hattı", detail: "Daha kısa bir siluet ve yukarı yönelen uç görünümü.",
    // kısa, hafif içbükey sırt; belirgin kalkık küçük uç; küçük delikler
    target: { convexityMm: [-1.5, -1], fixed: { tipRotation: 10, length: -3, tipWidth: -1, alarBase: -1.2, alarFlare: -0.6 } }, view: "right90" },
  { id: "defined", name: "Belirgin sırt", description: "Güçlü bir profil çizgisi", detail: "Belirgin sırt yapısı ve daha önde duran bir uç.",
    // dışbükey (Roma) sırt; uzun, iyi projekte; hafif aşağı bakan uç; güçlü sırt
    target: { convexityMm: [1.6, 2.2], fixed: { tipRotation: -5, length: 3, tipProjection: 2, dorsumWidth: 0.5, radix: 0.6 } }, view: "right90" },
  { id: "slender", name: "İnce hat", description: "Dar ve narin hatlar", detail: "Daha dar bir sırt, uç ve kanat görünümü.",
    // dar sırt/uç/kanat; düşük projeksiyon; hafif içbükey–düz profil
    target: { convexityMm: [-1, -0.5], fixed: { tipProjection: -1.5, length: 1, tipRotation: 2, dorsumWidth: -1.5, tipWidth: -1.6, alarBase: -2, alarFlare: -1 } }, view: "front" },
];

export type TemplateAngle = "quarter" | "profile";
// Taban yola göre (vite base "./"): uygulama alt yoldan ya da farklı porttan açılsa da resim bulunur
export const templatePreview = (id: string) => `${import.meta.env.BASE_URL}nose-templates/${id}.webp`;
