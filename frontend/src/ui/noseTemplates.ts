/** Burun şablonu: seçilince `values` araç değerleri modele uygulanır (araç kimlikleri src/lib/nose.ts ile birebir). */
export interface NoseTemplate {
  id: string;
  name: string;
  description: string;
  detail: string;
  values: Record<string, number>;
  view: "front" | "right90" | "right45";
}

export const NOSE_TEMPLATES: readonly NoseTemplate[] = [
  { id: "balanced", name: "Dengeli", description: "Sakin, dengeli hatlar", detail: "Yumuşak geçişler ve dengeli bir uç görünümü.", values: { hump: -1, tipWidth: -0.5, tipRotation: 2 }, view: "right90" },
  { id: "straight", name: "Düz profil", description: "Daha düz bir sırt çizgisi", detail: "Burun kökünden uca uzanan sade, düz bir profil.", values: { hump: -2.5 }, view: "right90" },
  { id: "soft-curve", name: "Yumuşak kavis", description: "Hafif kavisli bir siluet", detail: "Yumuşak sırt kavsi ve hafifçe yükselen bir uç.", values: { hump: -1.5, tipRotation: 4, tipProjection: 0.5 }, view: "right90" },
  { id: "lifted", name: "Kalkık uç", description: "Yukarı yönelen uç hattı", detail: "Daha kısa bir siluet ve yukarı yönelen uç görünümü.", values: { tipRotation: 8, length: -1.5 }, view: "right90" },
  { id: "defined", name: "Belirgin sırt", description: "Güçlü bir profil çizgisi", detail: "Belirgin sırt yapısı ve daha önde duran bir uç.", values: { radix: 1, tipProjection: 1.5, dorsumWidth: 0.3 }, view: "right90" },
  { id: "slender", name: "İnce hat", description: "Dar ve narin hatlar", detail: "Daha dar bir sırt, uç ve kanat görünümü.", values: { dorsumWidth: -1, tipWidth: -1.2, alarBase: -1.5 }, view: "front" },
];

export type TemplateAngle = "quarter" | "profile";
export const templatePreview = (id: string) => `/nose-templates/${id}.webp`;
