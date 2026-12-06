/** UI catalogue IDs. These illustrations do not define deformation presets. */
export interface NoseTemplate {
  id: string;
  name: string;
  description: string;
  detail: string;
}

export const NOSE_TEMPLATES: readonly NoseTemplate[] = [
  { id: "balanced", name: "Dengeli", description: "Sakin, dengeli hatlar", detail: "Yumuşak geçişler ve dengeli bir uç görünümü." },
  { id: "straight", name: "Düz profil", description: "Daha düz bir sırt çizgisi", detail: "Burun kökünden uca uzanan sade, düz bir profil." },
  { id: "soft-curve", name: "Yumuşak kavis", description: "Hafif kavisli bir siluet", detail: "Yumuşak sırt kavsi ve hafifçe yükselen bir uç." },
  { id: "lifted", name: "Kalkık uç", description: "Yukarı yönelen uç hattı", detail: "Daha kısa bir siluet ve yukarı yönelen uç görünümü." },
  { id: "defined", name: "Belirgin sırt", description: "Güçlü bir profil çizgisi", detail: "Belirgin sırt yapısı ve daha önde duran bir uç." },
  { id: "slender", name: "İnce hat", description: "Dar ve narin hatlar", detail: "Daha dar bir sırt, uç ve kanat görünümü." },
];

export type TemplateAngle = "quarter" | "profile";
export const templatePreview = (id: string, angle: TemplateAngle) => `/nose-templates/${id}-${angle}.webp`;
