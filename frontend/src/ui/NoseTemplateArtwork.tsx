import { templatePreview, type TemplateAngle } from "./noseTemplates";

/** Each source contains two square views of one style; fit a whole view without stretching. */
export default function NoseTemplateArtwork({ id, angle = "quarter", label }: { id: string; angle?: TemplateAngle; label?: string }) {
  return <svg className="nose-template-artwork" viewBox="0 0 100 100" preserveAspectRatio="xMidYMid meet"
    role={label ? "img" : undefined} aria-label={label} aria-hidden={label ? undefined : true} data-angle={angle}>
    <svg width="100" height="100" overflow="hidden" aria-hidden="true">
      <image href={templatePreview(id)} x={angle === "profile" ? -100 : 0} y="0" width="200" height="100" />
    </svg>
  </svg>;
}
