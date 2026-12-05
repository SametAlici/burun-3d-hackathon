import type { Slot } from "../lib/api";

export interface PoseIconProps {
  slot: Slot;
  className?: string;
}

export default function PoseIcon({ slot, className = "w-16 h-16" }: PoseIconProps) {
  return (
    <svg
      viewBox="0 0 64 64"
      width={64}
      height={64}
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
    >
      {slot === "front" && (
        <g>
          {/* Oval head outline */}
          <ellipse cx="32" cy="30" rx="15" ry="19.5" />
          {/* Ears */}
          <path d="M17 27c-2.2 0-2.6 5.5 0 6.5" />
          <path d="M47 27c2.2 0 2.6 5.5 0 6.5" />
          {/* Eyes */}
          <circle cx="26" cy="27.5" r="1.6" />
          <circle cx="38" cy="27.5" r="1.6" />
          {/* Centered nose line */}
          <path d="M32 25.5v9" />
          <path d="M29.8 35.5c1.3.9 3.1.9 4.4 0" />
          {/* Neutral mouth */}
          <path d="M27.5 41.2c2.4 1.1 6.6 1.1 9 0" />
          {/* Neck */}
          <path d="M26.5 48.5v5.5" />
          <path d="M37.5 48.5v5.5" />
        </g>
      )}

      {(slot === "right45" || slot === "left45") && (
        /* Tıbbi standart (şartname simgeleri): sağ çapraz = kişinin sağ yanı kameraya dönük,
           burun görüntüde SAĞA bakar. Çizim sola bakan burunla yapılıp sağ için aynalanır. */
        <g transform={slot === "right45" ? "translate(64 0) scale(-1 1)" : undefined}>
          {/* 3/4 turned head outline */}
          <path d="M33.5 10.5c9 0 15 7.5 15 18 0 6-2 11.5-5.5 15.5-2.7 3-6.5 5.5-12.5 5.8-4.8.2-8.8-2.2-10.8-5.8-2-3.5-2.7-8.2-2.7-13.5 0-12 6.8-20 16.5-20z" />
          {/* Visible back-side ear */}
          <path d="M46.5 27.5c2.3 0 2.8 5.5 0 6.8" />
          {/* Farther eye (smaller) and nearer eye */}
          <ellipse cx="21.5" cy="27.5" rx="1.1" ry="1.6" />
          <ellipse cx="30.5" cy="27.5" rx="1.7" ry="1.7" />
          {/* Nose shifted toward image-left */}
          <path d="M25.5 25.5l-2.6 8.5c-.3 1 .4 1.8 1.5 1.8h2.3" />
          {/* Mouth shifted toward image-left */}
          <path d="M22.5 41.2c2 1 5 1 6.8.1" />
          {/* Neck */}
          <path d="M27.5 49.5v4.5" />
          <path d="M38.5 47.5v6.5" />
        </g>
      )}

      {(slot === "right90" || slot === "left90") && (
        /* Sağ profil = burun görüntüde sağa bakar (aynalanmış çizim). */
        <g transform={slot === "right90" ? "translate(64 0) scale(-1 1)" : undefined}>
          {/* Side profile silhouette */}
          <path d="M30 53.5V48.5C25.8 48.5 22 47.8 21 45.4c-.5-1.4.2-2.5-.5-3.5-.8-1.1.3-2.2 1.3-2.9-1.4-.8-2-2-1.3-3.8l-5.3-1.6c-1.2-.4-1.4-1.8-.4-2.8l5.7-5.6c.1-4 1.6-9 6-11.8 4.5-2.7 11.5-2.7 16.5 1.3 4.5 3.6 6 10 5 16.5-.8 5-3.5 8.5-5.5 11.5v10.8" />
          {/* Profile eye and brow */}
          <path d="M22 23.2c1.4-.8 3.2-.8 4.4-.1" />
          <ellipse cx="24.8" cy="26.2" rx="1.6" ry="1.1" />
          {/* Side ear */}
          <path d="M36.5 28.5c2-1 3.7.7 3.1 3.3-.5 2.2-1.8 3.5-3.1 3.1" />
        </g>
      )}

      {slot === "bottom" && (
        <g>
          {/* Alttan bakış: çene altı, burun delikleri yukarıda */}
          <path d="M16 22c2 14 8 26 16 26s14-12 16-26" />
          <path d="M22 44c3 3.5 6.5 5 10 5s7-1.5 10-5" />
          <ellipse cx="28.5" cy="21" rx="2.6" ry="1.6" />
          <ellipse cx="35.5" cy="21" rx="2.6" ry="1.6" />
          <path d="M25 17c2-4 12-4 14 0" />
          <path d="M26.5 30c3 1.6 8 1.6 11 0" />
          {/* Yukarı bakış oku */}
          <path d="M32 62v-8" />
          <path d="M29 57l3-3 3 3" />
        </g>
      )}

      {slot === "video" && (
        <g>
          {/* Curved sweeping arrow above camera */}
          <path d="M16 18.5a20 20 0 0 1 32 0" />
          <path d="M44.2 14.2l4 4.4-5.4.8" />
          {/* Camera body */}
          <rect x="13.5" y="25" width="26.5" height="19.5" rx="3.5" />
          {/* Camera lens */}
          <path d="M40 31l10-5v17.5l-10-5" />
          {/* Play icon inside camera */}
          <path d="M24 30.8l6.8 4-6.8 4v-8z" />
        </g>
      )}
    </svg>
  );
}
