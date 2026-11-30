/**
 * The HS Finest mark: a rounded green tile with a rising "H" (the right post taller) and a gold spark.
 * The same shape is in every HS Finest app (FirstKnock orange, Payday green, Crew blue, accounts.hsfinest.com).
 */
export function HsfMark({ size = 26, className = "" }: { size?: number; className?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" aria-hidden="true" className={`hsf-mark ${className}`}>
      <defs>
        <linearGradient id="hsf-mark-g" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#1f9a6f" />
          <stop offset="1" stopColor="#0b4a37" />
        </linearGradient>
      </defs>
      <rect x="1" y="1" width="46" height="46" rx="12" fill="url(#hsf-mark-g)" />
      <path d="M15 19v16M32 12v23" stroke="#fff" strokeWidth="5.5" strokeLinecap="round" />
      <path d="M15 27h17" stroke="#fff" strokeWidth="5" strokeLinecap="round" />
      <path d="M39.5 6.5l1.2 3.1 3.1 1.2-3.1 1.2-1.2 3.1-1.2-3.1-3.1-1.2 3.1-1.2z" fill="#ffd166" />
    </svg>
  );
}
