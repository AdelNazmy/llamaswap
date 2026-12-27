// The mark: three bars of different heights, a swap in progress frozen mid-swap. It takes the
// current text colour.
export function Logo({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 64 64" className={className} role="img" aria-label="llamaswap" fill="currentColor">
      <rect x="10" y="18" width="9" height="28" rx="2.5" />
      <rect x="27.5" y="10" width="9" height="44" rx="2.5" opacity="0.55" />
      <rect x="45" y="24" width="9" height="16" rx="2.5" opacity="0.8" />
    </svg>
  )
}
