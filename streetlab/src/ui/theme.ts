/**
 * Design tokens: colour, type, spacing, stacking, motion. The DOM gets them as
 * CSS custom properties (installed once at startup) and styles.css uses no
 * colour literals; the canvas widgets and the three.js scene read the same
 * values here. One exception: `body` keeps a `--c-bg` fallback, because it
 * paints before this module runs.
 */

export const color = {
  /* surfaces */
  bg: '#F1F4F8',
  surface: '#FFFFFF',
  surfaceAlt: '#F7F9FC',
  surfaceSunken: '#EDF1F6',
  border: '#E4E9F0',
  borderStrong: '#D2DAE5',

  /* type */
  text: '#141D28',
  textMuted: '#5F6E80',
  /** Decoration only (rules, icons, placeholders): 2.4:1 on white, never body text. */
  textFaint: '#9AA7B6',

  /* brand */
  accent: '#0FB5C9',
  accentDark: '#0A8DA0',
  accentSoft: '#E1F6F9',
  accentRing: 'rgba(15, 181, 201, 0.28)',
  /* Ink shades: the hue as text or as a fill under white text. Each clears
   * 4.5:1 on every surface and on its own soft tint (tests/themeContrast). */
  accentInk: '#0E7490',
  accentInkHover: '#0B5E75',

  /* semantic */
  ok: '#22C55E',
  okSoft: '#E6F9EE',
  warn: '#FF7A1A',
  warnSoft: '#FFF0E4',
  danger: '#E5484D',
  dangerSoft: '#FDECEC',
  okInk: '#167A3F',
  warnInk: '#A84A0B',
  dangerInk: '#B23B3F',
  /** Yield / give-way: between ok and warn. */
  caution: '#E5A23D',
  cautionInk: '#8A5A00',
  /** The attention banner's blue, distinct from the brand cyan. */
  attention: '#1F6FEB',

  /* domain */
  plan: '#2F80ED',
  planSoft: '#E8F1FE',
  ego: '#FFFFFF',
  laneMark: '#C6D0DC',
  referenceLine: '#16191D',
  /** The viewport before its first frame: the midday sky. */
  sky: '#CFE3F5',
} as const;

export const radius = {
  sm: '6px',
  md: '10px',
  lg: '14px',
  xl: '18px',
  pill: '999px',
} as const;

export const shadow = {
  card: '0 1px 2px rgba(20, 29, 40, 0.04), 0 4px 14px rgba(20, 29, 40, 0.06)',
  raised: '0 2px 6px rgba(20, 29, 40, 0.07), 0 14px 32px rgba(20, 29, 40, 0.10)',
  inset: 'inset 0 1px 2px rgba(20, 29, 40, 0.06)',
  /** Menus, toasts, notices, dialogs: everything that floats. */
  popover: '0 6px 18px rgba(20, 29, 40, 0.14)',
} as const;

/** Spacing steps in px. */
export const space = { 1: '4px', 2: '8px', 3: '12px', 4: '16px', 5: '20px', 6: '24px', 8: '32px' } as const;

/** Six type sizes; the stylesheet uses nothing else. */
export const fontSize = { xs: '10px', sm: '11px', md: '12px', lg: '13px', xl: '17px', display: '32px' } as const;

/** Stacking order, low to high. */
export const zIndex = { raised: 5, hud: 12, overlay: 20, panel: 40, popover: 60, modal: 100 } as const;

export const motion = {
  fast: '130ms',
  /** Panel collapse and drawer slide. */
  panel: '180ms',
  ease: 'ease',
  easeOut: 'cubic-bezier(0.16, 1, 0.3, 1)',
} as const;

// No webfont: the system UI font on every machine. 'Inter' led this stack but
// was never loaded, so the face differed by whether it happened to be installed.
export const font = {
  sans: `-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif`,
  mono: `'SF Mono', ui-monospace, 'JetBrains Mono', Menlo, Consolas, monospace`,
} as const;

/** Detection-class colours, shared by the 3D overlay and the lane widget. */
export const classColor: Record<string, string> = {
  car: '#5B7A99',
  truck: '#7C6BA8',
  bus: '#7C6BA8',
  motorcycle: '#4E8FA8',
  cyclist: '#4E8FA8',
  pedestrian: '#D4A03C',
  unknown: '#94A3B8',
};

/** Traffic-signal lamp colours. */
export const signalColor = {
  red: '#E5484D',
  yellow: '#F5A524',
  green: '#22C55E',
  flashing_yellow: '#F5A524',
  off: '#3A4450',
} as const;

/**
 * Sun/sky presets driven by the `time_of_day` render parameter. `ambient` is deliberately high relative to `intensity`: in a
 * light theme a shadow must read as a soft grey wash, not a black hole, so the
 * hemisphere fill carries most of the exposure and the sun supplies contrast.
 * `exposure` is the display grade's gain (Renderer.tsx `createDisplayChain`):
 * it pulls the bright presets back from washed out without touching the
 * lights, so the detector, which never runs the grade, sees the same scene.
 */
export const lighting = {
  morning: { sky: '#DCEAF6', horizon: '#F3EEE4', sun: '#FFE9C9', ground: '#D8D2C6', elev: 0.42, azim: 1.9, intensity: 1.35, ambient: 2.5, exposure: 0.9 },
  midday: { sky: color.sky, horizon: '#EFF4F8', sun: '#FFFAF0', ground: '#D6D3CB', elev: 0.95, azim: 0.9, intensity: 1.55, ambient: 2.7, exposure: 0.82 },
  golden: { sky: '#E8D9E8', horizon: '#FFE2C2', sun: '#FFD39B', ground: '#DCCBB8', elev: 0.24, azim: 2.6, intensity: 1.5, ambient: 2.35, exposure: 0.92 },
  overcast: { sky: '#DEE4EA', horizon: '#E9EDF1', sun: '#F2F5F8', ground: '#D5D8DB', elev: 0.7, azim: 1.2, intensity: 0.55, ambient: 3.1, exposure: 0.9 },
  // Moonlit: dark enough that the ego's headlight beams carry the road ahead.
  // The horizon (also the fog colour) sits below the moonlit road's
  // brightness; brighter, the fog washed the far street out to grey.
  night: { sky: '#0D1626', horizon: '#101824', sun: '#AFC3E8', ground: '#22262C', elev: 0.62, azim: 1.3, intensity: 0.4, ambient: 0.95, exposure: 1 },
} as const;

export type LightingPreset = keyof typeof lighting;

/** Flatten the token set into CSS custom properties on `:root`. */
export function installThemeVars(root: HTMLElement = document.documentElement): void {
  const set = (k: string, v: string) => root.style.setProperty(k, v);
  for (const [k, v] of Object.entries(color)) set(`--c-${kebab(k)}`, v);
  for (const [k, v] of Object.entries(radius)) set(`--r-${k}`, v);
  for (const [k, v] of Object.entries(shadow)) set(`--sh-${k}`, v);
  for (const [k, v] of Object.entries(space)) set(`--sp-${k}`, v);
  for (const [k, v] of Object.entries(fontSize)) set(`--fs-${k}`, v);
  for (const [k, v] of Object.entries(zIndex)) set(`--z-${k}`, String(v));
  set('--dur-fast', motion.fast);
  set('--dur-panel', motion.panel);
  set('--ease', motion.ease);
  set('--ease-out', motion.easeOut);
  set('--font-sans', font.sans);
  set('--font-mono', font.mono);
}

const kebab = (s: string): string =>
  s.replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`);

/** `#rrggbb` -> `rgba(r, g, b, a)`, for canvas fills that need transparency. */
export function alpha(hex: string, a: number): string {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
}

/** `#rrggbb` -> `0xrrggbb`, for three.js `Color` construction. */
export const hexInt = (hex: string): number => parseInt(hex.slice(1), 16);
