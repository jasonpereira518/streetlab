import { describe, expect, it } from 'vitest';
import { color } from '../src/ui/theme';

/** WCAG 2.x relative luminance of `#rrggbb`. */
function luminance(hex: string): number {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

type Token = keyof typeof color;
const SURFACES: Token[] = ['bg', 'surface', 'surfaceAlt', 'surfaceSunken'];
/** Every token the stylesheet sets as a text colour. `textFaint` is not one. */
const TEXT: Token[] = ['text', 'textMuted', 'accentInk', 'okInk', 'warnInk', 'dangerInk', 'cautionInk'];
/** Ink on its own tint: badges, chips, difficulty pills. */
const ON_SOFT: Array<[Token, Token]> = [
  ['accentInk', 'accentSoft'],
  ['okInk', 'okSoft'],
  ['warnInk', 'warnSoft'],
  ['dangerInk', 'dangerSoft'],
];
/** Fills that carry white text or a white icon. */
const UNDER_WHITE: Token[] = ['accentInk', 'accentInkHover', 'warnInk', 'dangerInk', 'attention'];

const AA = 4.5;

describe('theme contrast (WCAG AA, 4.5:1)', () => {
  for (const fg of TEXT) {
    for (const bg of SURFACES) {
      it(`${fg} on ${bg}`, () => {
        expect(contrast(color[fg], color[bg])).toBeGreaterThanOrEqual(AA);
      });
    }
  }
  for (const [fg, bg] of ON_SOFT) {
    it(`${fg} on ${bg}`, () => {
      expect(contrast(color[fg], color[bg])).toBeGreaterThanOrEqual(AA);
    });
  }
  for (const bg of UNDER_WHITE) {
    it(`white on ${bg}`, () => {
      expect(contrast('#FFFFFF', color[bg])).toBeGreaterThanOrEqual(AA);
    });
  }
  it('measures black on white as 21:1', () => {
    expect(contrast('#000000', '#FFFFFF')).toBeCloseTo(21, 5);
  });
});
