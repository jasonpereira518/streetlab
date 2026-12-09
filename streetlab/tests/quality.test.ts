import { describe, expect, it } from 'vitest';
import { QualityGovernor, qualityFromUrl } from '../src/three/quality';

/** Feed `seconds` of frames at a fixed interval pattern; returns the last tier. */
function run(g: QualityGovernor, seconds: number, pattern: number[]) {
  let t = 0;
  let i = 0;
  while (t < seconds * 1000) {
    const d = pattern[i++ % pattern.length];
    g.frame(d);
    t += d;
  }
  return g.tier;
}

describe('QualityGovernor', () => {
  it('stays high while every frame makes the display interval', () => {
    const g = new QualityGovernor();
    expect(run(g, 60, [16.7])).toBe('high');
    expect(run(g, 60, [8.3])).toBe('high'); // a 120 Hz display, keeping up
  });

  it('steps down one tier at a time while frames are missed', () => {
    const g = new QualityGovernor();
    run(g, 2, [16.7]); // learns the display cadence first
    expect(run(g, 6, [16.7, 33.4])).toBe('medium');
    expect(run(g, 6, [16.7, 33.4])).toBe('low');
    expect(run(g, 30, [16.7, 33.4])).toBe('low'); // the floor
  });

  it('judges a 120 Hz display against its own cadence, not 60 Hz', () => {
    const g = new QualityGovernor();
    run(g, 6, [8.3]);
    // 60 fps would be perfect on a 60 Hz panel; on this one it is every other frame missed.
    expect(run(g, 6, [16.7])).toBe('medium');
  });

  it('ignores stalls and anything during a settle', () => {
    const g = new QualityGovernor();
    run(g, 5, [16.7]);
    g.frame(2000); // hidden tab
    g.settle(); // scene switch
    expect(run(g, 2.5, [50])).toBe('high');
  });

  it('tries the tier above after a clean spell, and waits longer after a failed try', () => {
    const g = new QualityGovernor();
    run(g, 2, [16.7]);
    run(g, 6, [16.7, 33.4]);
    expect(g.tier).toBe('medium');
    expect(run(g, 14, [16.7])).toBe('high'); // 3 s settle + 10 s clean
    expect(run(g, 6, [16.7, 33.4])).not.toBe('high'); // the try failed
    // 14 s clean was enough the first time; after a failed try it is not.
    expect(run(g, 14, [16.7])).not.toBe('high');
    expect(run(g, 60, [16.7])).toBe('high');
  });

  it('reads ?quality=', () => {
    expect(qualityFromUrl('?quality=low')).toBe('low');
    expect(qualityFromUrl('?mock=1&quality=auto')).toBe('auto');
    expect(qualityFromUrl('?quality=ultra')).toBeNull();
    expect(qualityFromUrl('')).toBeNull();
  });
});
