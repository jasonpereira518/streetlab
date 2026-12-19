/**
 * Adaptive render quality for machines that cannot hold the display's frame
 * rate at full quality (integrated GPUs, 4K panels, 120 Hz screens).
 *
 * Only what the user's view costs is ever lowered: the scene pass's
 * resolution and the bloom. The detector camera (its own 640x384 target),
 * the cockpit's centre screen, and the shadow map (the detector reads it
 * too) never change, so nothing the simulator or the detector sees depends
 * on the tier.
 */

export type Tier = 'high' | 'medium' | 'low';
export type QualityMode = 'auto' | Tier;

/** `scale` multiplies the display pixel ratio (itself capped at 2). */
export const TIERS: Record<Tier, { scale: number; bloom: boolean }> = {
  high: { scale: 1, bloom: true },
  medium: { scale: 0.75, bloom: true },
  low: { scale: 0.5, bloom: false },
};

const ORDER: Tier[] = ['high', 'medium', 'low'];
/** Frames are judged in windows this long. */
const WINDOW_MS = 2000;
/** A frame that took this many display intervals or more was a miss. */
const MISS_FACTOR = 1.5;
/** A window with more misses than this share steps down a tier. */
const MISS_SHARE = 0.1;
/** No decisions for this long after a tier change, a scene switch or a stall. */
const SETTLE_MS = 3000;
/** Clean time at a lower tier before trying the next one up; doubles after a failed try. */
const FIRST_RETRY_MS = 10_000;
const MAX_RETRY_MS = 120_000;
/** Anything slower than every display on sale: 60 Hz. */
const SLOWEST_REFRESH_MS = 1000 / 60;

/**
 * Picks a tier from display frame intervals alone, so it costs nothing on the
 * GPU. Under vsync an interval cannot show spare headroom, only misses, so it
 * steps down on sustained misses and back up by trying the higher tier after
 * a clean spell, waiting twice as long after each try that fails.
 */
export class QualityGovernor {
  tier: Tier = 'high';
  /** The display's frame interval: the fastest steady cadence seen, at most 60 Hz's. */
  refreshMs = SLOWEST_REFRESH_MS;
  private window: number[] = [];
  private windowMs = 0;
  private settleMs = SETTLE_MS;
  private cleanMs = 0;
  private retryMs = FIRST_RETRY_MS;
  /** Time since the last step up, while that step is still on trial. */
  private sinceUp: number | null = null;

  /** Pause judging (scene switch, tab hidden): those frames say nothing about steady cost. */
  settle(ms = SETTLE_MS): void {
    this.settleMs = Math.max(this.settleMs, ms);
    this.window = [];
    this.windowMs = 0;
  }

  /** Feed one display frame interval; returns the tier to render the next frame at. */
  frame(intervalMs: number): Tier {
    if (!(intervalMs > 0)) return this.tier;
    // A stall (hidden tab, debugger, GC storm) is not render cost.
    if (intervalMs > 250) {
      this.settle(1000);
      return this.tier;
    }
    if (this.sinceUp !== null) this.sinceUp += intervalMs;
    if (this.settleMs > 0) {
      this.settleMs -= intervalMs;
      return this.tier;
    }
    this.window.push(intervalMs);
    this.windowMs += intervalMs;
    if (this.windowMs < WINDOW_MS) return this.tier;

    const sorted = [...this.window].sort((a, b) => a - b);
    // The fastest tenth of a window is the display's own cadence when the
    // renderer keeps up at all; never assume slower than 60 Hz.
    this.refreshMs = Math.min(this.refreshMs, Math.max(4, sorted[Math.floor(sorted.length * 0.1)]));
    const misses = sorted.filter((d) => d >= this.refreshMs * MISS_FACTOR).length;
    const elapsed = this.windowMs;
    this.window = [];
    this.windowMs = 0;

    const i = ORDER.indexOf(this.tier);
    if (misses / sorted.length > MISS_SHARE) {
      this.cleanMs = 0;
      if (i < ORDER.length - 1) {
        // A step up that could not hold: wait longer before the next try.
        if (this.sinceUp !== null && this.sinceUp < 2 * SETTLE_MS + WINDOW_MS) {
          this.retryMs = Math.min(MAX_RETRY_MS, this.retryMs * 2);
        }
        this.step(ORDER[i + 1]);
      }
      return this.tier;
    }
    if (misses === 0 && i > 0) {
      this.cleanMs += elapsed;
      if (this.cleanMs >= this.retryMs) {
        this.cleanMs = 0;
        this.step(ORDER[i - 1]);
        this.sinceUp = 0;
      }
    }
    return this.tier;
  }

  private step(to: Tier): void {
    if (ORDER.indexOf(to) > ORDER.indexOf(this.tier)) this.sinceUp = null;
    this.tier = to;
    this.settle();
  }
}

/** `?quality=high|medium|low|auto` pins the starting mode (captures and e2e use `high`). */
export function qualityFromUrl(search: string): QualityMode | null {
  const q = new URLSearchParams(search).get('quality');
  return q === 'auto' || q === 'high' || q === 'medium' || q === 'low' ? q : null;
}
