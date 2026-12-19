/**
 * Render-time playback clock for the ego.
 *
 * Three clocks run free in this system and none of them is phase-locked to
 * the others: the sim thread steps at 60 Hz, the websocket push loop samples
 * the sim's latest-wins slot at its own 60 Hz, and the display refreshes at
 * whatever the monitor does (60 Hz, 120 Hz, or nothing at all while the tab
 * is hidden). Measured against the real backend, the sim time carried by
 * consecutively *delivered* frames advances by 0, 1, 2 or 3 ticks — 87.5% of
 * frames are one tick, the other 12.5% are duplicates or double-jumps.
 *
 * Binding the ego's rendered pose to frame *arrival* therefore makes it stall
 * for a frame and then lurch, while the chase camera — damped against real
 * display `dt` — keeps gliding. That relative motion is what reads on screen
 * as the car jumping back and forth.
 *
 * The fix is to stop rendering arrivals and start rendering *time*. This
 * class keeps a short history of frames, runs a local clock that advances
 * with real display `dt` and is phase-locked to the stream a fraction of a
 * frame in the past, and interpolates between the two frames bracketing it.
 * The cost is that buffered latency: ~25 ms on a steady stream, more on one
 * whose delivery is uneven (see `GAP_DECAY`), which is the standard price for
 * smooth playback of a discretely-sampled stream.
 *
 * Everything else that moves rides the same clock: the sample carries the two
 * frames it sits between and how far along it is, and traffic, detection
 * outlines and hazard boxes interpolate their own poses with `poseBetween`.
 * One clock for all of them is what keeps an outline locked to its car.
 */
import type { Pose, StateUpdate, Vec2 } from '../schema';
import { angleDelta, clamp, damp, lerp } from '../units';

/** Everything the renderer draws on the playback clock rather than on arrival. */
export interface RenderSample {
  pose: Pose;
  speed_mps: number;
  steering_angle: number;
  accel_mps2: number;
  /**
   * The plan ribbon. It rides this clock too, and not because it flickers on
   * its own — it is a fixed-count arc-length sampling of the route ahead of
   * the car, so its near end is pinned to the bumper. Left on arrival time
   * while the ego moved on playback time, it would shimmer against a car that
   * had just been made smooth.
   */
  plan: Vec2[];
  /**
   * The frames the clock sits between, and how far from `prev` to `next` it
   * is. At either end of the history `prev === next` and `u` is 0. Anything
   * drawn off a frame (traffic, detections, signals, lamps) reads `next`, and
   * anything that moves interpolates from `prev` with `poseBetween`.
   */
  prev: StateUpdate;
  next: StateUpdate;
  u: number;
}

/**
 * The least the clock sits behind the newest frame, as a multiple of the
 * measured delivery interval. Needs to exceed 1 so an ordinary skipped frame
 * still has a frame on both sides of the clock to interpolate between.
 */
const BUFFER_FRAMES = 1.5;

/**
 * The buffer also has to outlast the longest wait between new frames, or the
 * clock runs past the newest one, the car stops, and the late frame then
 * yanks it forward: the back-and-forth itch. 1.5 frames is not enough on the
 * real backend: on Nob Hill the sim runs ~2% slower than real time, so the
 * push loop re-sends a stale frame every ~0.75 s, and with ordinary socket
 * jitter on top the wait reaches 50-65 ms (measured). So the longest recent
 * wait is tracked as a peak that fades by this fraction each second, and the
 * buffer covers it plus a frame.
 */
const GAP_DECAY = 0.9;
const MIN_BUFFER_S = 1 / 120;
const MAX_BUFFER_S = 0.12;

/**
 * Frames of history kept. Has to cover the buffer with room to spare — at the
 * 1.5-frame buffer above, four is already generous, and eight costs nothing.
 */
const HISTORY = 8;

/** Weight given to each new inter-frame gap when estimating the interval. */
const INTERVAL_EMA = 0.1;
/** Assumed stream rate until enough frames have arrived to measure one. */
const INITIAL_INTERVAL_S = 1 / 60;

/**
 * Fraction of the clock's phase error left after one second. The clock runs
 * at real time and this pulls it back onto the stream, so it is a phase-locked
 * loop rather than a follower: a one-tick correction is spread over ~430 ms,
 * far below the threshold where a speed change is visible. Its target jumps
 * a frame at a time and sags through every late frame, so a stiffer loop
 * reads that jitter as phase error: at 0.02 it slowed the car ~12% through
 * each 50 ms wait on the Nob Hill capture. Much softer and it trails the
 * sim's own drift from real time far enough to overrun the buffer.
 */
const CLOCK_SMOOTHING = 0.1;

/**
 * A sim-time discontinuity larger than this is a scenario load, a reset or a
 * long stall — not jitter. Sliding the car across it would be wrong, so the
 * clock jumps instead.
 */
const RESYNC_S = 0.5;

/**
 * Blend two plan polylines vertex by vertex. Both are the same fixed number
 * of points sampled at the same fixed arc-length step, differing only in
 * where along the route the sampling starts, so matching indices are the same
 * point on the plan and lerping them is exactly interpolating that start
 * offset. A length mismatch means the route itself changed underneath — the
 * one case where the vertices are not comparable, so the newer plan is taken
 * whole.
 */
function blendPlan(a: Vec2[], b: Vec2[], u: number, out: Vec2[]): Vec2[] {
  if (a.length !== b.length) return b;
  out.length = a.length;
  for (let i = 0; i < a.length; i++) {
    const v = (out[i] ??= [0, 0]);
    v[0] = lerp(a[i][0], b[i][0], u);
    v[1] = lerp(a[i][1], b[i][1], u);
  }
  return out;
}

/** Short way around: a car crossing due west must not sweep back through zero on the way from +pi to -pi. */
function lerpPose(a: Pose, b: Pose, u: number, out: Pose): Pose {
  out.x = lerp(a.x, b.x, u);
  out.y = lerp(a.y, b.y, u);
  out.heading = a.heading + angleDelta(b.heading, a.heading) * u;
  return out;
}

/**
 * The pose of `cur` (entry `i` of the `next` frame's list) at `u` of the way
 * from the `prev` frame. Lists are usually in the same order frame to frame,
 * so the same index is tried first. An id missing from `prev` has just
 * arrived and snaps to where it is.
 */
export function poseBetween(
  prevList: readonly { id: string; pose: Pose }[],
  cur: { id: string; pose: Pose },
  i: number,
  u: number,
  out: Pose,
): Pose {
  let p: { id: string; pose: Pose } | undefined = prevList[i];
  if (p?.id !== cur.id) {
    p = undefined;
    // ponytail: linear scan per reordered entry, O(n^2) if a whole list
    // reshuffles; build an id->index Map per frame if agent counts reach the hundreds.
    for (const q of prevList) {
      if (q.id === cur.id) {
        p = q;
        break;
      }
    }
  }
  return lerpPose(p ? p.pose : cur.pose, cur.pose, u, out);
}

export class RenderTimeline {
  /** Ascending by `t`, newest last, at most `HISTORY` long. */
  private frames: StateUpdate[] = [];
  /**
   * Returned by every `sample()`, overwritten by the next: read it, don't
   * keep it. One per display frame was the allocation this replaces.
   */
  private readonly out = {
    pose: { x: 0, y: 0, heading: 0 },
    plan: [] as Vec2[],
  } as RenderSample;
  private readonly planBuf: Vec2[] = [];
  private clock = 0;
  private locked = false;
  private interval = INITIAL_INTERVAL_S;
  /** Real seconds since the last new frame. */
  private sinceFrame = 0;
  /** The longest recent wait between new frames, fading (`GAP_DECAY`). */
  private gapPeak = 0;
  private paused = false;

  /** Sim seconds the rendered pose trails the newest frame by. */
  get bufferSeconds(): number {
    const b = Math.max(this.interval * BUFFER_FRAMES, this.gapPeak + this.interval);
    return clamp(b, MIN_BUFFER_S, MAX_BUFFER_S);
  }

  /**
   * Take a delivered frame. Duplicates and out-of-order frames — both of
   * which the latest-wins wire protocol legitimately produces — are dropped,
   * so a stalled stream holds its pose instead of jittering on re-sends. A
   * backwards jump big enough to be a reset, rather than a re-send, restarts
   * the history.
   */
  push(frame: StateUpdate): void {
    // Read before the duplicate check: a paused server re-sends one frame,
    // so the first frame that says so may well be a duplicate.
    this.paused = !!frame.paused;
    // Only `t` is read here: tests push partial frames, so anything else
    // (agents, detections) is read when sampled, never on arrival.
    const next = frame;
    const latest = this.frames[this.frames.length - 1];
    if (latest) {
      const dt = next.t - latest.t;
      if (dt <= 0) {
        if (dt > -RESYNC_S) return; // duplicate or stale re-send
        this.frames.length = 0; // sim time restarted: nothing to blend from
        this.locked = false;
      } else if (dt < RESYNC_S) {
        this.interval = lerp(this.interval, dt, INTERVAL_EMA);
        this.gapPeak = Math.max(this.gapPeak, this.sinceFrame);
      } else {
        this.frames.length = 0; // long gap: the two sides are unrelated
        this.locked = false;
      }
    }
    this.frames.push(next);
    if (this.frames.length > HISTORY) this.frames.shift();
    this.sinceFrame = 0;
  }

  /** Advance the playback clock by one display frame's worth of real time. */
  advance(dt: number): void {
    const latest = this.frames[this.frames.length - 1];
    if (!latest) return;
    this.sinceFrame += dt;
    this.gapPeak *= Math.pow(GAP_DECAY, dt);

    // Paused, the server re-sends one frame with no future to interpolate
    // toward, so settle on it: otherwise the car would sit a buffer's worth
    // behind the pose the telemetry panels read off that same frame. The
    // flag, not a guess from silence -- a silence long enough to guess from
    // is also what an ordinary late frame looks like.
    const target = latest.t - (this.paused ? 0 : this.bufferSeconds);

    if (!this.locked || Math.abs(this.clock - target) > RESYNC_S) {
      this.clock = target;
      this.locked = true;
      return;
    }
    this.clock = damp(this.clock + dt, target, CLOCK_SMOOTHING, dt);
  }

  /** The scene as it should be drawn right now, or `null` before any frame. */
  sample(): RenderSample | null {
    return this.sampleAt(this.clock);
  }

  /**
   * Sample at an explicit sim time, clamped to the history at both ends — so
   * the ego never extrapolates past the newest frame the simulator has
   * actually produced.
   */
  sampleAt(t: number): RenderSample | null {
    const { frames } = this;
    if (frames.length === 0) return null;
    if (frames.length === 1 || t <= frames[0].t) return this.fill(frames[0], frames[0], 0);
    const last = frames[frames.length - 1];
    if (t >= last.t) return this.fill(last, last, 0);

    for (let i = frames.length - 2; i >= 0; i--) {
      const a = frames[i];
      if (t < a.t) continue;
      const b = frames[i + 1];
      return this.fill(a, b, clamp((t - a.t) / (b.t - a.t), 0, 1));
    }
    return this.fill(frames[0], frames[0], 0);
  }

  private fill(a: StateUpdate, b: StateUpdate, u: number): RenderSample {
    const s = this.out;
    lerpPose(a.ego.pose, b.ego.pose, u, s.pose);
    s.speed_mps = lerp(a.ego.speed_mps, b.ego.speed_mps, u);
    s.steering_angle = lerp(a.ego.steering_angle, b.ego.steering_angle, u);
    s.accel_mps2 = lerp(a.ego.accel_mps2, b.ego.accel_mps2, u);
    s.plan = a === b ? b.plan.polyline : blendPlan(a.plan.polyline, b.plan.polyline, u, this.planBuf);
    s.prev = a;
    s.next = b;
    s.u = u;
    return s;
  }

  /** Drop all history — a new scene has nothing to interpolate from. */
  reset(): void {
    this.frames.length = 0;
    this.locked = false;
    this.interval = INITIAL_INTERVAL_S;
    this.sinceFrame = 0;
    this.gapPeak = 0;
    this.paused = false;
  }
}
