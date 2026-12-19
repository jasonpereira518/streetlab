// Frame-time capture for the renderer, on the real Nob Hill scene. Not part of
// the test suite; results are written up in docs/measurements/. Run from
// streetlab/ after a production build:
//
//   npm run build
//   node scripts/capture_frametimes.mjs [--dpr 1,2] [--runs 3] [--out f.json]
//                                       [--uncapped] [--headed] [--scale 0.1]
//                                       [--profile weak] [--gpu-time] [--ml]
//                                       [--quality auto|high|medium|low]
//   node scripts/capture_frametimes.mjs --equiv DIR [--ml]   # fixed-pose PNGs + detector hashes
//   node scripts/capture_frametimes.mjs --compare A,B [--noise A2,B2] [--tol 1]
//
// `--profile weak` stands in for an integrated-GPU laptop on this machine:
// 2560x1440 at DPR 2 with the CPU throttled 4x (CDP). `--gpu-time` loads the
// app with `?gputime=1` and adds per-frame GPU ms (timestamp queries) and loop
// CPU ms. `--ml` starts the backend with `--perception ml`, so the detector
// capture path (offscreen render, readback, JPEG) is in the numbers.
//
// `--equiv DIR` pauses the sim, resets it and steps a fixed number of frames,
// then writes the canvas at three poses (chase, cockpit, night) as PNGs plus
// the SHA-256 of the detector JPEG (needs --ml) to DIR/equiv.json.
// `--compare A,B` diffs two such directories: max channel difference and
// differing-pixel count per pose, and whether the detector bytes match.
// Exits 1 when a pose exceeds --tol or a detector hash differs.
//
// It starts its own backend (`streetlab serve --source osm`: the bundled Nob
// Hill extract, offline) and `vite preview`, then drives one Playwright page
// per run through four segments -- chase, cockpit, night, a scenario switch --
// recording requestAnimationFrame intervals and long tasks in the page. Both
// children die with this process: the backend's stdin is a pipe this script
// never closes, and server/cli.py exits the moment its stdin hits EOF.
//
// Wall-clock numbers only mean something on a quiet machine, so `uptime` is
// recorded before and after. `--uncapped` drops vsync and the frame-rate cap
// to expose headroom; `--scale 0.1` shortens every segment for a smoke run.
import { chromium } from '@playwright/test';
import { execSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { dirname, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const HERE = dirname(fileURLToPath(import.meta.url));
const FRONTEND = resolve(HERE, '..');
const BACKEND = resolve(FRONTEND, '../streetlab-backend');

const { values: opt } = parseArgs({
  options: {
    dpr: { type: 'string', default: '1,2' },
    runs: { type: 'string', default: '3' },
    out: { type: 'string' },
    uncapped: { type: 'boolean', default: false },
    headed: { type: 'boolean', default: false },
    scale: { type: 'string', default: '1' },
    port: { type: 'string', default: '4173' },
    // Installed Google Chrome by default: what a visitor runs, and it needs no
    // Playwright browser download. `--channel chromium` uses the bundled build.
    channel: { type: 'string', default: 'chrome' },
    profile: { type: 'string', default: 'default' },
    'gpu-time': { type: 'boolean', default: false },
    ml: { type: 'boolean', default: false },
    equiv: { type: 'string' },
    compare: { type: 'string' },
    tol: { type: 'string', default: '1' },
    noise: { type: 'string' },
    quality: { type: 'string' },
  },
});
const WEAK = opt.profile === 'weak';
if (!['default', 'weak'].includes(opt.profile)) throw new Error(`unknown --profile ${opt.profile}`);

if (opt.compare) {
  const [a, b] = opt.compare.split(',');
  // `--noise A2,B2`: a second capture of each build. Pixels that move between
  // two runs of the same build (wall-clock shader animation, the cockpit
  // screen) say nothing about the change, so they are left out of the diff.
  const noise = opt.noise ? opt.noise.split(',') : [];
  const ja = JSON.parse(readFileSync(resolve(a, 'equiv.json'), 'utf8'));
  const jb = JSON.parse(readFileSync(resolve(b, 'equiv.json'), 'utf8'));
  const tol = Number(opt.tol);
  const read = (dir, pose) => PNG.sync.read(readFileSync(resolve(dir, `${pose}.png`)));
  const px = (x, y, i) => Math.max(Math.abs(x[i] - y[i]), Math.abs(x[i + 1] - y[i + 1]), Math.abs(x[i + 2] - y[i + 2]));
  let fail = false;
  for (const pose of Object.keys(ja.poses)) {
    const pa_ = read(a, pose);
    const pa = pa_.data;
    const pb = read(b, pose).data;
    if (pa.length !== pb.length) throw new Error(`${pose}: size differs`);
    const runs = noise.length ? [[pa, read(noise[0], pose).data], [pb, read(noise[1], pose).data]] : [];
    let max = 0;
    let differing = 0;
    let masked = 0;
    for (let i = 0; i < pa.length; i += 4) {
      if (runs.some(([x, y]) => px(x, y, i) > tol)) {
        masked++;
        continue;
      }
      const m = px(pa, pb, i);
      if (m) differing++;
      max = Math.max(max, m);
    }
    const da = ja.poses[pose].detector;
    const db = jb.poses[pose]?.detector;
    const detector = da == null && db == null ? 'n/a' : da === db ? 'same' : 'DIFFERENT';
    const bad = max > tol || detector === 'DIFFERENT';
    fail ||= bad;
    const pct = (n) => ((100 * n) / (pa_.width * pa_.height)).toFixed(3);
    console.log(
      `${pose.padEnd(8)} max diff ${max}/255  differing ${differing} px (${pct(differing)}%)` +
        `${noise.length ? `  noise-masked ${pct(masked)}%` : ''}  detector ${detector}${bad ? '  FAIL' : ''}`,
    );
  }
  process.exit(fail ? 1 : 0);
}
const scale = Number(opt.scale);
const ms = (s) => Math.round(s * 1000 * scale);

const LAUNCH_ARGS = ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=default'];
if (opt.uncapped) LAUNCH_ARGS.push('--disable-gpu-vsync', '--disable-frame-rate-limit');

/** Installed before any app script: rAF intervals and long tasks, gated by `rec`. */
function recorder() {
  const ft = (window.__ft = { rec: false, deltas: [], longtasks: [] });
  let last = 0;
  const tick = (t) => {
    if (ft.rec && last) ft.deltas.push(t - last);
    last = t;
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  try {
    new PerformanceObserver((list) => {
      if (ft.rec) for (const e of list.getEntries()) ft.longtasks.push(e.duration);
    }).observe({ type: 'longtask' });
  } catch {
    /* longtask unsupported: the field stays empty */
  }
}

function summarise(deltas, longtasks, windowMs) {
  const d = [...deltas].sort((a, b) => a - b);
  const pct = (p) => (d.length ? d[Math.min(d.length - 1, Math.floor(p * d.length))] : null);
  const r1 = (x) => (x == null ? null : Math.round(x * 10) / 10);
  return {
    frames: d.length,
    fps: r1(d.length / (windowMs / 1000)),
    p50: r1(pct(0.5)),
    p95: r1(pct(0.95)),
    p99: r1(pct(0.99)),
    max: r1(d.at(-1) ?? null),
    over25: d.filter((x) => x > 25).length,
    over50: d.filter((x) => x > 50).length,
    longTasks: longtasks.length,
    longTaskMs: r1(longtasks.reduce((a, b) => a + b, 0)),
    longTaskMax: r1(longtasks.length ? Math.max(...longtasks) : 0),
  };
}

/** p50/p95/max of a sample, rounded to 0.01 ms; null when empty. */
function spread(xs) {
  if (!xs?.length) return null;
  const d = [...xs].sort((a, b) => a - b);
  const r2 = (x) => Math.round(x * 100) / 100;
  return { n: d.length, p50: r2(d[Math.floor(0.5 * d.length)]), p95: r2(d[Math.floor(0.95 * d.length)]), max: r2(d.at(-1)) };
}

async function record(page, windowMs, during) {
  await page.evaluate(() => {
    Object.assign(window.__ft, { deltas: [], longtasks: [], rec: true });
    if (window.__frameProbe) Object.assign(window.__frameProbe, { cpu: [], gpu: [] });
  });
  if (during) await during();
  await page.waitForTimeout(windowMs);
  const r = await page.evaluate(() => {
    window.__ft.rec = false;
    return { deltas: window.__ft.deltas, longtasks: window.__ft.longtasks, probe: window.__frameProbe ?? null };
  });
  const chip = (await page.locator('.viewport-stats').textContent()) ?? '';
  return {
    ...summarise(r.deltas, r.longtasks, windowMs),
    draws: Number(chip.match(/(\d+)\s*draws/)?.[1] ?? NaN),
    // The chip names the quality tier only when it is below high.
    tier: chip.match(/\b(medium|low)\b/)?.[1] ?? 'high',
    ...(r.probe ? { cpuMs: spread(r.probe.cpu), gpuMs: spread(r.probe.gpu) } : {}),
  };
}

/** Spawn a child in its own process group and resolve once `ready` matches a stdout line. */
function start(cmd, args, cwd, ready, label) {
  return new Promise((resolveStart, reject) => {
    const proc = spawn(cmd, args, { cwd, stdio: ['pipe', 'pipe', 'pipe'], detached: true });
    proc.stderr.resume();
    const rl = createInterface({ input: proc.stdout });
    const timer = setTimeout(() => reject(new Error(`${label} not ready within 60 s`)), 60_000);
    rl.on('line', (line) => {
      const m = line.match(ready);
      if (!m) return;
      clearTimeout(timer);
      resolveStart({ proc, match: m });
    });
    proc.on('exit', (code) => reject(new Error(`${label} exited early (${code})`)));
  });
}

const children = [];
function stopAll() {
  for (const p of children) {
    try {
      process.kill(-p.pid, 'SIGKILL');
    } catch {
      /* already gone */
    }
  }
}
process.on('exit', stopAll);
process.on('SIGINT', () => process.exit(130));

const uptime = () => execSync('uptime').toString().trim();
const result = {
  commit: execSync('git rev-parse --short HEAD').toString().trim(),
  date: new Date().toISOString(),
  uptime: { start: uptime(), end: null },
  options: { ...opt, launchArgs: LAUNCH_ARGS },
  runs: [],
};
console.log(`commit ${result.commit}; ${result.uptime.start}`);

const backendArgs = ['run', 'streetlab', 'serve', '--port', '0', '--source', 'osm', ...(opt.ml ? ['--perception', 'ml'] : [])];
const backend = await start('uv', backendArgs, BACKEND, /^STREETLAB_READY (.*)$/, 'backend');
children.push(backend.proc);
const ws = JSON.parse(backend.match[1]).ws;
const preview = await start('npx', ['vite', 'preview', '--port', opt.port, '--strictPort'], FRONTEND, /Local:/, 'vite preview');
children.push(preview.proc);
const url =
  `http://localhost:${opt.port}/?backend=${encodeURIComponent(ws)}` +
  (opt['gpu-time'] ? '&gputime=1' : '') +
  // --equiv pins high unless asked; timing runs get the app's own auto.
  ((opt.quality ?? (opt.equiv && 'high')) ? `&quality=${opt.quality ?? 'high'}` : '');

const browser = await chromium.launch({ channel: opt.channel, headless: !opt.headed, args: LAUNCH_ARGS });

if (opt.equiv) {
  await captureEquiv(browser, opt.equiv);
  await browser.close();
  process.exit(0);
}

const viewport = WEAK ? { width: 2560, height: 1440 } : { width: 1440, height: 900 };
for (const dpr of WEAK ? [2] : opt.dpr.split(',').map(Number)) {
  for (let run = 1; run <= Number(opt.runs); run++) {
    const context = await browser.newContext({ viewport, deviceScaleFactor: dpr });
    await context.addInitScript(recorder);
    const page = await context.newPage();
    page.on('pageerror', (e) => console.warn('  pageerror:', e.message));
    if (WEAK) await (await context.newCDPSession(page)).send('Emulation.setCPUThrottlingRate', { rate: 4 });
    await page.goto(url);
    await page.locator('.viewport-stats').waitFor({ timeout: 30_000 });
    await page.waitForTimeout(ms(8)); // shader compile, and the car up to speed

    const camera = async (name) => {
      await page.getByTitle('Camera view').click();
      await page.getByRole('menuitemradio', { name }).click();
      await page.waitForTimeout(ms(2));
    };
    const lighting = page.locator('select:has(option[value="night"])');
    // Reloading the active scenario: the OSM source has one saved scenario and
    // every preset falls back to it, so this is the one rebuild every source has.
    const reload = page.locator('.scenario.is-active .play-btn');
    const home = await reload.getAttribute('aria-label');
    const chip = (await page.locator('.viewport-stats').textContent()) ?? '';
    const entry = {
      dpr,
      run,
      profile: opt.profile,
      backend: chip.match(/WebGPU|WebGL2/)?.[0] ?? chip,
      adapter: await page.evaluate(async () => {
        const a = await navigator.gpu?.requestAdapter?.();
        return a?.info ? `${a.info.vendor} ${a.info.architecture} ${a.info.description}`.trim() : null;
      }),
      scenario: home,
      segments: {},
    };
    console.log(`dpr ${dpr} run ${run}: ${entry.backend} ${entry.adapter ?? ''} on "${home}"`);

    entry.segments.chase = await record(page, ms(60));
    await camera('Cockpit');
    entry.segments.cockpit = await record(page, ms(30));
    await camera('Chase');
    await lighting.selectOption('night');
    await page.waitForTimeout(ms(2));
    entry.segments.night = await record(page, ms(30));
    await lighting.selectOption('midday');
    await page.waitForTimeout(ms(2));
    entry.segments.switch = await record(page, ms(15), () => reload.click());
    for (const [name, s] of Object.entries(entry.segments)) {
      console.log(
        `  ${name.padEnd(8)} fps ${s.fps}  p50 ${s.p50}  p95 ${s.p95}  p99 ${s.p99}  max ${s.max}  ` +
          `>25ms ${s.over25}  >50ms ${s.over50}  longtasks ${s.longTasks} (${s.longTaskMs} ms, max ${s.longTaskMax})  draws ${s.draws}  tier ${s.tier}` +
          (s.gpuMs ? `  gpu p50 ${s.gpuMs.p50} p95 ${s.gpuMs.p95}  cpu p50 ${s.cpuMs?.p50} p95 ${s.cpuMs?.p95}` : ''),
      );
    }
    result.runs.push(entry);
    await context.close();
  }
}
await browser.close();
result.uptime.end = uptime();
console.log(result.uptime.end);
if (opt.out) writeFileSync(opt.out, JSON.stringify(result, null, 2) + '\n');
process.exit(0); // the children's open pipes would otherwise keep node alive

/**
 * Fixed-pose captures for before/after equivalence. The sim is paused, reset
 * and stepped a fixed number of frames through an intercepted socket, so both
 * builds see the same state; then the view settles before each screenshot.
 */
async function captureEquiv(browser, dir) {
  mkdirSync(dir, { recursive: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const page = await context.newPage();
  page.on('pageerror', (e) => console.warn('  pageerror:', e.message));
  let toServer = null;
  let lastJpeg = null;
  await page.routeWebSocket(/^wss?:\/\/(127\.0\.0\.1|localhost):\d+/, (sock) => {
    const server = sock.connectToServer();
    toServer = (m) => server.send(JSON.stringify(m));
    sock.onMessage((m) => {
      if (typeof m === 'string' && m.includes('"camera_frame"')) lastJpeg = JSON.parse(m).data;
      server.send(m);
    });
    server.onMessage((m) => sock.send(m));
  });
  await page.goto(url);
  await page.locator('.viewport-stats').waitFor({ timeout: 30_000 });
  await page.waitForTimeout(4000);
  // The plan ribbon's flow pattern runs on wall time (TSL `time`), so it never
  // lands on the same pixels twice: off for the comparison.
  await page.getByRole('tab', { name: 'Layers' }).click();
  await page.getByText('Plan path', { exact: true }).click();
  await page.getByRole('tab', { name: 'Parameters' }).click(); // time of day lives here
  let id = 0;
  const cmd = (c) => toServer({ id: `equiv-${id++}`, ...c });
  cmd({ cmd: 'set_paused', paused: true });
  cmd({ cmd: 'reset' });
  cmd({ cmd: 'step', frames: 300 });
  const camera = async (name) => {
    await page.getByTitle('Camera view').click();
    await page.getByRole('menuitemradio', { name }).click();
  };
  const settle = async () => {
    await page.waitForTimeout(6000);
    lastJpeg = null;
    await page.waitForTimeout(opt.ml ? 1500 : 0);
  };
  const poses = {};
  const shoot = async (pose) => {
    await settle();
    // With --gpu-time: GPU ms over the last ~2 s, the sim paused and the view still.
    const gpu = await page.evaluate(() => window.__frameProbe?.gpu.slice(-120) ?? null);
    writeFileSync(resolve(dir, `${pose}.png`), await page.locator('canvas.viewport-canvas').screenshot({ type: 'png' }));
    poses[pose] = {
      detector: lastJpeg ? createHash('sha256').update(lastJpeg).digest('hex') : null,
      ...(gpu?.length ? { gpuMs: spread(gpu) } : {}),
    };
    const g = poses[pose].gpuMs;
    console.log(`  ${pose}: detector ${poses[pose].detector ?? 'none'}${g ? `  gpu p50 ${g.p50} p95 ${g.p95}` : ''}`);
  };
  await shoot('chase');
  await camera('Cockpit');
  await shoot('cockpit');
  await camera('Chase');
  await page.locator('select:has(option[value="night"])').selectOption('night');
  await shoot('night');
  const chip = (await page.locator('.viewport-stats').textContent()) ?? '';
  writeFileSync(resolve(dir, 'equiv.json'), JSON.stringify({ commit: result.commit, chip, poses }, null, 2) + '\n');
  await context.close();
}
