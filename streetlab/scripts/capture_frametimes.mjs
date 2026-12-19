// Frame-time capture for the renderer, on the real Nob Hill scene. Not part of
// the test suite; results are written up in docs/measurements/. Run from
// streetlab/ after a production build:
//
//   npm run build
//   node scripts/capture_frametimes.mjs [--dpr 1,2] [--runs 3] [--out f.json]
//                                       [--uncapped] [--headed] [--scale 0.1]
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
import { writeFileSync } from 'node:fs';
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
  },
});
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

async function record(page, windowMs, during) {
  await page.evaluate(() => {
    Object.assign(window.__ft, { deltas: [], longtasks: [], rec: true });
  });
  if (during) await during();
  await page.waitForTimeout(windowMs);
  const r = await page.evaluate(() => {
    window.__ft.rec = false;
    return { deltas: window.__ft.deltas, longtasks: window.__ft.longtasks };
  });
  const chip = (await page.locator('.viewport-stats').textContent()) ?? '';
  return { ...summarise(r.deltas, r.longtasks, windowMs), draws: Number(chip.match(/(\d+)\s*draws/)?.[1] ?? NaN) };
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

const backend = await start('uv', ['run', 'streetlab', 'serve', '--port', '0', '--source', 'osm'], BACKEND, /^STREETLAB_READY (.*)$/, 'backend');
children.push(backend.proc);
const ws = JSON.parse(backend.match[1]).ws;
const preview = await start('npx', ['vite', 'preview', '--port', opt.port, '--strictPort'], FRONTEND, /Local:/, 'vite preview');
children.push(preview.proc);
const url = `http://localhost:${opt.port}/?backend=${encodeURIComponent(ws)}`;

const browser = await chromium.launch({ channel: opt.channel, headless: !opt.headed, args: LAUNCH_ARGS });
for (const dpr of opt.dpr.split(',').map(Number)) {
  for (let run = 1; run <= Number(opt.runs); run++) {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: dpr });
    await context.addInitScript(recorder);
    const page = await context.newPage();
    page.on('pageerror', (e) => console.warn('  pageerror:', e.message));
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
          `>25ms ${s.over25}  >50ms ${s.over50}  longtasks ${s.longTasks} (${s.longTaskMs} ms, max ${s.longTaskMax})  draws ${s.draws}`,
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
