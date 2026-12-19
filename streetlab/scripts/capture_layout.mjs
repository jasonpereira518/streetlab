// Layout screenshots at the window sizes the layout pass targets, in mock mode
// (no backend needed). Not part of the test suite. Run from streetlab/ after
// `npm run build`:
//
//   node scripts/capture_layout.mjs <out-dir>
//
// Writes layout-<w>x<h>.png per size and prints whether the shell overflows
// sideways (`.app` scrollWidth wider than the window).
import { chromium } from '@playwright/test';
import { spawn } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';

const OUT = resolve(process.argv[2] ?? 'layout-shots');
mkdirSync(OUT, { recursive: true });
const SIZES = [
  [768, 1024],
  [1024, 768],
  [1180, 760], // the Tauri minimum window
  [1440, 900], // the Tauri default window
  [1920, 1080],
];
const PORT = 4175;

const preview = spawn('npx', ['vite', 'preview', '--port', String(PORT), '--strictPort'], {
  stdio: ['ignore', 'pipe', 'inherit'],
  detached: true,
});
await new Promise((ok) => preview.stdout.on('data', (b) => String(b).includes('Local:') && ok()));
process.on('exit', () => process.kill(-preview.pid, 'SIGKILL'));

const browser = await chromium.launch({
  channel: 'chrome',
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=default'],
});
for (const [width, height] of SIZES) {
  const page = await browser.newPage({ viewport: { width, height } });
  await page.goto(`http://localhost:${PORT}/?mock=1`);
  await page.locator('.viewport-stats').waitFor({ timeout: 30_000 });
  await page.waitForTimeout(3000); // the mock car up to speed, the widgets drawn
  const scrollWidth = await page.evaluate(() => document.querySelector('.app').scrollWidth);
  const file = resolve(OUT, `layout-${width}x${height}.png`);
  await page.screenshot({ path: file });
  console.log(`${width}x${height}: .app scrollWidth ${scrollWidth}${scrollWidth > width ? ` OVERFLOWS by ${scrollWidth - width}` : ''}  ${file}`);
  await page.close();
}
await browser.close();
process.exit(0);
