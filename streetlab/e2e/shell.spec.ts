import { expect, test, type Page } from '@playwright/test';

/**
 * The shell's spacing contract, asserted against real layout rather than the
 * stylesheet: every surface sits one gutter from its neighbour, and every run
 * of content inside a chrome surface shares one left inset. jsdom cannot see
 * any of this — the unit tests can only prove a collapsed panel unmounted, not
 * that the viewport actually claimed its track.
 */

/**
 * Read the shell's own spacing tokens rather than hard-coding them: they are
 * responsive, and the point of these tests is that everything agrees with the
 * scale at whatever width the run happens to use — not that the scale is any
 * particular number.
 */
async function scale(page: Page) {
  return page.evaluate(() => {
    const s = getComputedStyle(document.documentElement);
    return {
      gutter: parseFloat(s.getPropertyValue('--gutter')),
      pad: parseFloat(s.getPropertyValue('--pad-panel')),
    };
  });
}

const box = (page: Page, selector: string) =>
  page.locator(selector).first().boundingBox();

/** Left inset of an element measured from its containing surface. */
async function inset(page: Page, surface: string, child: string) {
  const s = await box(page, surface);
  const c = await box(page, child);
  if (!s || !c) throw new Error(`missing ${surface} or ${child}`);
  return Math.round(c.x - s.x);
}

test.beforeEach(async ({ page }) => {
  page.on('pageerror', (err) => {
    throw new Error(`uncaught page error: ${err.message}`);
  });
  await page.goto('/?mock=1');
  await expect(page.locator('.viewport')).toBeVisible();
});

test('every surface sits one gutter from the viewport', async ({ page }) => {
  const { gutter: GUTTER } = await scale(page);
  const vp = (await box(page, '.viewport'))!;
  const sidebar = (await box(page, '.sidebar'))!;
  const panel = (await box(page, '.panel'))!;
  const toolbar = (await box(page, '.toolbar'))!;
  const card = (await box(page, '.tcard'))!;

  expect(Math.round(vp.x - (sidebar.x + sidebar.width))).toBe(GUTTER);
  expect(Math.round(panel.x - (vp.x + vp.width))).toBe(GUTTER);
  expect(Math.round(vp.y - (toolbar.y + toolbar.height))).toBe(GUTTER);
  expect(Math.round(card.y - (vp.y + vp.height))).toBe(GUTTER);

  // The telemetry strip spans the window, so its own gutters are to the edges.
  const size = page.viewportSize()!;
  const last = (await page.locator('.tcard').last().boundingBox())!;
  expect(Math.round(card.x)).toBe(GUTTER);
  expect(Math.round(size.width - (last.x + last.width))).toBe(GUTTER);
  expect(Math.round(size.height - (card.y + card.height))).toBe(GUTTER);
});

test('content in each chrome surface shares one left inset', async ({ page }) => {
  const { pad: PAD } = await scale(page);
  for (const child of [
    '.sidebar-title',
    '.location-search input',
    '.scenario',
  ]) {
    expect(await inset(page, '.sidebar', child), child).toBe(PAD);
  }

  // The inspector's own 1px left border offsets its content by that pixel.
  for (const child of ['.panel-tab', '.field-title', '.ctl-label']) {
    expect(await inset(page, '.panel', child), child).toBe(PAD + 1);
  }

  const toolbar = (await box(page, '.toolbar'))!;
  const brand = (await box(page, '.brand'))!;
  const right = (await box(page, '.toolbar-group--right'))!;
  expect(Math.round(brand.x - toolbar.x)).toBe(PAD);
  expect(Math.round(toolbar.x + toolbar.width - (right.x + right.width))).toBe(PAD);
});

test("no inspector control escapes the panel's text column", async ({ page }) => {
  const { pad: PAD } = await scale(page);
  const panel = (await box(page, '.panel'))!;
  const strays = await page.evaluate(
    ({ pad }) => {
      const p = document.querySelector('.panel')!.getBoundingClientRect();
      return [...document.querySelectorAll('.panel-body *')]
        .filter((e) => {
          const r = e.getBoundingClientRect();
          return (
            r.width > 0 &&
            (r.x < p.x + pad + 0.5 || r.right > p.right - pad + 0.5)
          );
        })
        .map((e) => e.className || e.tagName);
    },
    { pad: PAD },
  );
  expect(strays, `panel at ${panel.x}`).toEqual([]);
});

const PANELS = [
  { id: 'scenarios', surface: '.sidebar', axis: 'width' },
  { id: 'inspector', surface: '.panel', axis: 'width' },
  { id: 'telemetry', surface: '.telemetry', axis: 'height' },
] as const;

for (const { id, surface, axis } of PANELS) {
  test(`collapsing ${id} hands its space to the viewport`, async ({ page }) => {
    const before = (await box(page, '.viewport'))!;
    const folded = (await box(page, surface))!;

    await page.getByTestId(`toggle-${id}`).click();
    await expect(page.locator(surface)).toHaveCount(0);

    // The regression this exists for: the viewport must take the vacated
    // track, not slide into the collapsed one and end up zero-sized.
    const after = (await box(page, '.viewport'))!;
    expect(Math.round(after[axis])).toBe(Math.round(before[axis] + folded[axis]));
    expect(after.width).toBeGreaterThan(0);
    expect(after.height).toBeGreaterThan(0);

    // The handle outlives its panel and is the way back.
    await page.getByTestId(`toggle-${id}`).click();
    await expect(page.locator(surface)).toHaveCount(1);
    const restored = (await box(page, '.viewport'))!;
    expect(Math.round(restored[axis])).toBe(Math.round(before[axis]));
  });
}

test('all three collapsed leaves a full-bleed viewport and three live handles', async ({
  page,
}) => {
  const { gutter: GUTTER } = await scale(page);
  for (const { id } of PANELS) await page.getByTestId(`toggle-${id}`).click();

  const size = page.viewportSize()!;
  const vp = (await box(page, '.viewport'))!;
  const toolbar = (await box(page, '.toolbar'))!;
  expect(Math.round(vp.x)).toBe(GUTTER);
  expect(Math.round(size.width - (vp.x + vp.width))).toBe(GUTTER);
  expect(Math.round(size.height - (vp.y + vp.height))).toBe(GUTTER);
  expect(Math.round(vp.y - toolbar.height)).toBe(GUTTER);

  // Every handle stays on screen, or a folded surface would be unrecoverable.
  for (const { id } of PANELS) {
    const h = (await box(page, `[data-testid="toggle-${id}"]`))!;
    expect(h.x).toBeGreaterThanOrEqual(0);
    expect(h.y).toBeGreaterThanOrEqual(0);
    expect(h.x + h.width).toBeLessThanOrEqual(size.width);
    expect(h.y + h.height).toBeLessThanOrEqual(size.height);
  }
});

// `body { overflow: hidden }` hides a row that spills, so ask the shell itself.
// Cruise mounts the set-speed cluster, the widest the toolbar gets.
for (const width of [768, 1024, 1180, 1280, 1440, 1920]) {
  test(`no horizontal overflow at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    const spill = () =>
      page.evaluate(() => document.querySelector('.app')!.scrollWidth - innerWidth);
    expect(await spill(), 'FSD').toBe(0);
    await page.keyboard.press('c');
    await expect(page.getByTestId('set-speed')).toBeVisible();
    expect(await spill(), 'Cruise').toBe(0);
  });
}

test('below 1100px the side panels are drawers, one at a time', async ({ page }) => {
  const spill = () => page.evaluate(() => document.querySelector('.app')!.scrollWidth - innerWidth);
  for (const width of [768, 1024]) {
    await page.setViewportSize({ width, height: 900 });
    // Narrowing into drawer width shuts both: the road gets the whole stage.
    await expect(page.locator('.sidebar')).toHaveCount(0);
    await expect(page.locator('.panel')).toHaveCount(0);
    const stage = (await box(page, '.stage'))!;
    const main = (await box(page, '.stage-main'))!;
    expect(Math.round(main.width), `viewport fills the stage at ${width}`).toBe(Math.round(stage.width));
    expect(await spill(), `closed at ${width}`).toBe(0);

    await page.getByTestId('toggle-scenarios').click();
    await expect(page.locator('.sidebar')).toBeVisible();
    await expect(page.locator('.drawer-scrim')).toBeVisible();
    // Over the road, not beside it.
    expect(Math.round((await box(page, '.stage-main'))!.width)).toBe(Math.round(stage.width));
    expect(await spill(), `sidebar open at ${width}`).toBe(0);

    // Settings sits in the toolbar, above the scrim: opening the inspector
    // from there shuts the sidebar.
    await page.getByRole('button', { name: 'Settings' }).click();
    await expect(page.locator('.panel')).toBeVisible();
    await expect(page.locator('.sidebar')).toHaveCount(0);
    expect(await spill(), `inspector open at ${width}`).toBe(0);

    await page.locator('.drawer-scrim').click({ position: { x: 8, y: 200 } });
    await expect(page.locator('.panel')).toHaveCount(0);
    await expect(page.locator('.drawer-scrim')).toHaveCount(0);
  }
});

test('a phone gets a notice it can step past, once per tab', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.reload();
  const notice = page.getByTestId('phone-notice');
  await expect(notice).toBeVisible();
  await notice.getByRole('button', { name: 'Continue anyway' }).click();
  await expect(notice).toHaveCount(0);
  await page.reload();
  await expect(page.locator('.viewport')).toBeVisible();
  await expect(notice).toHaveCount(0);
});

test('the inspector tabs fit their strip at both panel widths', async ({ page }) => {
  const overflows = async () =>
    page.evaluate(() => {
      const strip = document.querySelector('.panel-tabs')!;
      const clipped = [...document.querySelectorAll('.panel-tab span')].filter(
        (sp) => {
          if (getComputedStyle(sp).display === 'none') return false;
          const r = document.createRange();
          r.selectNodeContents(sp);
          return r.getBoundingClientRect().width > sp.getBoundingClientRect().width + 0.5;
        },
      ).length;
      return { strip: strip.scrollWidth - strip.clientWidth, clipped };
    });

  // Above the breakpoint, four labelled tabs share the strip; below it the
  // labels give way to icons. Neither may clip — this is what shipped broken,
  // with "Events" cut off by the panel's edge.
  for (const width of [1600, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    await expect(page.locator('.panel-tab').first()).toBeVisible();
    expect(await overflows(), `at ${width}px`).toEqual({ strip: 0, clipped: 0 });
  }
});
