import type { KeyboardEvent } from 'react';

const ITEMS = '[role="tab"], [role="menuitem"], [role="menuitemradio"]';

/**
 * Arrow keys (and Home/End) move focus between the tabs of a tablist or the
 * items of a menu, wrapping at the ends: the WAI-ARIA pattern for both. Put it
 * on the container's `onKeyDown`. `activate` also selects what it lands on,
 * for tabs, where switching is cheap.
 */
export function arrowNav(
  e: KeyboardEvent<HTMLElement>,
  orientation: 'horizontal' | 'vertical',
  activate = false,
): void {
  const [prev, next] = orientation === 'horizontal' ? ['ArrowLeft', 'ArrowRight'] : ['ArrowUp', 'ArrowDown'];
  if (e.key !== prev && e.key !== next && e.key !== 'Home' && e.key !== 'End') return;
  const items = Array.from(e.currentTarget.querySelectorAll<HTMLElement>(ITEMS)).filter(
    (el) => !el.hasAttribute('disabled') && el.getAttribute('aria-disabled') !== 'true',
  );
  if (!items.length) return;
  e.preventDefault();
  const at = items.indexOf(document.activeElement as HTMLElement);
  const to =
    e.key === 'Home' ? 0 : e.key === 'End' ? items.length - 1 : (at + (e.key === next ? 1 : -1) + items.length) % items.length;
  items[to].focus();
  if (activate) items[to].click();
}
