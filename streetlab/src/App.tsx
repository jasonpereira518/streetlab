import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { createTransportFromLocation } from './net/wsClient';
import { DRAWER_QUERY, useSimStore } from './store/simStore';
import { Renderer } from './three/Renderer';
import { AckToast } from './ui/AckToast';
import { DriveHud } from './ui/DriveHud';
import { useDriveKeys } from './input/driveKeys';
import { HelpDialog, useShortcuts } from './ui/HelpDialog';
import { LeftScenarioSidebar } from './ui/LeftScenarioSidebar';
import { PanelHandle } from './ui/PanelHandle';
import { PerfOverlay } from './ui/PerfOverlay';
import { RightPanel } from './ui/RightPanel';
import { ConnectionErrorOverlay } from './ui/ConnectionErrorOverlay';
import { StartupOverlay } from './ui/StartupOverlay';
import { TelemetryRow } from './ui/TelemetryRow';
import { TopToolbar } from './ui/TopToolbar';
import { QueueOverlay, SessionNoticeBanner, useWaitlistEffects } from './ui/Waitlist';
import { useWarningEffects } from './ui/warnings';
import { AttentionBanner } from './ui/AttentionBanner';
import { useAttentionEffects } from './ui/attention';

type BootPhase = 'starting' | 'ready' | 'error';

/** Live `matchMedia`; false where there is none (jsdom). */
function useMedia(query: string): boolean {
  return useSyncExternalStore(
    (notify) => {
      const mq = window.matchMedia?.(query);
      mq?.addEventListener('change', notify);
      return () => mq?.removeEventListener('change', notify);
    },
    () => Boolean(window.matchMedia?.(query).matches),
  );
}

const PHONE_QUERY = '(max-width: 767px)';
const PHONE_OK_KEY = 'streetlab.phoneOk';

/**
 * Below tablet width the shell cannot show the road and its controls at once,
 * so a phone gets a still and a way through anyway, remembered for the tab.
 */
function PhoneNotice() {
  const phone = useMedia(PHONE_QUERY);
  const [dismissed, setDismissed] = useState(() => {
    try {
      return sessionStorage.getItem(PHONE_OK_KEY) === '1';
    } catch {
      return false;
    }
  });
  if (!phone || dismissed) return null;
  return (
    <div className="startup-overlay" data-testid="phone-notice">
      <div className="startup-card" role="dialog" aria-modal="true" aria-labelledby="phone-notice-title">
        <img className="phone-preview" src="/phone-preview.jpg" alt="StreetLab on a laptop: the 3D road with its panels" />
        <p className="startup-title" id="phone-notice-title">Made for a bigger screen</p>
        <p className="startup-body">
          StreetLab shows a 3D drive alongside its controls and live charts. It works on a tablet or a computer; on a
          phone everything is cramped.
        </p>
        <button
          type="button"
          className="startup-secondary"
          onClick={() => {
            try {
              sessionStorage.setItem(PHONE_OK_KEY, '1');
            } catch {
              // Storage blocked: dismissed for this page load only.
            }
            setDismissed(true);
          }}
        >
          Continue anyway
        </button>
      </div>
    </div>
  );
}

export default function App() {
  const attach = useSimStore((s) => s.attach);
  const collapsed = useSimStore((s) => s.collapsed);
  useShortcuts();
  useDriveKeys();
  useWaitlistEffects();
  useWarningEffects();
  useAttentionEffects();
  const failure = useSimStore((s) => s.failure);
  const retryConnection = useSimStore((s) => s.retryConnection);
  const [boot, setBoot] = useState<BootPhase>('starting');
  const [bootError, setBootError] = useState('');
  const cleanup = useRef<(() => void) | undefined>(undefined);
  const appRef = useRef<HTMLDivElement>(null);
  const queued = useSimStore((s) => s.queue !== null);
  const closeDrawers = useSimStore((s) => s.closeDrawers);
  const drawers = useMedia(DRAWER_QUERY);
  const drawerOpen = drawers && (!collapsed.scenarios || !collapsed.inspector);
  // Narrowing into drawer width shuts both (the road first); a saved state
  // with both open keeps one, the inspector.
  const wasDrawers = useRef(drawers);
  useEffect(() => {
    const entering = drawers && !wasDrawers.current;
    wasDrawers.current = drawers;
    const c = useSimStore.getState().collapsed;
    if (entering) closeDrawers();
    else if (drawers && !c.scenarios && !c.inspector) useSimStore.getState().togglePanel('scenarios');
  }, [drawers, closeDrawers]);
  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') closeDrawers();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [drawerOpen, closeDrawers]);
  // A blocking card is up (starting, failed, waiting in line): everything
  // behind it is inert, so Tab cannot walk into controls the user can't see.
  const blocked = boot !== 'ready' || Boolean(failure) || queued;
  useEffect(() => {
    for (const el of Array.from(appRef.current?.children ?? [])) {
      if (!el.classList.contains('startup-overlay')) (el as HTMLElement).inert = blocked;
    }
  }, [blocked, collapsed]);

  // One transport for the life of the app: resolved from the page URL, the
  // Tauri sidecar handshake, or the in-process mock — see
  // createTransportFromLocation for the precedence.
  useEffect(() => {
    let cancelled = false;

    createTransportFromLocation()
      .then((transport) => {
        if (cancelled) return;
        cleanup.current = attach(transport);
        setBoot('ready');
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setBootError(err instanceof Error ? err.message : String(err));
        setBoot('error');
      });

    return () => {
      cancelled = true;
      cleanup.current?.();
    };
  }, [attach]);

  const useMock = () => {
    void import('./net/mockServer').then(({ createMockTransport }) => {
      // Stop the failing WebSocket transport first: left running it would keep
      // retrying and re-raise its error over the mock.
      cleanup.current?.();
      cleanup.current = attach(createMockTransport());
      setBoot('ready');
    });
  };

  // Collapsed panels unmount rather than shrink to zero: nothing offscreen
  // stays focusable, and the widget canvases stop drawing entirely. The
  // matching track sizes are zeroed in CSS off these same classes.
  const shell = [
    'app',
    collapsed.scenarios && 'is-scenarios-collapsed',
    collapsed.inspector && 'is-inspector-collapsed',
    collapsed.telemetry && 'is-telemetry-collapsed',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div className={shell} ref={appRef}>
      <TopToolbar />
      <div className="stage">
        {!collapsed.scenarios && <LeftScenarioSidebar />}
        {drawerOpen && <div className="drawer-scrim" onClick={closeDrawers} aria-hidden="true" />}
        <main className="stage-main">
          <Renderer />
          <DriveHud />
          <PanelHandle panel="scenarios" edge="left" />
          <PanelHandle panel="inspector" edge="right" />
          <PanelHandle panel="telemetry" edge="bottom" />
          {/* Overlays over the 3D view: anchored to it, not the window, so
              folding a panel moves them with the view. */}
          <PerfOverlay />
          <AckToast />
          <AttentionBanner />
          <HelpDialog />
          <SessionNoticeBanner />
        </main>
        {!collapsed.inspector && <RightPanel />}
      </div>
      {!collapsed.telemetry && <TelemetryRow />}
      {boot === 'ready' && !failure && <QueueOverlay onUseMock={useMock} />}
      {boot === 'ready' && failure && (
        <ConnectionErrorOverlay
          failure={failure}
          onRetry={retryConnection}
          onUseMock={useMock}
        />
      )}
      <PhoneNotice />
      {boot !== 'ready' && (
        <StartupOverlay
          phase={boot === 'error' ? 'error' : 'starting'}
          reason={bootError}
          onUseMock={useMock}
        />
      )}
    </div>
  );
}
