/**
 * Application chrome: identity and file actions on the left, transport control
 * centre-left, the live driving status cluster in the middle, view and settings
 * on the right. Every live number comes through `useFrameValue`, which polls the
 * frame stream at ~10 Hz and only re-renders when the displayed value changes.
 */
import { useEffect, useRef, useState } from 'react';
import type { CameraView, CruiseMode, Maneuver, PerceptionMode } from '../schema';
import { useFrameValue } from '../store/hooks';
import { arrowNav } from './arrowNav';
import { hasPipeline, useSimStore } from '../store/simStore';
import { formatClock, formatKm, formatTtc, MPH_TO_MPS, toMph } from '../units';
import {
  ActivityIcon,
  BrandMark,
  CameraIcon,
  ChevronDownIcon,
  EyeIcon,
  FocusIcon,
  HelpIcon,
  PauseIcon,
  PlayIcon,
  RefreshIcon,
  ResetIcon,
  SettingsIcon,
} from './Icons';
import { IconButton } from './controls';

const CAMERA_LABELS: Record<CameraView, string> = {
  chase: 'Chase',
  overhead: 'Overhead',
  cockpit: 'Cockpit',
  free: 'Free orbit',
};

// 'Ground truth' names the default (safe) state plainly; the ML state is
// additionally flagged experimental at the point of use — see PerceptionMenu.
export const PERCEPTION_LABELS: Record<PerceptionMode, string> = {
  'ground-truth': 'Ground truth',
  'noisy-truth': 'Noisy truth',
  ml: 'ML',
};

const CRUISE_LABELS: Record<CruiseMode, string> = {
  off: 'Manual',
  cruise: 'Cruise',
  autosteer: 'Assist',
  fsd: 'Full Self-Driving',
};

/** The segmented drive-mode switch, in ladder order, with its hotkey. */
const DRIVE_MODES: Array<{ mode: CruiseMode; label: string; key: string; hint: string }> = [
  { mode: 'off', label: 'Manual', key: '', hint: 'W/S to drive, A/D to steer' },
  { mode: 'cruise', label: 'Cruise', key: 'C', hint: 'Holds the set speed; you steer' },
  { mode: 'autosteer', label: 'Assist', key: 'L', hint: 'Holds the set speed and the lane' },
  { mode: 'fsd', label: 'FSD', key: 'F', hint: 'The planner drives' },
];

// Typed as exhaustive over `Maneuver`, not `Record<string, string>`: a wire
// maneuver with no label here would otherwise silently fall back to '—' (see
// the lookup below) instead of failing the build, which is exactly the gap
// that let `arrived` ship without a label until this was tightened.
const MANEUVER_LABELS: Record<Maneuver, string> = {
  keep_lane: 'Keeping lane',
  turn_left: 'Turning left',
  turn_right: 'Turning right',
  lane_change_left: 'Changing lane left',
  lane_change_right: 'Changing lane right',
  stop: 'Stopping',
  yield: 'Yielding',
  arrived: 'Arrived',
  emergency_brake: 'Emergency braking',
  pull_over: 'Pulling over',
};

export function TopToolbar() {
  const paused = useSimStore((s) => s.paused);
  const setDriveMode = useSimStore((s) => s.setDriveMode);
  const nudgeSetSpeed = useSimStore((s) => s.nudgeSetSpeed);
  const status = useSimStore((s) => s.status);
  const sourceLabel = useSimStore((s) => s.sourceLabel);
  const cameraView = useSimStore((s) => s.cameraView);
  // The boolean, not the stats object: the toolbar only needs to know a
  // pipeline exists, and the stats change every tick while one runs.
  const mlAvailable = useSimStore((s) => hasPipeline(s.perception));
  const perceptionMode = useSimStore((s) => s.perceptionMode);
  const scenarioName = useSimStore(
    (s) => s.catalog.find((c) => c.id === s.activeScenarioId)?.name ?? s.scene?.name ?? '—',
  );
  const togglePaused = useSimStore((s) => s.togglePaused);
  const resetSim = useSimStore((s) => s.resetSim);
  const refreshAll = useSimStore((s) => s.refreshAll);
  const refreshPending = useSimStore((s) => s.refreshPending);
  const setCameraView = useSimStore((s) => s.setCameraView);
  const setPerceptionMode = useSimStore((s) => s.setPerceptionMode);
  const setRightTab = useSimStore((s) => s.setRightTab);
  const perfOverlayVisible = useSimStore((s) => s.perfOverlayVisible);
  const togglePerfOverlay = useSimStore((s) => s.togglePerfOverlay);
  const helpOpen = useSimStore((s) => s.helpOpen);
  const setHelpOpen = useSimStore((s) => s.setHelpOpen);
  const focused = useSimStore((s) => Object.values(s.collapsed).every(Boolean));
  const toggleFocus = useSimStore((s) => s.toggleFocus);

  // A magnitude: reversing reads as "3 mph" with an R, not "-3".
  const mph = useFrameValue((f) => Math.round(toMph(Math.abs(f.ego.speed_mps))), 12);
  const reversing = useFrameValue((f) => f.ego.gear === 'R', 10);
  // Primitives, not the trip object, so the toolbar re-renders only when a
  // shown figure changes: tenths of a km, whole seconds, the lap number.
  const tripLeft = useFrameValue((f) => formatKm(f.telemetry.trip.distance_remaining_m), 4);
  const tripEta = useFrameValue((f) => formatClock(f.telemetry.trip.eta_s), 4);
  const tripClosed = useFrameValue((f) => f.telemetry.trip.closed, 4);
  const tripLap = useFrameValue((f) => f.telemetry.trip.laps + 1, 4);
  const ttc = useFrameValue(
    (f) => (f.telemetry.ttc_s == null ? null : Math.round(f.telemetry.ttc_s * 10) / 10),
    8,
  );
  const cruise = useFrameValue((f) => f.ego.cruise.mode, 10);
  const fsdAvailable = useFrameValue((f) => f.ego.cruise.fsd_available, 4);
  const setMph = useFrameValue((f) => Math.round(toMph(f.ego.cruise.set_speed_mps)), 10);
  const holdsSetSpeed = cruise === 'cruise' || cruise === 'autosteer';
  const maneuver = useFrameValue((f) => f.plan.maneuver, 4);
  const reaction = useFrameValue((f) => f.plan.reaction_source_id, 4);

  const ttcCritical = ttc != null && ttc < 2.5;
  const ruleIntent =
    maneuver === 'stop' || maneuver === 'arrived'
      ? 'stop'
      : maneuver === 'yield'
        ? 'yield'
        : maneuver === 'emergency_brake' || maneuver === 'pull_over'
          ? 'hazard'
          : 'cruise';

  return (
    <header className="toolbar">
      <div className="toolbar-group toolbar-group--left">
        <div className="brand" title={scenarioName}>
          <BrandMark />
          <div className="brand-text">
            <span className="brand-name">StreetLab</span>
            <span className="brand-sub">{scenarioName}</span>
          </div>
        </div>
      </div>

      <div className="toolbar-group toolbar-group--transport">
        <button
          type="button"
          className={`transport${paused ? ' is-paused' : ''}`}
          onClick={togglePaused}
          aria-label={paused ? 'Resume simulation' : 'Pause simulation'}
          title={paused ? 'Resume' : 'Pause'}
        >
          {paused ? <PlayIcon size={17} /> : <PauseIcon size={17} />}
        </button>
        <IconButton label="Reset scenario" onClick={resetSim}>
          <ResetIcon />
        </IconButton>
        <IconButton
          label="Restart session"
          title="Reset the simulator and reload the app"
          onClick={() => void refreshAll()}
          disabled={refreshPending}
        >
          <RefreshIcon />
        </IconButton>
      </div>

      <div className="toolbar-group toolbar-group--status">
        <div className="drive-modes" role="group" aria-label="Drive mode">
          {DRIVE_MODES.map(({ mode, label, key, hint }) => {
            const blocked = (mode === 'fsd' || mode === 'autosteer') && fsdAvailable === false;
            return (
              <button
                key={mode}
                type="button"
                className={`drive-mode drive-mode--${mode}${cruise === mode ? ' is-on' : ''}`}
                aria-pressed={cruise === mode}
                disabled={blocked}
                title={blocked ? `${label} unavailable: off route` : `${hint}${key ? ` (${key})` : ''}`}
                onClick={() => setDriveMode(mode)}
              >
                {label}
              </button>
            );
          })}
        </div>

        <div className="readout readout--speed">
          <span className="readout-value">{mph ?? '—'}</span>
          <span className="readout-unit">{reversing ? 'mph · R' : 'mph'}</span>
        </div>

        <div
          className="readout readout--trip"
          data-testid="trip-readout"
          title={tripClosed ? 'Distance left on this lap' : 'Distance and time to the destination'}
        >
          <span className="readout-value">{tripLeft ?? '—'}</span>
          <span className="readout-unit">
            km
            <span className="readout-extra">
              {tripClosed ? ` · lap ${tripLap ?? 1}` : ` · ETA ${tripEta ?? '—'}`}
            </span>
          </span>
        </div>

        <div className={`readout readout--ttc${ttcCritical ? ' is-critical' : ''}`}>
          <span className="readout-value">{formatTtc(ttc)}</span>
          <span className="readout-unit">TTC</span>
        </div>

        <div
          className={`mode-chip mode-chip--${ruleIntent}`}
          title={
            reaction
              ? `${MANEUVER_LABELS[maneuver ?? 'keep_lane']} · reacting to ${reaction}`
              : MANEUVER_LABELS[maneuver ?? 'keep_lane']
          }
        >
          <span className="mode-chip-title">
            {CRUISE_LABELS[cruise ?? 'off'] ?? 'Manual'}
          </span>
          <span className="mode-chip-sub">
            {MANEUVER_LABELS[maneuver ?? 'keep_lane']}
            {reaction ? ` · ${reaction}` : ''}
          </span>
        </div>
        {/* A fixed slot, so the cluster mounting does not shove its neighbours;
            last, so in FSD the empty slot reads as spacing. */}
        <div className="set-speed-slot">
          {holdsSetSpeed && (
            <div className="set-speed" aria-label="Set speed">
              <button type="button" onClick={() => nudgeSetSpeed(-5 * MPH_TO_MPS)} aria-label="Lower set speed">
                −
              </button>
              <span className="readout-value" data-testid="set-speed">{setMph ?? '—'}</span>
              <span className="readout-unit">set</span>
              <button type="button" onClick={() => nudgeSetSpeed(5 * MPH_TO_MPS)} aria-label="Raise set speed">
                +
              </button>
            </div>
          )}
        </div>
      </div>

      <div className="toolbar-group toolbar-group--right">
        <span className={`link-chip link-chip--${status}`} title={`Source: ${sourceLabel}`}>
          <span className="link-chip-label">
            {status === 'connecting' || status === 'reconnecting'
              ? 'Connecting to backend…'
              : sourceLabel}
          </span>
        </span>
        <IconButton
          label="Toggle performance overlay"
          active={perfOverlayVisible}
          onClick={togglePerfOverlay}
        >
          <ActivityIcon />
        </IconButton>
        <CameraMenu view={cameraView} onSelect={setCameraView} />
        <PerceptionMenu
          mode={perceptionMode}
          mlAvailable={mlAvailable}
          onSelect={setPerceptionMode}
        />
        <IconButton
          label="Focus view"
          title="Hide or show every panel (.)"
          active={focused}
          onClick={toggleFocus}
        >
          <FocusIcon />
        </IconButton>
        <IconButton
          label="Help and shortcuts"
          title="Help and shortcuts (?)"
          active={helpOpen}
          onClick={() => setHelpOpen(!helpOpen)}
        >
          <HelpIcon />
        </IconButton>
        <IconButton label="Settings" onClick={() => setRightTab('parameters')}>
          <SettingsIcon />
        </IconButton>
      </div>
    </header>
  );
}

/* ------------------------------------------------------------------ */

function CameraMenu({
  view,
  onSelect,
}: {
  view: CameraView;
  onSelect: (v: CameraView) => void;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  return (
    <div className="menu" ref={ref}>
      <button
        type="button"
        className={`menu-trigger${open ? ' is-open' : ''}`}
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="menu"
        aria-expanded={open}
        title="Camera view"
      >
        <CameraIcon />
        <span className="menu-label">{CAMERA_LABELS[view]}</span>
        <ChevronDownIcon size={14} />
      </button>
      {open && (
        <div className="menu-list" role="menu" onKeyDown={(e) => arrowNav(e, 'vertical')}>
          {(Object.keys(CAMERA_LABELS) as CameraView[]).map((v) => (
            <button
              key={v}
              type="button"
              role="menuitemradio"
              aria-checked={v === view}
              autoFocus={v === view}
              className={`menu-item${v === view ? ' is-active' : ''}`}
              onClick={() => {
                onSelect(v);
                setOpen(false);
              }}
            >
              {CAMERA_LABELS[v]}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

/**
 * This control *is* closed loop: switching to 'ml' hands driving to the real
 * detector's perception instead of ground truth. A frame round trip plus
 * inference (100-200 ms) means the planner acts on a stale world, so the ML
 * state carries an "Experimental" badge here in the control itself — not
 * only in documentation — both on the trigger (visible without opening the
 * menu) and on the menu item.
 *
 * The trigger is always live: ground truth and noisy truth need no pipeline.
 * Only the ML item is disabled without one, since the backend refuses
 * `set_perception ml` then and a live item would silently do nothing.
 */
function PerceptionMenu({
  mode,
  mlAvailable,
  onSelect,
}: {
  mode: PerceptionMode;
  mlAvailable: boolean;
  onSelect: (m: PerceptionMode) => void;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  return (
    <div className="menu" ref={ref}>
      <button
        type="button"
        className={`menu-trigger${open ? ' is-open' : ''}`}
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="menu"
        aria-expanded={open}
        title="Perception source"
      >
        <EyeIcon />
        <span className="menu-label">{PERCEPTION_LABELS[mode]}</span>
        {mode === 'ml' && <span className="tbadge tbadge--warn"> Experimental</span>}
        <ChevronDownIcon size={14} />
      </button>
      {open && (
        <div className="menu-list" role="menu" onKeyDown={(e) => arrowNav(e, 'vertical')}>
          {(Object.keys(PERCEPTION_LABELS) as PerceptionMode[]).map((m) => (
            <button
              key={m}
              type="button"
              role="menuitemradio"
              aria-checked={m === mode}
              autoFocus={m === mode}
              className={`menu-item${m === mode ? ' is-active' : ''}`}
              disabled={m === 'ml' && !mlAvailable}
              title={
                m === 'ml' && !mlAvailable
                  ? 'No perception pipeline running — start with --perception'
                  : undefined
              }
              onClick={() => {
                onSelect(m);
                setOpen(false);
              }}
            >
              {PERCEPTION_LABELS[m]}
              {m === 'ml' && <span className="tbadge tbadge--warn"> Experimental</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
