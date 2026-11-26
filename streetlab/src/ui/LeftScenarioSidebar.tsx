/**
 * Saved-scenario browser. Each card carries a 2D mini-map thumbnail rendered
 * from the scenario's own `preview_paths`/`preview_route` — the catalog is data
 * from the server, so the sidebar has no knowledge of the mock.
 */
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { AddressSuggestion, PresetSummary, ScenarioSummary } from '../schema';
import { useSimStore } from '../store/simStore';
import { BookmarkIcon, PlayIcon, ResetIcon, SearchIcon } from './Icons';
import { PERCEPTION_LABELS } from './TopToolbar';
import { alpha, color } from './theme';
import { formatKm } from '../units';

const BOOKMARKS_KEY = 'streetlab.bookmarks';

function loadBookmarks(): Record<string, boolean> {
  try {
    const v = JSON.parse(localStorage.getItem(BOOKMARKS_KEY) ?? '{}');
    return v && typeof v === 'object' && !Array.isArray(v) ? v : {};
  } catch {
    return {};
  }
}

function saveBookmarks(b: Record<string, boolean>) {
  try {
    localStorage.setItem(BOOKMARKS_KEY, JSON.stringify(b));
  } catch {
    // Storage blocked or full: bookmarks fall back to session-only.
  }
}

/** Debounce before an as-you-type address fires a `suggest_address` request.
 * Short enough to feel responsive, long enough that a fast typist doesn't
 * spend one geocoder round trip per keystroke. */
const SUGGEST_DEBOUNCE_MS = 250;
/** Below this length a query is either empty or too short to narrow down
 * real candidates — Nominatim's own results get noisy well before this. */
const MIN_SUGGEST_LENGTH = 3;

/** Stable empty list: a selector returning a fresh `[]` re-renders forever. */
const NO_PRESETS: PresetSummary[] = [];

/**
 * A text input with an as-you-type dropdown of address candidates.
 *
 * Fetching is keyed by the store's own `suggest_address` request id (see
 * `simStore.ts`'s `addressSuggestions`), not by query text — so this field
 * and its sibling (start vs. destination) never show each other's results
 * even if both happen to be typing something that matches. Staleness during
 * the debounce window is handled the same way: `reply.query === trimmed`
 * hides a response that no longer matches what's in the box.
 */
function AddressField({
  value,
  onChange,
  onSelect,
  placeholder,
  ariaLabel,
  disabled,
}: {
  value: string;
  onChange: (value: string) => void;
  onSelect: (suggestion: AddressSuggestion) => void;
  placeholder: string;
  ariaLabel: string;
  disabled: boolean;
}) {
  const suggestAddress = useSimStore((s) => s.suggestAddress);
  const suggestionsById = useSimStore((s) => s.addressSuggestions);
  const [requestId, setRequestId] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  const [highlight, setHighlight] = useState(-1);
  const blurTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    const trimmed = value.trim();
    if (disabled || trimmed.length < MIN_SUGGEST_LENGTH) {
      setRequestId(null);
      return;
    }
    const timer = setTimeout(() => setRequestId(suggestAddress(trimmed)), SUGGEST_DEBOUNCE_MS);
    return () => clearTimeout(timer);
  }, [value, disabled, suggestAddress]);

  useEffect(() => () => {
    if (blurTimer.current) clearTimeout(blurTimer.current);
  }, []);

  const reply = requestId ? suggestionsById[requestId] : undefined;
  const answered = Boolean(reply && reply.query === value.trim());
  const suggestions: AddressSuggestion[] = answered ? reply!.items : [];
  const showDropdown = open && suggestions.length > 0;
  // While a query long enough to search is in flight (or debouncing), and
  // when it came back empty, the list says so rather than staying blank.
  const searchable = !disabled && value.trim().length >= MIN_SUGGEST_LENGTH;
  const status = !open || !searchable || showDropdown ? null : answered ? 'No matches' : 'Searching…';

  const select = (suggestion: AddressSuggestion) => {
    onSelect(suggestion);
    setRequestId(null);
    setOpen(false);
  };

  return (
    <div className="address-field">
      <input
        type="text"
        value={value}
        onChange={(e) => {
          onChange(e.target.value);
          setOpen(true);
          setHighlight(-1);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => {
          // A plain blur would unmount the dropdown before a click on one of
          // its options registers; the option's own onMouseDown (below)
          // pre-empts that by firing first and clearing this timer.
          blurTimer.current = setTimeout(() => setOpen(false), 150);
        }}
        onKeyDown={(e) => {
          if (!showDropdown) return;
          if (e.key === 'ArrowDown') {
            e.preventDefault();
            setHighlight((h) => (h + 1) % suggestions.length);
          } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            setHighlight((h) => (h <= 0 ? suggestions.length - 1 : h - 1));
          } else if (e.key === 'Enter' && highlight >= 0) {
            e.preventDefault();
            select(suggestions[highlight]);
          } else if (e.key === 'Escape') {
            setOpen(false);
          }
        }}
        placeholder={placeholder}
        aria-label={ariaLabel}
        aria-autocomplete="list"
        aria-expanded={showDropdown || status !== null}
        disabled={disabled}
      />
      {showDropdown && (
        <ul className="address-suggestions" role="listbox">
          {suggestions.map((s, i) => (
            <li
              key={`${s.lat},${s.lon},${s.label}`}
              role="option"
              aria-selected={i === highlight}
              className={`address-suggestion${i === highlight ? ' is-highlighted' : ''}`}
              onMouseDown={(e) => {
                // onMouseDown, not onClick: it fires before the input's own
                // onBlur, so the field never closes the list out from under
                // a click that was already in flight.
                e.preventDefault();
                if (blurTimer.current) clearTimeout(blurTimer.current);
                select(s);
              }}
            >
              {s.label}
            </li>
          ))}
        </ul>
      )}
      {status && (
        <ul className="address-suggestions" role="listbox" aria-busy={status !== 'No matches'}>
          <li className="address-suggestion is-status" role="presentation">
            {status}
          </li>
        </ul>
      )}
    </div>
  );
}

export function LeftScenarioSidebar() {
  const catalog = useSimStore((s) => s.catalog);
  const activeId = useSimStore((s) => s.activeScenarioId);
  const location = useSimStore((s) => s.scene?.location ?? '—');
  const attribution = useSimStore((s) => s.scene?.attribution);
  const loadScenario = useSimStore((s) => s.loadScenario);
  const loadLocation = useSimStore((s) => s.loadLocation);
  const locationPending = useSimStore((s) => s.locationPending);
  const locationProgress = useSimStore((s) => s.locationProgress);
  const locationError = useSimStore((s) => s.locationError);
  const tripComplete = useSimStore((s) => s.tripComplete);
  const presets = useSimStore((s) => s.scene?.presets ?? NO_PRESETS);
  const activePresetId = useSimStore((s) => s.activePresetId);
  const lastSeedByPreset = useSimStore((s) => s.lastSeedByPreset);
  const loadPreset = useSimStore((s) => s.loadPreset);
  const [bookmarks, setBookmarks] = useState<Record<string, boolean>>(loadBookmarks);
  const [query, setQuery] = useState('');
  const [destQuery, setDestQuery] = useState('');
  // The suggestion picked for each field. Editing the text discards the pick,
  // so coordinates are only ever sent for the exact label the user chose.
  const [startPick, setStartPick] = useState<AddressSuggestion | null>(null);
  const [destPick, setDestPick] = useState<AddressSuggestion | null>(null);

  const isBookmarked = (s: ScenarioSummary) => bookmarks[s.id] ?? s.bookmarked;
  // Bookmarked first; the sort is stable, so catalog order holds within each.
  const sorted = [...catalog].sort((a, b) => Number(isBookmarked(b)) - Number(isBookmarked(a)));

  return (
    <aside className="sidebar" aria-label="Scenarios">
      <header className="sidebar-head">
        <span className="sidebar-eyebrow">Location</span>
        <h2 className="sidebar-title" data-testid="scene-name">
          {location}
        </h2>
        <p className="sidebar-sub">
          {catalog.length} saved scenario{catalog.length === 1 ? '' : 's'}
        </p>
        {/*
          ODbL requires crediting OpenStreetMap wherever its data is shown;
          `attribution` is never omitted from the wire shape (SyntheticGrid
          fills it with "Synthetic scene — no map data" for scenes that
          carry no real map data at all), so this shows verbatim rather than
          being wrapped in OSM-specific copy that would misdescribe a
          synthetic scene. The `&&` guard also keeps an empty string (a
          defensive case the schema technically allows) from leaving a
          stray, blank <p> in the DOM.
        */}
        {attribution && <p className="scene-attribution">{attribution}</p>}
      </header>

      <form
        className="location-search"
        onSubmit={(e) => {
          e.preventDefault();
          loadLocation(query, destQuery, { start: startPick, destination: destPick });
          setQuery('');
          setDestQuery('');
          setStartPick(null);
          setDestPick(null);
        }}
      >
        <AddressField
          value={query}
          onChange={(v) => {
            setQuery(v);
            setStartPick(null);
          }}
          onSelect={(p) => {
            setQuery(p.label);
            setStartPick(p);
          }}
          placeholder="Address or place…"
          ariaLabel="Start address"
          disabled={locationPending !== null}
        />
        <AddressField
          value={destQuery}
          onChange={(v) => {
            setDestQuery(v);
            setDestPick(null);
          }}
          onSelect={(p) => {
            setDestQuery(p.label);
            setDestPick(p);
          }}
          placeholder="Destination (optional)…"
          ariaLabel="Destination address"
          disabled={locationPending !== null}
        />
        <button
          type="submit"
          className="location-submit"
          aria-label="Search for this location"
          disabled={locationPending !== null || !query.trim()}
        >
          <SearchIcon size={14} />
          <span>Go</span>
        </button>
        {locationPending !== null && (
          <div className="location-progress-wrap">
            <p className="location-pending">Building {locationPending}…</p>
            <div
              className="location-progress-track"
              role="progressbar"
              aria-label="Build progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={
                locationProgress ? Math.round(locationProgress.fraction * 100) : undefined
              }
            >
              <div
                className={`location-progress-bar${locationProgress ? '' : ' is-indeterminate'}`}
                style={
                  locationProgress
                    ? { width: `${Math.round(locationProgress.fraction * 100)}%` }
                    : undefined
                }
              />
            </div>
            {locationProgress && (
              <p className="location-progress-stage">{locationProgress.stage}</p>
            )}
          </div>
        )}
        {locationPending === null && locationError && (
          <p className="location-error" role="alert">
            {locationError}
          </p>
        )}
        {locationPending === null && !locationError && tripComplete && (
          <p className="location-trip-complete">Arrived at destination.</p>
        )}
      </form>

      <div className="scenario-list">
        {presets.length > 0 && (
          <>
            <span className="sidebar-eyebrow">Walkthrough</span>
            <div className="scenario-group" role="list" aria-label="Walkthrough presets">
              {presets.map((p) => {
                const seed = lastSeedByPreset[p.id];
                return (
                  <article
                    key={p.id}
                    role="listitem"
                    className={`scenario scenario--preset${p.id === activePresetId ? ' is-active' : ''}`}
                  >
                    <div className="scenario-body">
                      <h3 className="scenario-name" title={p.title}>
                        {p.title}
                      </h3>
                      <p className="scenario-desc" title={p.blurb}>
                        {p.blurb}
                      </p>
                      <div className="scenario-meta">
                        <span className="tbadge tbadge--neutral">{PERCEPTION_LABELS[p.perception]}</span>
                        <span className="tbadge tbadge--accent">
                          {p.seed === null ? 'fresh seed' : 'fixed seed'}
                        </span>
                        <span className="scenario-dur" data-testid="preset-duration">
                          {p.duration_s} s
                        </span>
                      </div>
                    </div>
                    <div className="scenario-actions">
                      <button
                        type="button"
                        className="play-btn"
                        onClick={() => loadPreset(p.id)}
                        disabled={locationPending !== null}
                        aria-label={`Run ${p.title}`}
                        title={p.seed === null ? 'Run on a fresh seed' : `Run on seed ${p.seed}`}
                      >
                        <PlayIcon size={13} />
                      </button>
                      <button
                        type="button"
                        className="ghost-btn"
                        onClick={() => loadPreset(p.id, seed)}
                        disabled={seed === undefined || locationPending !== null}
                        aria-label={`Replay ${p.title}`}
                        title={seed === undefined ? 'Run once to replay its seed' : `Replay seed ${seed}`}
                      >
                        <ResetIcon size={14} />
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
            <span className="sidebar-eyebrow">Saved scenarios</span>
          </>
        )}
        <div className="scenario-group" role="list" aria-label="Saved scenarios">
          {catalog.length === 0 && (
            <p className="sidebar-empty">Waiting for the scenario catalog…</p>
          )}
          {sorted.map((s) => (
            <article
              key={s.id}
              role="listitem"
              className={`scenario${s.id === activeId ? ' is-active' : ''}`}
            >
              <ScenarioThumb scenario={s} active={s.id === activeId} />
              <div className="scenario-body">
                <div className="scenario-line">
                  <span className="scenario-index">
                    {String(s.index).padStart(2, '0')}
                  </span>
                  <h3 className="scenario-name" title={s.name}>
                    {s.name}
                  </h3>
                </div>
                <p className="scenario-desc" title={s.description}>
                  {s.description}
                </p>
                <div className="scenario-meta">
                  <span className={`difficulty difficulty--${s.difficulty}`}>
                    {s.difficulty}
                  </span>
                  <span className="scenario-dur">
                    {s.route_length_m > 0
                      ? `${formatKm(s.route_length_m)} km · ${Math.max(1, Math.round(s.duration_s / 60))} min`
                      : 'Not built yet'}
                  </span>
                </div>
              </div>
              <div className="scenario-actions">
                <button
                  type="button"
                  className={`ghost-btn${isBookmarked(s) ? ' is-marked' : ''}`}
                  onClick={() => {
                    const next = { ...bookmarks, [s.id]: !isBookmarked(s) };
                    setBookmarks(next);
                    saveBookmarks(next);
                  }}
                  aria-label={`${isBookmarked(s) ? 'Remove' : 'Add'} bookmark for ${s.name}`}
                  aria-pressed={isBookmarked(s)}
                  title="Bookmark"
                >
                  <BookmarkIcon size={15} filled={isBookmarked(s)} />
                </button>
                <button
                  type="button"
                  className="play-btn"
                  onClick={() => loadScenario(s.id)}
                  // Unlike the search input above — where a disabled single
                  // field still lets a form submit (jsdom's fireEvent.submit
                  // proves it, and it's real spec behavior too) — a disabled
                  // button blocks its own click dispatch outright, in jsdom
                  // and in real browsers alike. So `disabled` alone is the
                  // complete guard here; no onClick-level re-check is needed
                  // or, in this repo's test environment, even provable.
                  disabled={locationPending !== null}
                  aria-label={`Load ${s.name}`}
                  title={
                    locationPending !== null
                      ? `Wait for "${locationPending}" to finish loading`
                      : 'Load scenario'
                  }
                >
                  <PlayIcon size={13} />
                </button>
              </div>
            </article>
          ))}
        </div>
      </div>
    </aside>
  );
}

/* ------------------------------------------------------------------ */

/**
 * Static mini-map. Preview geometry lives in a 0..100 box; the canvas fits it
 * with a small margin, so scenarios of different shapes all read at the same
 * visual weight.
 */
function ScenarioThumb({
  scenario,
  active,
}: {
  scenario: ScenarioSummary;
  active: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });

  useLayoutEffect(() => {
    const canvas = ref.current;
    const parent = canvas?.parentElement;
    if (!canvas || !parent) return;
    const measure = () => {
      // Content box over border box — see the note in useTelemetryCanvas; the
      // thumb's 1px frame would otherwise crop a pixel off the mini-map.
      const r = parent.getBoundingClientRect();
      setSize({
        w: Math.round(parent.clientWidth || r.width),
        h: Math.round(parent.clientHeight || r.height),
      });
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(parent);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || size.w === 0 || size.h === 0) return;
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    canvas.width = Math.round(size.w * dpr);
    canvas.height = Math.round(size.h * dpr);
    canvas.style.width = `${size.w}px`;
    canvas.style.height = `${size.h}px`;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const M = 7;
    const scale = Math.min((size.w - M * 2) / 100, (size.h - M * 2) / 100);
    const ox = (size.w - 100 * scale) / 2;
    const oy = (size.h - 100 * scale) / 2;
    const px = (x: number) => ox + x * scale;
    const py = (y: number) => oy + (100 - y) * scale;

    ctx.fillStyle = active ? color.accentSoft : color.surfaceSunken;
    ctx.fillRect(0, 0, size.w, size.h);

    ctx.lineCap = 'round';
    ctx.strokeStyle = active ? alpha(color.accentDark, 0.35) : color.borderStrong;
    ctx.lineWidth = 2.4;
    for (const path of scenario.preview_paths) {
      if (path.length < 2) continue;
      ctx.beginPath();
      path.forEach(([x, y], i) => (i ? ctx.lineTo(px(x), py(y)) : ctx.moveTo(px(x), py(y))));
      ctx.stroke();
    }

    const route = scenario.preview_route;
    if (route.length >= 2) {
      ctx.strokeStyle = active ? color.accent : color.plan;
      ctx.lineWidth = 2.2;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      route.forEach(([x, y], i) => (i ? ctx.lineTo(px(x), py(y)) : ctx.moveTo(px(x), py(y))));
      ctx.stroke();

      const [sx, sy] = route[0];
      ctx.beginPath();
      ctx.arc(px(sx), py(sy), 2.6, 0, Math.PI * 2);
      ctx.fillStyle = color.ok;
      ctx.fill();
    }
  }, [scenario, active, size]);

  return (
    <div className="scenario-thumb">
      <canvas ref={ref} aria-label={`${scenario.name} mini-map`} role="img" />
    </div>
  );
}
