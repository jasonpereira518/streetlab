/**
 * Right-hand inspector: planner/traffic/render parameters, a live overhead map,
 * and layer visibility. Every control routes through the store, which turns it
 * into a `set_param` or `toggle_layer` command — the panel never reaches into
 * the renderer or the simulator directly.
 */
import { useRef } from 'react';
import type { HazardSummary, LayerKey, ParamValue } from '../schema';
import { LAYER_KEYS, roadHalfWidth } from '../schema';
import { arrowNav } from './arrowNav';
import { useTelemetryCanvas } from '../store/hooks';
import { PARAM_DEFS, useSimStore } from '../store/simStore';
import type { ParamDef, RightTab } from '../store/simStore';
import { EventLog } from './EventLog';
import { ActivityIcon, LayersIcon, MapIcon, PlayIcon, SlidersIcon } from './Icons';
import { ColorPicker, Field, Select, Slider, Toggle } from './controls';
import { PerceptionPanel } from './PerceptionPanel';
import { RunTab } from './RunTab';
import { alpha, classColor, color } from './theme';

type Tab = RightTab;

const TABS: Array<{
  id: Tab;
  label: string;
  /** Spoken/hover name; defaults to `label` where the two agree. */
  name?: string;
  icon: typeof MapIcon;
}> = [
  // "Parameters" spelled out cannot share a quarter of the tab strip with an
  // icon at any panel width the shell offers; the full word lives on `name`,
  // which becomes the tab's title and accessible name.
  { id: 'parameters', label: 'Params', name: 'Parameters', icon: SlidersIcon },
  { id: 'run', label: 'Run', icon: PlayIcon },
  { id: 'map', label: 'Map', icon: MapIcon },
  { id: 'layers', label: 'Layers', icon: LayersIcon },
  { id: 'events', label: 'Events', icon: ActivityIcon },
];

const LAYER_LABELS: Record<LayerKey, string> = {
  detections: 'Detections',
  plan_path: 'Plan path',
  reference_path: 'Driven line',
  lane_markings: 'Lane markings',
  crosswalks: 'Crosswalks',
  buildings: 'Buildings',
  trees: 'Trees',
  traffic_lights: 'Signals & signs',
  radar_cone: 'Radar cone',
  labels: 'Labels',
};

const LAYER_HINTS: Partial<Record<LayerKey, string>> = {
  detections: 'Traffic meshes and hazard boxes',
  labels: 'Street blades and warning billboards',
};

const GROUP_TITLES = {
  planner: 'Planner',
  safety: 'Active safety',
  traffic: 'Traffic',
  render: 'Rendering',
} as const;

const HAZARD_GROUPS: Array<{ key: HazardSummary['group']; title: string }> = [
  { key: 'ahead', title: 'Ahead' },
  { key: 'crossing', title: 'Crossing' },
  { key: 'behind', title: 'Behind' },
];

/** Stable empty list: a selector returning a fresh `[]` re-renders forever. */
const NO_HAZARDS: HazardSummary[] = [];

function HazardMenu() {
  const hazards = useSimStore((s) => s.scene?.hazards ?? NO_HAZARDS);
  const injectHazard = useSimStore((s) => s.injectHazard);

  if (hazards.length === 0) {
    return <p className="hazard-empty">No hazards for this scene</p>;
  }
  return (
    <div className="hazard-menu">
      {HAZARD_GROUPS.map(({ key, title }) => {
        const items = hazards.filter((h) => h.group === key);
        if (items.length === 0) return null;
        return (
          <div key={key} className="hazard-group" role="group" aria-label={`${title} hazards`}>
            <span className="hazard-group-title">{title}</span>
            <div className="hazard-grid">
              {items.map((h) => (
                <div key={h.code} className="hazard-item">
                  <button
                    type="button"
                    className="panel-action panel-action--sm"
                    onClick={() => injectHazard(h.code)}
                    aria-describedby={h.ml_limitation ? `ml-limit-${h.code}` : undefined}
                  >
                    {h.label}
                  </button>
                  {h.ml_limitation && (
                    <p className="hazard-limit" id={`ml-limit-${h.code}`}>
                      <span className="tbadge tbadge--warn">ML</span> {h.ml_limitation}
                    </p>
                  )}
                </div>
              ))}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function RightPanel() {
  const tab = useSimStore((s) => s.rightTab);
  const setTab = useSimStore((s) => s.setRightTab);

  return (
    <aside className="panel" aria-label="Inspector">
      <div className="panel-tabs" role="tablist" onKeyDown={(e) => arrowNav(e, 'horizontal', true)}>
        {TABS.map(({ id, label, name = label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={tab === id}
            // Narrow windows drop the label to icons only (see styles.css), so
            // the name has to live somewhere the CSS cannot take away.
            aria-label={name}
            title={name}
            className={`panel-tab${tab === id ? ' is-active' : ''}`}
            onClick={() => setTab(id)}
          >
            <Icon size={14} />
            <span>{label}</span>
          </button>
        ))}
      </div>

      <div className="panel-body" role="tabpanel">
        {tab === 'parameters' && <ParametersTab />}
        {tab === 'run' && <RunTab />}
        {tab === 'map' && <MapTab />}
        {tab === 'layers' && <LayersTab />}
        {tab === 'events' && <EventLog />}
      </div>
    </aside>
  );
}

/* ------------------------------------------------------------------ */

function ParametersTab() {
  const params = useSimStore((s) => s.params);
  const setParam = useSimStore((s) => s.setParam);
  const lastAck = useSimStore((s) => s.lastAck);
  const perception = useSimStore((s) => s.perception);

  const groups = (['planner', 'safety', 'traffic', 'render'] as const).map((g) => ({
    key: g,
    defs: PARAM_DEFS.filter((d) => d.group === g),
  }));

  return (
    <>
      {groups.map(({ key, defs }) => (
        <Field key={key} title={GROUP_TITLES[key]}>
          {defs.map((def) => (
            <ParamControl
              key={def.key}
              def={def}
              value={params[def.key]}
              onChange={(v) => setParam(def.key, v)}
            />
          ))}
        </Field>
      ))}

      <Field title="Inject hazard">
        <HazardMenu />
        {lastAck && (
          <p className={`ack${lastAck.ok ? '' : ' ack--error'}`} aria-live="polite">
            <code>{lastAck.cmd}</code>
            <span>{lastAck.message ?? (lastAck.ok ? 'ok' : 'failed')}</span>
          </p>
        )}
      </Field>

      {/* Quiet by default: with no ML perception running (the ordinary
       * ground-truth configuration) this renders as a single "not running"
       * line via PerceptionPanel's own null branch, not an empty box. */}
      <Field title="Perception">
        <PerceptionPanel stats={perception} />
      </Field>
    </>
  );
}

function ParamControl({
  def,
  value,
  onChange,
}: {
  def: ParamDef;
  value: ParamValue | undefined;
  onChange: (v: ParamValue) => void;
}) {
  const current = value ?? def.default;
  switch (def.kind) {
    case 'slider':
      return (
        <Slider
          label={def.label}
          value={Number(current)}
          min={def.min ?? 0}
          max={def.max ?? 1}
          step={def.step ?? 0.1}
          unit={def.unit}
          hint={def.hint}
          onChange={onChange}
        />
      );
    case 'toggle':
      return (
        <Toggle
          label={def.label}
          checked={Boolean(current)}
          hint={def.hint}
          onChange={onChange}
        />
      );
    case 'select':
      return (
        <Select
          label={def.label}
          value={String(current)}
          options={def.options ?? []}
          onChange={onChange}
        />
      );
    case 'color':
      return (
        <ColorPicker label={def.label} value={String(current)} onChange={onChange} />
      );
  }
}

/* ------------------------------------------------------------------ */

function LayersTab() {
  const layers = useSimStore((s) => s.layers);
  const setLayer = useSimStore((s) => s.setLayer);
  const commandLog = useSimStore((s) => s.commandLog);
  const lastToggle = commandLog.find((c) => c.cmd === 'toggle_layer');

  return (
    <>
      <Field title="Scene layers">
        {LAYER_KEYS.map((key) => (
          <Toggle
            key={key}
            label={LAYER_LABELS[key]}
            hint={LAYER_HINTS[key]}
            checked={layers[key]}
            onChange={(v) => setLayer(key, v)}
          />
        ))}
      </Field>
      <Field title="Presets">
        <div className="preset-row">
          <button
            type="button"
            className="panel-action panel-action--sm"
            onClick={() => {
              for (const k of LAYER_KEYS) setLayer(k, true);
            }}
          >
            Show all
          </button>
          <button
            type="button"
            className="panel-action panel-action--sm"
            onClick={() => {
              for (const k of LAYER_KEYS) {
                setLayer(k, k === 'detections' || k === 'plan_path' || k === 'lane_markings');
              }
            }}
          >
            Perception only
          </button>
        </div>
        {lastToggle && (
          <p className="ack">
            <code>toggle_layer</code>
            <span>sent as {lastToggle.id}</span>
          </p>
        )}
      </Field>
    </>
  );
}

/* ------------------------------------------------------------------ */

function MapTab() {
  const scene = useSimStore((s) => s.scene);
  // Roads and footprints only change with the scene (Nob Hill: ~2,200
  // buildings), so they are drawn once into this and blitted per frame.
  const baseRef = useRef<{ scene: object; size: string; canvas: HTMLCanvasElement } | null>(null);

  const ref = useTelemetryCanvas(({ ctx, width, height, frame }) => {
    if (!scene) return;
    const { bounds } = scene;
    const M = 8;
    const spanX = bounds.max_x - bounds.min_x;
    const spanY = bounds.max_y - bounds.min_y;
    const scale = Math.min((width - M * 2) / spanX, (height - M * 2) / spanY);
    const ox = (width - spanX * scale) / 2;
    const oy = (height - spanY * scale) / 2;
    const px = (x: number) => ox + (x - bounds.min_x) * scale;
    const py = (y: number) => oy + (bounds.max_y - y) * scale;

    const drawBase = (c: CanvasRenderingContext2D) => {
      c.fillStyle = color.surfaceSunken;
      c.fillRect(0, 0, width, height);

      // Building footprints.
      c.fillStyle = alpha(color.borderStrong, 0.75);
      for (const b of scene.buildings) {
        c.beginPath();
        b.footprint.forEach(([x, y], i) =>
          i ? c.lineTo(px(x), py(y)) : c.moveTo(px(x), py(y)),
        );
        c.closePath();
        c.fill();
      }

      // Carriageways.
      c.strokeStyle = color.surface;
      c.lineCap = 'butt';
      for (const r of scene.roads) {
        c.lineWidth = Math.max(2, 2 * roadHalfWidth(r) * scale);
        c.beginPath();
        r.centerline.forEach(([x, y], i) =>
          i ? c.lineTo(px(x), py(y)) : c.moveTo(px(x), py(y)),
        );
        c.stroke();
      }
    };

    // The scale useTelemetryCanvas sized the backing store with.
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    const size = `${width}x${height}@${dpr}`;
    let base = baseRef.current;
    if (!base || base.scene !== scene || base.size !== size) {
      const canvas = document.createElement('canvas');
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      const bctx = canvas.getContext('2d');
      if (bctx) {
        bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawBase(bctx);
        base = baseRef.current = { scene, size, canvas };
      } else {
        base = null; // no 2D context (jsdom): draw it straight in
      }
    }
    if (base) ctx.drawImage(base.canvas, 0, 0, width, height);
    else drawBase(ctx);

    if (!frame) return;

    // Plan.
    ctx.strokeStyle = color.plan;
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    frame.plan.polyline.forEach(([x, y], i) =>
      i ? ctx.lineTo(px(x), py(y)) : ctx.moveTo(px(x), py(y)),
    );
    ctx.stroke();

    // Detections.
    for (const d of frame.detections) {
      ctx.beginPath();
      ctx.arc(px(d.pose.x), py(d.pose.y), d.hazard ? 4 : 3, 0, Math.PI * 2);
      ctx.fillStyle = d.hazard ? color.warn : classColor[d.cls] ?? color.textMuted;
      ctx.fill();
    }

    // Ego, drawn as a heading triangle.
    const ex = px(frame.ego.pose.x);
    const ey = py(frame.ego.pose.y);
    ctx.save();
    ctx.translate(ex, ey);
    ctx.rotate(-frame.ego.pose.heading);
    ctx.beginPath();
    ctx.moveTo(7, 0);
    ctx.lineTo(-4, 4.5);
    ctx.lineTo(-4, -4.5);
    ctx.closePath();
    ctx.fillStyle = color.accent;
    ctx.fill();
    ctx.strokeStyle = color.surface;
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.restore();
  });

  return (
    <>
      <Field title="Overhead">
        <div className="map-canvas">
          <canvas ref={ref} aria-label="Overhead scenario map" role="img" />
        </div>
      </Field>
      <Field title="Scene">
        <dl className="facts">
          <div>
            <dt>Location</dt>
            <dd>{scene?.location ?? '—'}</dd>
          </div>
          <div>
            <dt>Origin</dt>
            <dd>
              {scene ? `${scene.origin.lat.toFixed(4)}, ${scene.origin.lon.toFixed(4)}` : '—'}
            </dd>
          </div>
          <div>
            <dt>Roads</dt>
            <dd>{scene?.roads.length ?? 0}</dd>
          </div>
          <div>
            <dt>Buildings</dt>
            <dd>{scene?.buildings.length ?? 0}</dd>
          </div>
          <div>
            <dt>Signals</dt>
            <dd>{scene?.traffic_lights.length ?? 0}</dd>
          </div>
          <div>
            <dt>Trees</dt>
            <dd>{scene?.trees.length ?? 0}</dd>
          </div>
        </dl>
      </Field>
    </>
  );
}
