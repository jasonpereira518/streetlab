/**
 * WebGPU viewport.
 *
 * Owns the renderer, the scene graph and the animation loop. React is used only
 * to mount the canvas and show the backend/FPS chip — every per-frame update is
 * imperative and reads `frameBus` directly, so the render loop never waits on
 * React or on the network.
 */
import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three/webgpu';
import {
  color as tslColor,
  emissive,
  float,
  mix,
  mrt,
  output,
  pass,
  positionLocal,
  positionWorld,
  saturation,
  smoothstep,
  uniform,
  uv,
  vec4,
} from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import type { CameraView, LayerKey, SceneDescription, StateUpdate } from '../schema';
import { perfMetrics } from '../perf/perfMetrics';
import { frameBus, hasPipeline, headlightsOn, useSimStore } from '../store/simStore';
import type { SimStoreState } from '../store/simStore';
import { color as tokens, lighting } from '../ui/theme';
import type { LightingPreset } from '../ui/theme';
import { buildWorldSteps } from './world';
import type { HeightFn } from './terrain';
import type { World } from './world';
import { EgoVehicle, type TurnSignal } from './ego';
import { EgoLights } from './egoLights';
import { Cabin } from './cabin';
import { FsdScreen } from './fsdScreen';
import { TrafficFleet } from './agents';
import { ChaseCamera } from './chaseCam';
import { PathRibbon } from './pathRibbon';
import { HazardOverlay } from './hazardOverlay';
import { RenderTimeline } from './renderTimeline';
import type { RenderSample } from './renderTimeline';
import { createShadowBoxes } from './shadowBoxes';
import { CH, DETECTOR_LAYER_MASK, applyMainLayers, assignChannel } from './layers';
import { createDetectorCamera, DETECTOR_FRAME } from './detectorCamera';
import type { Backend } from './detectorCamera';
import { QualityGovernor, TIERS } from './quality';
import type { QualityMode, Tier } from './quality';

const SKY_RADIUS = 900;
const GROUND_SIZE = 3000;
const SHADOW_EXTENT = 80;
const SHADOW_MAP = 2048;
/** One shadow-map texel in metres; the shadow target snaps to it. */
const SHADOW_TEXEL = (2 * SHADOW_EXTENT) / SHADOW_MAP;
/** Outline tint for the driving source's detections; shadow boxes stay purple. */
const PERCEIVED_OUTLINE = '#2DD4BF';
/** Main-thread time a scene build may take per display frame. */
const BUILD_SLICE_MS = 6;
/** The cockpit cut: the view dips to black and back over this long. */
const COCKPIT_DIP_MS = 140;
/**
 * `?gputime=1` (capture_frametimes.mjs `--gpu-time`): every frame's GPU time
 * (timestamp queries, all passes) and the loop body's CPU time land in
 * `window.__frameProbe`. Off for users: resolving queries costs a readback.
 */
const PROBE = typeof location !== 'undefined' && new URLSearchParams(location.search).has('gputime');

export type { Backend };

interface RenderStats {
  backend: Backend;
  /** The render-quality tier in force (`quality.ts`). */
  tier: Tier;
  fps: number;
  drawCalls: number;
  triangles: number;
}

/* ------------------------------------------------------------------ */
/* Renderer construction                                               */
/* ------------------------------------------------------------------ */

async function createRenderer(
  host: HTMLElement,
): Promise<{ renderer: THREE.WebGPURenderer; canvas: HTMLCanvasElement; backend: Backend }> {
  const supportsWebGPU =
    typeof navigator !== 'undefined' && 'gpu' in navigator;

  const create = async (
    forceWebGL: boolean,
    antialias: boolean,
  ): Promise<{ renderer: THREE.WebGPURenderer; canvas: HTMLCanvasElement }> => {
    const canvas = document.createElement('canvas');
    canvas.className = 'viewport-canvas';
    host.appendChild(canvas);
    const renderer = new THREE.WebGPURenderer({
      canvas,
      antialias,
      alpha: false,
      forceWebGL,
      trackTimestamp: PROBE,
    });
    try {
      await renderer.init();
    } catch (err) {
      canvas.remove();
      renderer.dispose();
      throw err;
    }
    return { renderer, canvas };
  };
  // No MSAA on the canvas: the display chain's scene pass carries its own 4x
  // (`createDisplayChain`), and a 4x canvas would only multisample the final
  // full-screen triangle -- every sample the same colour, a full-resolution
  // colour+depth buffer and resolve per frame for nothing. A CPU rasteriser
  // skips the chain and renders straight to the canvas, so it keeps MSAA.
  const attempt = async (forceWebGL: boolean) => {
    const made = await create(forceWebGL, false);
    if (!isSoftwareRenderer(made.renderer)) return made;
    made.canvas.remove();
    made.renderer.dispose();
    return create(forceWebGL, true);
  };

  if (supportsWebGPU) {
    try {
      const { renderer, canvas } = await attempt(false);
      const isWebGPU = Boolean(
        (renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend,
      );
      return { renderer, canvas, backend: isWebGPU ? 'webgpu' : 'webgl2' };
    } catch (err) {
      console.warn('[streetlab] WebGPU init failed, falling back to WebGL2', err);
    }
  }

  const { renderer, canvas } = await attempt(true);
  return { renderer, canvas, backend: 'webgl2' };
}

/**
 * A CPU rasteriser (SwiftShader, llvmpipe: what CI and a GPU-less VM get).
 * Those keep the direct render: a post chain there costs several full-screen
 * passes on the CPU and would move CI's fps and draw-count checks.
 */
function isSoftwareRenderer(renderer: THREE.WebGPURenderer): boolean {
  const backend = renderer.backend as {
    gl?: WebGL2RenderingContext;
    device?: { adapterInfo?: { vendor?: string; architecture?: string; description?: string; device?: string } };
  };
  let name = '';
  if (backend.gl) {
    const ext = backend.gl.getExtension('WEBGL_debug_renderer_info');
    name = String(backend.gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : backend.gl.RENDERER) ?? '');
  } else {
    const info = backend.device?.adapterInfo;
    name = [info?.vendor, info?.architecture, info?.description, info?.device].join(' ');
  }
  return /swiftshader|llvmpipe|software|basic render/i.test(name);
}

/** Display grade, applied in linear light before tone mapping. */
const GRADE = {
  /** Around 18% grey, so contrast neither brightens nor darkens the midtones. */
  pivot: 0.18,
  contrast: 1.12,
  saturation: 1.1,
  /** Bloom reads the emissive buffer only (lamps), never bright sky or paint. */
  bloomStrength: 0.7,
  bloomRadius: 0.35,
} as const;

interface DisplayChain {
  render(): void;
  /** Bloom on or off; off skips its passes, not just its contribution. */
  setBloom(on: boolean): void;
  /** Precompile `root`'s pipelines for the scene pass, lit by `scene`. */
  compile(root: THREE.Object3D): Promise<void>;
  /** Per-preset gain (`lighting[*].exposure`). */
  exposure: { value: number };
  dispose(): void;
}

/**
 * What the user's view gets on top of the plain render: a contrast and
 * saturation grade, and a restrained bloom fed from emissive surfaces only.
 * The detector camera and the cockpit's centre screen call
 * `renderer.render` themselves, so neither is graded: the detector must see
 * the scene the lights make, not a look chosen for people.
 */
function createDisplayChain(
  renderer: THREE.WebGPURenderer,
  scene: THREE.Scene,
  camera: THREE.Camera,
): DisplayChain {
  // Explicit: the renderer itself is created without MSAA (`createRenderer`).
  const scenePass = pass(scene, camera, { samples: 4 });
  scenePass.setMRT(mrt({ output, emissive }));
  const lit = scenePass.getTextureNode('output');
  const glow = scenePass.getTextureNode('emissive');
  const exposure = uniform(1);
  const graded = saturation(
    lit.rgb.mul(exposure).div(GRADE.pivot).max(0).pow(GRADE.contrast).mul(GRADE.pivot),
    GRADE.saturation,
  );
  const halo = bloom(glow, GRADE.bloomStrength, GRADE.bloomRadius, 0);
  const withBloom = vec4(graded.add(halo.rgb), lit.a);
  const withoutBloom = vec4(graded, lit.a);
  const pipeline = new THREE.RenderPipeline(renderer, withBloom);
  const toneMapping = renderer.toneMapping;
  const outputColorSpace = renderer.outputColorSpace;
  const compileCam = camera.clone();
  return {
    setBloom(on) {
      const next = on ? withBloom : withoutBloom;
      if (pipeline.outputNode === next) return;
      // Out of the output graph, the bloom node's mip-chain passes no longer run.
      pipeline.outputNode = next;
      pipeline.needsUpdate = true;
    },
    compile(root) {
      // Pipelines are keyed on the target they draw into. The scene pass draws
      // into a 2-attachment, half-float, 4x MSAA target, so a compile against
      // the canvas (renderer.compileAsync's default) builds pipelines the
      // first frame never uses, and that frame builds the real ones in-line:
      // most of the scene-switch hitch. Every layer and no culling, so objects
      // the old camera pose can't see, or the UI has toggled off, are covered.
      const target = renderer.getRenderTarget();
      const mrtWas = renderer.getMRT();
      const culled: THREE.Object3D[] = [];
      root.traverse((o) => {
        if (o.frustumCulled) {
          o.frustumCulled = false;
          culled.push(o);
        }
      });
      compileCam.copy(camera);
      compileCam.layers.enableAll();
      renderer.setRenderTarget(scenePass.renderTarget);
      renderer.setMRT(scenePass.getMRT());
      try {
        return renderer.compileAsync(root, compileCam, scene);
      } finally {
        // compileAsync collects objects synchronously, before its first
        // await, so the renderer's state and the culling flags can go back now.
        renderer.setRenderTarget(target);
        renderer.setMRT(mrtWas);
        for (const o of culled) o.frustumCulled = true;
      }
    },
    render() {
      try {
        pipeline.render();
      } finally {
        // RenderPipeline turns tone mapping off for its final quad and puts it
        // back only if nothing throws. Left off, the detector's next frame
        // comes out dark: docs/measurements/2026-08-22-renderer-lever.md.
        renderer.toneMapping = toneMapping;
        renderer.outputColorSpace = outputColorSpace;
      }
    },
    exposure,
    dispose() {
      halo.dispose();
      scenePass.dispose();
      pipeline.dispose();
    },
  };
}

/* ------------------------------------------------------------------ */
/* Static scene furniture                                              */
/* ------------------------------------------------------------------ */

interface SkyRig {
  mesh: THREE.Mesh;
  /** Mutated in place; the uniform node holds a reference to these. */
  skyColor: THREE.Color;
  horizonColor: THREE.Color;
  dispose(): void;
}

function createSky(): SkyRig {
  const geo = new THREE.SphereGeometry(SKY_RADIUS, 32, 16);
  const mat = new THREE.MeshBasicNodeMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    toneMapped: false,
  });
  const skyColor = new THREE.Color(lighting.midday.sky);
  const horizonColor = new THREE.Color(lighting.midday.horizon);

  // 0 at the nadir, 1 at the zenith.
  const h = positionLocal.y.div(SKY_RADIUS).mul(0.5).add(0.5);
  mat.colorNode = mix(
    uniform(horizonColor),
    uniform(skyColor),
    smoothstep(float(0.5), float(0.82), h),
  );

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'sky';
  mesh.frustumCulled = false;
  mesh.renderOrder = -100;
  return {
    mesh,
    skyColor,
    horizonColor,
    dispose() {
      geo.dispose();
      mat.dispose();
    },
  };
}

interface GroundRig {
  mesh: THREE.Mesh;
  nearColor: THREE.Color;
  farColor: THREE.Color;
  /** World XZ the colour fade is measured from; kept on the camera. */
  centre: THREE.Vector2;
  dispose(): void;
}

function createGround(): GroundRig {
  const geo = new THREE.PlaneGeometry(GROUND_SIZE, GROUND_SIZE, 1, 1);
  geo.rotateX(-Math.PI / 2);
  const mat = new THREE.MeshStandardNodeMaterial({
    roughness: 0.98,
    metalness: 0,
  });
  const nearColor = new THREE.Color('#DFE4DC');
  const farColor = new THREE.Color(lighting.midday.horizon);

  // Blend the block colour out to the horizon tint so the plane's edge never
  // reads as a hard line against the sky.
  // Measured from the camera (`centre`), not the world origin: the plane
  // follows the camera, and a scene can reach ~1 km from the origin.
  const centre = new THREE.Vector2();
  const dist = positionWorld.xz.sub(uniform(centre)).length();
  mat.colorNode = mix(
    uniform(nearColor),
    uniform(farColor),
    smoothstep(float(140), float(900), dist),
  );

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'ground';
  mesh.receiveShadow = true;
  mesh.position.y = -0.01;
  // Last among opaques: it rides with the camera, so depth sorting drew it
  // first and it shaded the whole screen before roads and blocks covered it.
  // `Less`, not the default `LessEqual`: where a far road and the plane land
  // on the same depth value, whatever was drawn first keeps the pixel, as when
  // the plane went first and the road (drawn after) won the tie.
  mesh.renderOrder = 1;
  mat.depthFunc = THREE.LessDepth;
  return {
    mesh,
    nearColor,
    farColor,
    centre,
    dispose() {
      geo.dispose();
      mat.dispose();
    },
  };
}

/** Translucent forward sensor fan, anchored to the ego. */
function createRadarCone(): { mesh: THREE.Mesh; dispose(): void } {
  const RANGE = 58;
  const HALF_FOV = Math.PI / 3.6;
  const SEGMENTS = 48;
  const positions: number[] = [0, 0, 0];
  const uvs: number[] = [0, 0.5];
  const index: number[] = [];
  for (let i = 0; i <= SEGMENTS; i++) {
    const a = -HALF_FOV + (2 * HALF_FOV * i) / SEGMENTS;
    positions.push(Math.cos(a) * RANGE, 0, -Math.sin(a) * RANGE);
    uvs.push(1, i / SEGMENTS);
    if (i > 0) index.push(0, i, i + 1);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(index);

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
  mat.colorNode = tslColor(tokens.accent);
  // Fade with range, and taper toward the edges of the arc.
  mat.opacityNode = smoothstep(float(1), float(0.05), uv().x)
    .mul(smoothstep(float(0), float(0.14), uv().y))
    .mul(smoothstep(float(1), float(0.86), uv().y))
    .mul(float(0.07));

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'radar-cone';
  mesh.position.y = 0.11;
  mesh.renderOrder = 1;
  mesh.frustumCulled = false;
  return {
    mesh,
    dispose() {
      geo.dispose();
      mat.dispose();
    },
  };
}

/* ------------------------------------------------------------------ */
/* Component                                                           */
/* ------------------------------------------------------------------ */

export function Renderer() {
  const hostRef = useRef<HTMLDivElement>(null);
  const [stats, setStats] = useState<RenderStats | null>(null);
  const [building, setBuilding] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    let disposed = false;
    let cleanup: (() => void) | null = null;

    (async () => {
      let created: Awaited<ReturnType<typeof createRenderer>>;
      try {
        created = await createRenderer(host);
      } catch (err) {
        if (!disposed) setError(String(err));
        return;
      }
      if (disposed) {
        created.canvas.remove();
        created.renderer.dispose();
        return;
      }
      // The desktop shell has no visible console, so this line is the record of
      // which path the machine actually took. It is mirrored in the on-screen
      // stats chip.
      console.info(
        `[streetlab] renderer backend: ${created.backend}` +
          (created.backend === 'webgl2' ? ' (WebGPU unavailable — fell back)' : ''),
      );
      cleanup = mount(host, created, setStats, setBuilding);
    })();

    return () => {
      disposed = true;
      cleanup?.();
    };
  }, []);

  return (
    <div className="viewport" ref={hostRef}>
      {error && (
        <div className="viewport-error" role="alert">
          <strong>3D renderer unavailable</strong>
          <span>{error}</span>
        </div>
      )}
      {building && (
        <div className="viewport-veil" role="status">
          Building scene…
        </div>
      )}
      {stats && (
        <div className="viewport-stats" title="Renderer backend, frame rate and draw calls">
          <span className={`stat-backend stat-backend--${stats.backend}`}>
            {stats.backend === 'webgpu' ? 'WebGPU' : 'WebGL2'}
          </span>
          <span>{stats.fps} fps</span>
          <span>{stats.drawCalls} draws</span>
          {stats.tier !== 'high' && <span title="Render quality lowered to hold the frame rate">{stats.tier}</span>}
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Imperative mount                                                    */
/* ------------------------------------------------------------------ */

function mount(
  host: HTMLElement,
  created: { renderer: THREE.WebGPURenderer; canvas: HTMLCanvasElement; backend: Backend },
  setStats: (s: RenderStats) => void,
  setBuilding: (b: boolean) => void,
): () => void {
  const { renderer, canvas, backend } = created;

  let tier: Tier = 'high';
  const pixelRatio = () => Math.min(2, window.devicePixelRatio || 1) * TIERS[tier].scale;
  renderer.setPixelRatio(pixelRatio());
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  const sky = createSky();
  const ground = createGround();
  const radar = createRadarCone();
  scene.add(sky.mesh, ground.mesh);

  const preset0 = lighting.midday;
  scene.fog = new THREE.Fog(new THREE.Color(preset0.horizon), 190, 780);

  const hemi = new THREE.HemisphereLight(
    new THREE.Color(preset0.sky),
    new THREE.Color(preset0.ground),
    preset0.ambient,
  );
  const sun = new THREE.DirectionalLight(
    new THREE.Color(preset0.sun),
    preset0.intensity,
  );
  sun.castShadow = true;
  sun.shadow.mapSize.set(SHADOW_MAP, SHADOW_MAP);
  sun.shadow.camera.near = 1;
  sun.shadow.camera.far = 320;
  sun.shadow.camera.left = -SHADOW_EXTENT;
  sun.shadow.camera.right = SHADOW_EXTENT;
  sun.shadow.camera.top = SHADOW_EXTENT;
  sun.shadow.camera.bottom = -SHADOW_EXTENT;
  sun.shadow.bias = -0.0008;
  sun.shadow.normalBias = 0.06;
  // Explicit, so what casts a shadow never depends on which camera rendered
  // first this frame: with only the default layer set, three copies the
  // rendering camera's mask (ShadowNode.js), and the cockpit's centre screen,
  // the detector and a toggled-off category each dropped different shadows.
  // The ego casts (a real camera on the car sees its shadow); the cabin
  // never does, it sits inside the body.
  sun.shadow.camera.layers.mask = DETECTOR_LAYER_MASK | (1 << CH.EGO);
  const sunTarget = new THREE.Object3D();
  sun.target = sunTarget;
  scene.add(hemi, sun, sunTarget);
  // The shadow camera's axes (it looks down -sunDir with +Y up); the target
  // is snapped to whole texels along them so shadow edges stop crawling as
  // the car moves.
  const sunRight = new THREE.Vector3();
  const sunUp = new THREE.Vector3();
  const Y_UP = new THREE.Vector3(0, 1, 0);

  const cam = new ChaseCamera(host.clientWidth / Math.max(1, host.clientHeight));
  const chain = isSoftwareRenderer(renderer) ? null : createDisplayChain(renderer, scene, cam.camera);

  // Render quality: `auto` lets the governor pick from frame intervals; a
  // fixed choice (Params > Quality, or `?quality=`) pins it.
  const governor = new QualityGovernor();
  let qualityMode: QualityMode = 'auto';
  const setTier = (next: Tier) => {
    if (next === tier) return;
    tier = next;
    renderer.setPixelRatio(pixelRatio());
    chain?.setBloom(TIERS[next].bloom);
  };
  // Deliberately a separate camera from `cam`: switching the user's view
  // between chase/overhead/cockpit/free must never change what perception
  // sees, nor the rate frames are emitted at.
  const detectorCamera = createDetectorCamera(scene, renderer, backend);
  // Resized to the wire's `ego.size` on the first frame (see applyFrame).
  const ego = new EgoVehicle({ length: 4.7, width: 1.9, height: 1.5 });
  // Hazards and the wire's indicator, one decision per frame for every lamp.
  const egoLights = new EgoLights();
  let lampSignal: TurnSignal = 'off';
  const fleet = new TrafficFleet();
  /** Reused every frame by `applyFrame`. */
  const emergencyIds = new Set<string>();
  const ribbon = new PathRibbon();
  const hazards = new HazardOverlay();
  // The ego and its plan are drawn on a playback clock rather than straight
  // off the newest arrival; see renderTimeline.ts for why.
  const timeline = new RenderTimeline();
  const shadowBoxes = createShadowBoxes(scene);
  const perceivedBoxes = createShadowBoxes(scene, PERCEIVED_OUTLINE, 'perceived-detections');
  ego.group.add(radar.mesh);
  // Channels, not `visible`: see layers.ts. The ego is invisible to the detector
  // (it sits inside it); the radar fan and plan ribbon are annotations.
  assignChannel(ego.group, CH.EGO);
  assignChannel(radar.mesh, CH.OVERLAY);
  assignChannel(ribbon.mesh, CH.OVERLAY);
  // A light only lights for cameras that can see its layer. The beams light
  // the road for every camera -- cockpit (no EGO channel) and the detector
  // included: at night, that is what a real camera would see.
  for (const beam of ego.beams) beam.layers.enableAll();
  // The interior rides on the body mesh, so it rolls and pitches with it.
  // Added after the EGO assignment above: it stays on its own CABIN channel.
  const cabin = new Cabin();
  ego.mesh.add(cabin.group);
  cam.setCockpitMount(cabin.eyeAnchor);
  const fsdScreen = new FsdScreen(cabin);
  scene.add(ego.group, fleet.group, ribbon.mesh, hazards.group);

  let world: World | null = null;
  let builtEpoch = -1;
  let sunDir = new THREE.Vector3(0.6, 0.8, 0.4);
  // The building chunks (one merged mesh per cell, see world.ts), reused as
  // the chase camera's occlusion geometry: a ray skips every chunk whose
  // bounding sphere it misses, so no spatial structure of its own is needed.
  // Captured once per scene build rather than looked up every frame.
  // Trees ride along: a canopy between the camera and the car hides it too.
  let blockers: THREE.Object3D[] = [];

  /* ---- store wiring (imperative, no React re-render) ---- */

  const applyLighting = (presetName: string) => {
    const preset =
      lighting[(presetName as LightingPreset) in lighting
        ? (presetName as LightingPreset)
        : 'midday'];
    sky.skyColor.set(preset.sky);
    sky.horizonColor.set(preset.horizon);
    ground.farColor.set(preset.horizon);
    (scene.fog as THREE.Fog).color.set(preset.horizon);
    hemi.color.set(preset.sky);
    hemi.groundColor.set(preset.ground);
    hemi.intensity = preset.ambient;
    ego.setReflections(preset.ambient / lighting.midday.ambient);
    sun.color.set(preset.sun);
    sun.intensity = preset.intensity;
    if (chain) chain.exposure.value = preset.exposure;
    sunDir = new THREE.Vector3(
      Math.cos(preset.azim) * Math.cos(preset.elev),
      Math.sin(preset.elev),
      Math.sin(preset.azim) * Math.cos(preset.elev),
    ).normalize();
    sunRight.crossVectors(Y_UP, sunDir).normalize();
    sunUp.crossVectors(sunDir, sunRight);
  };

  const applyLayers = (layers: Record<LayerKey, boolean>) => {
    // World categories: hidden from the user's camera only. The traffic fleet
    // is world geometry too, so no toggle touches it -- `detections` governs
    // the annotations drawn over it.
    applyMainLayers(cam.camera, layers, cameraView);
    hazards.setVisible(layers.detections);
    hazards.setLabelsVisible(layers.labels);
    shadowBoxes.setVisible(layers.detections);
    perceivedBoxes.setVisible(layers.detections);
    ribbon.setVisible(layers.plan_path);
    radar.mesh.visible = layers.radar_cone;
  };

  const applyParams = (params: Record<string, unknown>) => {
    ribbon.setOpacity(Number(params.plan_opacity ?? 0.55));
    hazards.setLabelScale(Number(params.label_scale ?? 1));
    hazards.setAccent(String(params.hazard_color ?? tokens.warn));
    applyLighting(String(params.time_of_day ?? 'midday'));
    ego.setHeadlights(headlightsOn(params));
    const mode = String(params.render_quality ?? 'auto') as QualityMode;
    if (mode !== qualityMode) {
      qualityMode = mode;
      if (mode === 'auto') {
        governor.tier = tier;
        governor.settle();
      } else {
        setTier(mode);
      }
    }
  };

  let ground_: HeightFn | null = null;

  /**
   * A scene switch is built a slice per display frame (`stepBuild`) and its
   * shaders compiled off the frame loop, while the previous world stays on
   * screen under a veil; then swapped in whole. One long synchronous build
   * froze the view for 0.7-2 s (docs/measurements/2026-11-23-render-baseline.md).
   */
  let pending: {
    epoch: number;
    scene: SceneDescription;
    steps: Generator<void, World, void>;
    /** Set once the build is done and its shaders are compiling. */
    built: World | null;
  } | null = null;

  const rebuildWorld = (state: SimStoreState) => {
    if (!state.scene || state.sceneEpoch === builtEpoch || state.sceneEpoch === pending?.epoch) return;
    cancelBuild();
    governor.settle();
    pending = { epoch: state.sceneEpoch, scene: state.scene, steps: buildWorldSteps(state.scene), built: null };
    setBuilding(true);
  };

  /** A newer scene supersedes the one being built: drop everything it made. */
  const cancelBuild = () => {
    if (!pending) return;
    if (pending.built) pending.built.dispose();
    else pending.steps.return(undefined as never);
    pending = null;
  };

  const stepBuild = () => {
    const job = pending;
    if (!job || job.built) return;
    const until = performance.now() + BUILD_SLICE_MS;
    for (;;) {
      const r = job.steps.next();
      if (r.done) {
        job.built = r.value;
        // Compile against the live scene (its lights decide the shader
        // variants), then swap. A failed compile still swaps: the first
        // render compiles synchronously, as before.
        const swapIn = () => {
          if (pending === job) swapWorld(job);
        };
        (chain ? chain.compile(job.built.root) : renderer.compileAsync(job.built.root, cam.camera, scene)).then(
          swapIn,
          swapIn,
        );
        return;
      }
      if (performance.now() >= until) return;
    }
  };

  const swapWorld = (job: { epoch: number; scene: SceneDescription; built: World | null }) => {
    pending = null;
    setBuilding(false);
    world?.dispose();
    if (world) scene.remove(world.root);
    world = job.built!;
    scene.add(world.root);
    // Everything that moves over the ground asks the world where it is. On a
    // flat scene that is null and nothing changes; on a hilly one the flat
    // backdrop plane drops below the lowest ground, so it can never cover it.
    ground_ = job.scene.terrain ? world.heightAt : null;
    ground.mesh.position.y = Math.min(-0.01, world.groundMin - 1);
    cam.setGround(ground_);
    const built = world;
    cam.setSurface((x, y, heading) => {
      const g = built.groundFor(heading);
      return g ? g(x, y) : 0;
    });
    builtEpoch = job.epoch;
    // A new world means the previous frames describe a different place;
    // nothing in them is worth interpolating from.
    timeline.reset();
    blockers = ['buildings', 'trees']
      .map((n) => world!.root.getObjectByName(n))
      .filter((o): o is THREE.Object3D => !!o);
    applyLayers(useSimStore.getState().layers);
    cameraReset = true;
  };

  let cameraReset = true;
  let cameraView: CameraView = useSimStore.getState().cameraView;

  // Subscribed rather than read off `frameBus.latest` in the loop: the
  // timeline interpolates between frames, so it needs every frame the wire
  // delivers. A display slower than the stream (or a backgrounded window,
  // where rAF stops entirely) would otherwise skip some.
  const unsubscribeFrames = frameBus.subscribe((frame) => timeline.push(frame));
  // A remount (StrictMode, an HMR reload) arrives with the bus already
  // holding a frame that will never be published again; without this the
  // viewport would sit empty until the next one.
  if (frameBus.latest) timeline.push(frameBus.latest);

  const unsubscribe = useSimStore.subscribe((state, prev) => {
    if (state.sceneEpoch !== prev.sceneEpoch) rebuildWorld(state);
    if (state.layers !== prev.layers) applyLayers(state.layers);
    if (state.params !== prev.params) applyParams(state.params);
    if (state.cameraView !== prev.cameraView) {
      if ((state.cameraView === 'cockpit') !== (prev.cameraView === 'cockpit')) dipToBlack();
      cameraView = state.cameraView;
      applyLayers(state.layers);
    }
  });

  {
    const s = useSimStore.getState();
    rebuildWorld(s);
    applyParams(s.params);
    applyLayers(s.layers);
  }

  // Into or out of the cabin is a cut, not a move: the cabin is modelled for
  // the eye point only, so flying the camera there would pass through its
  // shell. A brief dip to black hides the jump.
  const dipToBlack = () => {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;
    canvas.animate?.([{ filter: 'brightness(0)' }, { filter: 'brightness(1)' }], {
      duration: COCKPIT_DIP_MS,
      easing: 'ease-out',
    });
  };

  /* ---- resize ---- */

  const resize = () => {
    const w = Math.max(1, host.clientWidth);
    const h = Math.max(1, host.clientHeight);
    // Re-read: the window can move to a display with another scale factor.
    if (renderer.getPixelRatio() !== pixelRatio()) renderer.setPixelRatio(pixelRatio());
    renderer.setSize(w, h, false);
    cam.setAspect(w / h);
  };
  resize();
  const ro = new ResizeObserver(resize);
  ro.observe(host);
  // A scale change alone (dragged to another monitor) resizes nothing, so
  // the observer never fires; this query does, once per change.
  let dprQuery: MediaQueryList | null = null;
  const onDprChange = () => {
    resize();
    watchDpr();
  };
  const watchDpr = () => {
    dprQuery?.removeEventListener('change', onDprChange);
    dprQuery = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
    dprQuery.addEventListener('change', onDprChange);
  };
  watchDpr();

  /* ---- free-view pointer input ---- */

  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  const onPointerDown = (e: PointerEvent) => {
    if (cameraView !== 'free') return;
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  };
  const onPointerMove = (e: PointerEvent) => {
    if (!dragging) return;
    cam.orbit(e.clientX - lastX, e.clientY - lastY);
    lastX = e.clientX;
    lastY = e.clientY;
  };
  const onPointerUp = (e: PointerEvent) => {
    dragging = false;
    if (canvas.hasPointerCapture(e.pointerId)) {
      canvas.releasePointerCapture(e.pointerId);
    }
  };
  const onWheel = (e: WheelEvent) => {
    if (cameraView !== 'free') return;
    e.preventDefault();
    cam.zoom(e.deltaY);
  };
  canvas.addEventListener('pointerdown', onPointerDown);
  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerup', onPointerUp);
  canvas.addEventListener('pointercancel', onPointerUp);
  canvas.addEventListener('wheel', onWheel, { passive: false });

  /* ---- animation loop ---- */

  let lastTime = performance.now();
  let fpsAccum = 0;
  let fpsFrames = 0;
  let lastStatsAt = lastTime;
  let lastSeq = -1;

  // Detector-camera throttle. Accumulated (not reset to zero) so a slow or
  // variable display frame time doesn't drift the emitted rate away from the
  // fixed ~10 Hz — the same accumulator pattern MockSim uses for its own
  // fixed-rate loop, just against wall-clock dt instead of a fixed DT.
  let sinceCaptureMs = 0;
  let captureSeq = 0;

  // `frame` is the newest arrival; `sample.next` is the frame the playback
  // clock is heading for. Everything drawn in the world reads the sample, so
  // traffic, its outlines and its hazard boxes sit on the ego's clock.
  const applyFrame = (frame: StateUpdate, sample: RenderSample, dt: number) => {
    const { prev, next, u } = sample;
    ego.setSize(next.ego.size);
    const egoGround = world ? world.groundFor(sample.pose.heading) : ground_;
    ego.setPose(sample.pose, egoGround);
    ego.setAttitude(sample.steering_angle, sample.accel_mps2, dt);
    // The attention stop keeps the hazards on until the driver takes over.
    egoLights.force(useSimStore.getState().attention.stage === 'stopping');
    // The newest arrival, not `next`: this latch reads the event stream, and
    // events ride whichever frame was sent -- including a same-`t` re-send
    // the timeline drops as a duplicate.
    lampSignal = egoLights.update(frame);
    ego.update(
      sample.speed_mps,
      sample.steering_angle,
      next.ego.brake,
      lampSignal,
      performance.now() / 1000,
      dt,
    );
    if (cameraView === 'cockpit') {
      cabin.update(
        sample.steering_angle,
        sample.accel_mps2,
        sample.speed_mps,
        lampSignal,
        performance.now() / 1000,
        dt,
      );
    }
    fleet.update(next.world_agents, world ? world.groundFor : null, prev.world_agents, u);
    emergencyIds.clear();
    for (const d of next.detections) if (d.emergency) emergencyIds.add(d.id);
    fleet.setEmergency(emergencyIds, performance.now() / 1000);
    ribbon.update(sample.plan, ground_);
    ribbon.setIntent(next.plan.maneuver);
    hazards.update(next.detections, cam.camera, ground_, prev.detections, u);
    shadowBoxes.update(next.detections_shadow, ground_, prev.detections_shadow, u);
    perceivedBoxes.update(next.detections, ground_, prev.detections, u);
    world?.updateSignals(next.signals, next.t);

    // Keep the shadow frustum centred on the car so a 160 m box is enough.
    const tp = sunTarget.position.set(
      sample.pose.x,
      egoGround ? egoGround(sample.pose.x, sample.pose.y) : 0,
      -sample.pose.y,
    );
    const a = tp.dot(sunRight);
    const b = tp.dot(sunUp);
    tp.addScaledVector(sunRight, Math.round(a / SHADOW_TEXEL) * SHADOW_TEXEL - a);
    tp.addScaledVector(sunUp, Math.round(b / SHADOW_TEXEL) * SHADOW_TEXEL - b);
    sun.position.copy(sunTarget.position).addScaledVector(sunDir, 150);
  };

  type Probe = { cpu: number[]; gpu: number[] };
  const probe: Probe | null = PROBE
    ? ((window as unknown as { __frameProbe: Probe }).__frameProbe = { cpu: [], gpu: [] })
    : null;
  renderer.setAnimationLoop(() => {
    const now = performance.now();
    const intervalMs = now - lastTime;
    const dt = Math.min(0.1, intervalMs / 1000);
    lastTime = now;
    // Judged from display intervals; a build or compile in flight is not steady cost.
    if (qualityMode === 'auto') {
      if (pending) governor.settle();
      setTier(governor.frame(intervalMs));
    }

    stepBuild();
    timeline.advance(dt);
    const frame = frameBus.latest;
    const sample = timeline.sample();
    if (frame && sample) {
      if (cameraReset) {
        cam.reset(sample.pose, blockers);
        cameraReset = false;
      }
      // Re-run scene-graph updates every display frame even if the simulator
      // has not produced a new one: the playback clock has moved and damping
      // still has work to do.
      applyFrame(frame, sample, dt);
      // The camera follows the pose that is actually on screen. Chasing the
      // raw wire pose instead would put the two on different clocks again,
      // which is the whole defect this exists to avoid.
      cam.update(sample.pose, sample.speed_mps, cameraView, dt, blockers);
      // Sky and ground ride with the camera. Both were fixed at the origin
      // with a 900 m dome and a 3 km plane, but Nob Hill's roads reach 987 m
      // out and a trip can span 4 km: past the dome's edge the camera sat
      // outside the sky, and the ground's horizon fade was measured from the
      // wrong place.
      const cp = cam.camera.position;
      sky.mesh.position.copy(cp);
      ground.mesh.position.x = cp.x;
      ground.mesh.position.z = cp.z;
      ground.centre.set(cp.x, cp.z);
      lastSeq = frame.seq;
    }

    // The renderer has one render-target slot shared between the visible
    // canvas and the detector camera's offscreen buffer. `capture()` switches
    // it, renders, and restores it as early as it can — but the only thing
    // that makes it *impossible* (not just unlikely) for this call to draw
    // into the wrong place is checking `renderTargetBusy()` first, every
    // tick, rather than trusting that a capture never outlives one frame. See
    // detectorCamera.ts's `capture()` for the timing this is guarding.
    if (!detectorCamera.renderTargetBusy()) {
      // The centre screen's view first, so this tick's main render shows it.
      // Same slot, same gate; synchronous and restored before it returns.
      if (frame && cameraView === 'cockpit') {
        fsdScreen.update(renderer, scene, ego.group, frame, lampSignal, now / 1000, dt);
      }
      if (chain) chain.render();
      else renderer.render(scene, cam.camera);
    }

    // Gated on `perception.pipeline`, not just `frame` — and not on
    // `perception !== null` either, since noisy truth sends stats with no
    // ML pipeline behind them (`hasPipeline` in simStore.ts). Without this
    // gate every user with no pipeline (plain `streetlab serve`, the hosted
    // deployment) still pays for an extra offscreen render, GPU readback, flip,
    // JPEG encode and ~0.5 MB/s over the socket, all of which `_ingest_frame`
    // (ws_server.py) discards the instant it arrives because there is no
    // pipeline to hand it to.
    // Not mid-switch: the old world is still on screen, and a detector frame
    // of it posed in the new scene's coordinates would be garbage to score.
    if (frame && !pending && hasPipeline(useSimStore.getState().perception)) {
      // Detector capture: driven off the ego pose directly, never off `cam`
      // (the user's view camera) or `cameraView`, so this is unaffected by
      // which view the user has selected. Triggered only after the main
      // render above — issuing it first would let this same tick's own
      // target switch race that render, which is exactly the bug this
      // ordering (plus the renderTargetBusy() gate above) exists to prevent.
      sinceCaptureMs += dt * 1000;
      if (sinceCaptureMs >= DETECTOR_FRAME.intervalMs) {
        sinceCaptureMs -= DETECTOR_FRAME.intervalMs;
        detectorCamera.update({
          x: frame.ego.pose.x,
          // Three.js is Y-up with +z south; the wire pose is +y north. See
          // detectorCamera.ts's own conversion, and the identical z = -y used
          // for the sun target above.
          z: -frame.ego.pose.y,
          heading: frame.ego.pose.heading,
          ground: ((g) => (g ? g(frame.ego.pose.x, frame.ego.pose.y) : 0))(
            world ? world.groundFor(frame.ego.pose.heading) : ground_,
          ),
        });
        const capturedAtT = frame.t;
        const seq = captureSeq++;
        void detectorCamera
          .capture()
          .then((captured) => {
            if (!captured) return;
            useSimStore.getState().send({
              cmd: 'camera_frame',
              seq,
              t: capturedAtT,
              width: DETECTOR_FRAME.width,
              height: DETECTOR_FRAME.height,
              format: 'jpeg',
              data: captured.data,
              camera: captured.camera,
            });
          })
          .catch((err) => {
            // GPU readback can fail transiently (e.g. context loss); never let
            // that become an unhandled rejection that takes down the loop.
            console.warn('[streetlab] detector camera capture failed', err);
          });
      }
    }

    if (probe) {
      probe.cpu.push(performance.now() - now);
      void renderer.resolveTimestampsAsync('render').then((ms) => {
        if (ms != null) probe.gpu.push(ms);
      });
    }

    fpsFrames++;
    fpsAccum += dt;
    if (now - lastStatsAt > 500) {
      const fps = Math.round(fpsFrames / Math.max(1e-3, fpsAccum));
      setStats({
        backend,
        tier,
        fps,
        drawCalls: renderer.info.render.drawCalls,
        triangles: renderer.info.render.triangles,
      });
      perfMetrics.reportFps(fps);
      fpsFrames = 0;
      fpsAccum = 0;
      lastStatsAt = now;
    }
  });

  void lastSeq;

  return () => {
    renderer.setAnimationLoop(null);
    unsubscribeFrames();
    unsubscribe();
    ro.disconnect();
    dprQuery?.removeEventListener('change', onDprChange);
    chain?.dispose();
    canvas.removeEventListener('pointerdown', onPointerDown);
    canvas.removeEventListener('pointermove', onPointerMove);
    canvas.removeEventListener('pointerup', onPointerUp);
    canvas.removeEventListener('pointercancel', onPointerUp);
    canvas.removeEventListener('wheel', onWheel);
    cancelBuild();
    world?.dispose();
    ego.dispose();
    cabin.dispose();
    fsdScreen.dispose();
    fleet.dispose();
    ribbon.dispose();
    hazards.dispose();
    shadowBoxes.dispose();
    perceivedBoxes.dispose();
    sky.dispose();
    ground.dispose();
    radar.dispose();
    detectorCamera.dispose();
    renderer.dispose();
    canvas.remove();
  };
}
