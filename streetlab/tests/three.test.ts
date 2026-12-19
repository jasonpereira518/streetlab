// @vitest-environment jsdom
/**
 * Scene-graph tests. None of these need a GPU: geometry, transforms, pooling
 * and visibility are all CPU-side, so they run headless and deterministically.
 */
import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import * as THREE from 'three/webgpu';
import { MockSim } from '../src/net/mockServer';
import { buildWorld } from '../src/three/world';
import { HazardOverlay } from '../src/three/hazardOverlay';
import { PathRibbon } from '../src/three/pathRibbon';
import { ChaseCamera } from '../src/three/chaseCam';
import { TrafficFleet } from '../src/three/agents';
import { RenderTimeline } from '../src/three/renderTimeline';
import { createShadowBoxes } from '../src/three/shadowBoxes';
import { CH, applyMainLayers, assignChannel } from '../src/three/layers';
import { EgoVehicle } from '../src/three/ego';
import { Polyline, subtractIntervals, worldToThree } from '../src/three/meshBuilder';
import type { Detection, LayerKey, StateUpdate } from '../src/schema';
import { LAYER_KEYS } from '../src/schema';

/** Objects that would each cost at least one draw call. */
function drawables(root: THREE.Object3D): THREE.Object3D[] {
  const out: THREE.Object3D[] = [];
  root.traverse((o) => {
    if ((o as THREE.Mesh).isMesh || (o as THREE.Sprite).isSprite) out.push(o);
  });
  return out;
}

function frameWithHazard(): { frame: StateUpdate; hazard: Detection } {
  const sim = new MockSim();
  sim.apply({ id: 'h', cmd: 'inject_hazard', kind: 'cutin' });
  for (let i = 0; i < 60 * 30; i++) {
    sim.step();
    const f = sim.frame();
    const hazard = f.detections.find((d) => d.hazard);
    if (hazard) return { frame: f, hazard };
  }
  throw new Error('mock never produced a hazard');
}

/* ------------------------------------------------------------------ */

describe('coordinate mapping', () => {
  it('sends world +y (north) to three -z', () => {
    expect(worldToThree(3, 5, 1)).toEqual([3, 1, -5]);
  });
});

describe('meshBuilder helpers', () => {
  it('subtracts intersection holes from a road span', () => {
    expect(subtractIntervals(100, [{ from: 40, to: 60 }])).toEqual([
      { from: 0, to: 40 },
      { from: 60, to: 100 },
    ]);
    // Overlapping holes merge rather than producing negative spans.
    expect(subtractIntervals(100, [
      { from: 10, to: 50 },
      { from: 40, to: 70 },
    ])).toEqual([
      { from: 0, to: 10 },
      { from: 70, to: 100 },
    ]);
  });

  it('offsets a polyline to the left of travel', () => {
    const line = new Polyline([
      [0, 0],
      [10, 0],
    ]);
    expect(line.length).toBe(10);
    expect(line.offsetAt(5, 2)).toEqual([5, 2]);
    expect(line.offsetAt(5, -2)).toEqual([5, -2]);
  });
});

/** Highest y in a named merged mesh, or null if it is absent. */
function peakY(world: ReturnType<typeof buildWorld>, name: string): number | null {
  const mesh = world.root.getObjectByName(name) as THREE.Mesh | undefined;
  if (!mesh?.geometry) return null;
  const pos = mesh.geometry.getAttribute('position');
  let top = -Infinity;
  for (let i = 0; i < pos.count; i++) top = Math.max(top, pos.getY(i));
  return top;
}

describe('the road surface stack stays under the overlays', () => {
  /**
   * Regression pin for the defect that made the plan ribbon invisible.
   *
   * Roads were staggered by `Y.road + i * 0.0009` — the road's own INDEX. That
   * is fine on the six-road synthetic grid and wrong on real map data: Nob Hill
   * has 264 roads, so the last sat 0.2567 m up and rendered over the lane
   * markings (0.05 m), the crosswalks (0.055 m), the kerbs (0.16 m) and the
   * plan ribbon alike. Nothing caught it, because every test scene was small
   * enough for the bug to stay invisible.
   *
   * A 400-road scene is the cheapest way to state the invariant that actually
   * matters: the band is bounded, however large the extract.
   */
  const many = (() => {
    const base = new MockSim().scene;
    const roads = Array.from({ length: 400 }, (_, i) => ({
      ...base.roads[0],
      id: `r${i}`,
      // A fan through a shared origin, so they genuinely cross each other.
      centerline: [
        [0, 0],
        [Math.cos((i * Math.PI) / 37) * 300, Math.sin((i * Math.PI) / 37) * 300],
      ] as [number, number][],
    }));
    return buildWorld({ ...base, roads } as never);
  })();

  it('keeps every road surface below the lane markings', () => {
    expect(peakY(many, 'roads') as number).toBeLessThan(peakY(many, 'lane-markings') as number);
  });

  it('keeps every road surface below the plan ribbon', () => {
    const ribbon = new PathRibbon();
    ribbon.update([
      [0, 0],
      [10, 0],
    ]);
    const rideHeight = (
      ribbon.mesh.geometry.getAttribute('position') as THREE.BufferAttribute
    ).getY(0);
    expect(peakY(many, 'roads') as number).toBeLessThan(rideHeight);
    ribbon.dispose();
  });

  it('bounds the band however many roads there are', () => {
    const small = buildWorld(new MockSim().scene);
    // 400 roads must stack no higher than a handful do — that is the point.
    expect((peakY(many, 'roads') as number) - (peakY(small, 'roads') as number)).toBeLessThan(0.01);
  });
});

describe('the driven line', () => {
  const world = buildWorld(new MockSim().scene);

  it('is laid down wherever the scene carries a reference path', () => {
    expect(new MockSim().scene.reference_path.length).toBeGreaterThan(50);
    expect(world.root.getObjectByName('reference-path')).toBeTruthy();
  });

  it('sits above the lane markings but below the kerbs', () => {
    const ref = peakY(world, 'reference-path') as number;
    expect(ref).toBeGreaterThan(peakY(world, 'lane-markings') as number);
    // 0.16 m is SIDEWALK_H: painted on the road, not up the kerb.
    expect(ref).toBeLessThan(0.16);
  });

  it('is skipped entirely when the scene carries no path', () => {
    const base = new MockSim().scene;
    const bare = buildWorld({ ...base, reference_path: [] } as never);
    expect(bare.root.getObjectByName('reference-path')).toBeFalsy();
  });

  it('follows the filleted route rather than cutting its corners', () => {
    const path = new MockSim().scene.reference_path;
    // A rectangle loop with 10 m fillets: no sample may sit at the bare corner
    // of the block, which is what a vertex list would have produced.
    expect(
      path.filter(([x, y]) => Math.abs(x - 5.4) < 0.5 && Math.abs(y - 5.4) < 0.5),
    ).toHaveLength(0);
    let maxTurn = 0;
    for (let i = 2; i < path.length; i++) {
      const a = Math.atan2(path[i - 1][1] - path[i - 2][1], path[i - 1][0] - path[i - 2][0]);
      const b = Math.atan2(path[i][1] - path[i - 1][1], path[i][0] - path[i - 1][0]);
      let d = Math.abs(b - a);
      if (d > Math.PI) d = 2 * Math.PI - d;
      maxTurn = Math.max(maxTurn, d);
    }
    expect(maxTurn).toBeLessThan(Math.PI / 6);
  });
});

describe('buildWorld', () => {
  const scene = new MockSim().scene;
  const world = buildWorld(scene);

  it('stays inside the draw-call budget', () => {
    const objects = drawables(world.root);
    expect(objects.length).toBeGreaterThan(10);
    expect(objects.length).toBeLessThan(150);
  });

  it('merges the whole city into a handful of buffers', () => {
    const named = new Set<string>();
    world.root.traverse((o) => {
      if (o.name) named.add(o.name);
    });
    for (const name of ['roads', 'sidewalks', 'lane-markings', 'crosswalks', 'buildings', 'trees']) {
      expect(named.has(name), `missing ${name}`).toBe(true);
    }
  });

  it('instances the repeated furniture', () => {
    const instanced = drawables(world.root).filter(
      (o) => (o as THREE.InstancedMesh).isInstancedMesh,
    );
    expect(instanced.length).toBeGreaterThan(3);
    const trees = instanced.find((o) => (o as THREE.InstancedMesh).count === scene.trees.length);
    expect(trees).toBeTruthy();
  });

  it('puts a toggleable layer on its own channel, leaving the rest on WORLD', () => {
    const buildings = world.root.getObjectByName('buildings')!;
    const roads = world.root.getObjectByName('roads')!;
    expect(buildings.layers.mask).toBe(1 << CH.BUILDINGS);
    expect(roads.layers.mask).toBe(1 << CH.WORLD);
  });

  it('lights the signal head that matches the reported phase', () => {
    const group = world.root.getObjectByName('traffic-lights')!;
    // One lit-lens mesh per phase colour; poles, arms, housings and the
    // unlit lenses are separate meshes.
    const lamps = group.children.filter((c) => c.name.startsWith('signal-lamp-')) as THREE.InstancedMesh[];
    expect(lamps).toHaveLength(3);
    const first = scene.traffic_lights[0];

    /**
     * How many of the three lamps on head 0 are scaled up (i.e. lit). Read from
     * the matrix elements rather than `decompose`, which reports a scale of 1
     * for the zero-determinant matrix used to hide an instance.
     */
    const litCount = () => {
      let n = 0;
      const m = new THREE.Matrix4();
      for (const lamp of lamps) {
        lamp.getMatrixAt(0, m);
        const e = m.elements;
        const rowLen = Math.hypot(e[0], e[1], e[2]);
        if (rowLen > 0.5) n++;
      }
      return n;
    };

    world.updateSignals([{ id: first.id, phase: 'off', time_to_change_s: null }], 0);
    expect(litCount()).toBe(0);
    world.updateSignals([{ id: first.id, phase: 'green', time_to_change_s: 4 }], 0);
    expect(litCount()).toBe(1);
    world.updateSignals([{ id: first.id, phase: 'red', time_to_change_s: 4 }], 0);
    expect(litCount()).toBe(1);
  });
});

describe('HazardOverlay', () => {
  it('draws an orange box and a label for each hazard', () => {
    const overlay = new HazardOverlay();
    const camera = new THREE.PerspectiveCamera(52, 16 / 9, 0.3, 1000);
    camera.position.set(0, 3, 20);
    const { frame, hazard } = frameWithHazard();

    overlay.update(frame.detections, camera);

    const boxes = overlay.group.children.filter(
      (c) => (c as THREE.Mesh).isMesh && c.visible,
    ) as THREE.Mesh[];
    const sprites = overlay.group.children.filter(
      (c) => (c as THREE.Sprite).isSprite && c.visible,
    ) as THREE.Sprite[];

    expect(boxes).toHaveLength(1);
    expect(sprites).toHaveLength(1);

    // Box wraps the detection, in three.js coordinates, with a little padding.
    expect(boxes[0].position.x).toBeCloseTo(hazard.pose.x, 5);
    expect(boxes[0].position.z).toBeCloseTo(-hazard.pose.y, 5);
    expect(boxes[0].rotation.y).toBeCloseTo(hazard.pose.heading, 5);
    expect(boxes[0].scale.x).toBeGreaterThan(hazard.size.length);
    expect(boxes[0].scale.x).toBeLessThan(hazard.size.length + 1);

    // Label sits above the roof and carries a texture.
    expect(sprites[0].position.y).toBeGreaterThan(hazard.size.height);
    const mat = sprites[0].material as THREE.SpriteNodeMaterial;
    expect(mat.map).toBeTruthy();

    overlay.dispose();
  });

  it('hides everything when there is no hazard', () => {
    const overlay = new HazardOverlay();
    const camera = new THREE.PerspectiveCamera();
    const { frame } = frameWithHazard();

    overlay.update(frame.detections, camera);
    overlay.update(
      frame.detections.map((d) => ({ ...d, hazard: false })),
      camera,
    );
    expect(overlay.group.children.every((c) => !c.visible)).toBe(true);
    overlay.dispose();
  });

  it('keeps labels a constant size on screen as distance changes', () => {
    const overlay = new HazardOverlay();
    const camera = new THREE.PerspectiveCamera(52, 16 / 9, 0.3, 1000);
    const { frame, hazard } = frameWithHazard();

    camera.position.set(hazard.pose.x, 3, -hazard.pose.y + 10);
    overlay.update(frame.detections, camera);
    const near = (overlay.group.children.find((c) => (c as THREE.Sprite).isSprite) as THREE.Sprite).scale.y;

    camera.position.set(hazard.pose.x, 3, -hazard.pose.y + 60);
    overlay.update(frame.detections, camera);
    const far = (overlay.group.children.find((c) => (c as THREE.Sprite).isSprite) as THREE.Sprite).scale.y;

    // Six times the distance means roughly six times the world size.
    expect(far / near).toBeGreaterThan(3);
    overlay.dispose();
  });

  it('reuses label textures instead of rebuilding them every frame', () => {
    const overlay = new HazardOverlay();
    const camera = new THREE.PerspectiveCamera();
    const { frame, hazard } = frameWithHazard();

    const seen = new Set<unknown>();
    const record = () => {
      const sprite = overlay.group.children.find(
        (c) => (c as THREE.Sprite).isSprite,
      ) as THREE.Sprite;
      seen.add((sprite.material as THREE.SpriteNodeMaterial).map);
    };

    // TTC drifts continuously; the label must not be re-rasterised per frame.
    // Over 61 frames the 0.5 s quantiser can only cross a bucket boundary once,
    // so at most three distinct plates exist (the initial one plus two buckets).
    overlay.update(frame.detections, camera);
    record();
    for (let i = 1; i <= 60; i++) {
      const nudged = frame.detections.map((d) =>
        d.id === hazard.id ? { ...d, ttc_s: (hazard.ttc_s ?? 3) + i * 0.005 } : d,
      );
      overlay.update(nudged, camera);
      record();
    }
    expect(seen.size).toBeLessThanOrEqual(3);
    overlay.dispose();
  });
});

describe('PathRibbon', () => {
  it('lays a flat strip along the plan polyline', () => {
    const ribbon = new PathRibbon();
    const sim = new MockSim();
    for (let i = 0; i < 200; i++) sim.step();
    const frame = sim.frame();

    ribbon.update(frame.plan.polyline);
    expect(ribbon.mesh.visible).toBe(true);
    expect(ribbon.pointCount).toBe(frame.plan.polyline.length);

    const pos = ribbon.mesh.geometry.attributes.position as THREE.BufferAttribute;
    const n = frame.plan.polyline.length;
    for (let i = 0; i < n; i++) {
      // Both rails hug the ground at one constant height.
      expect(pos.getY(i * 2)).toBeCloseTo(pos.getY(0), 6);
      expect(pos.getY(i * 2 + 1)).toBeCloseTo(pos.getY(0), 6);
      // And straddle the centreline symmetrically.
      const [wx, wy] = frame.plan.polyline[i];
      const midX = (pos.getX(i * 2) + pos.getX(i * 2 + 1)) / 2;
      const midZ = (pos.getZ(i * 2) + pos.getZ(i * 2 + 1)) / 2;
      expect(midX).toBeCloseTo(wx, 4);
      expect(midZ).toBeCloseTo(-wy, 4);
    }
    // Clears the road AND the 0.16 m kerb it crosses on turns — being buried
    // under both is what made the plan invisible on real OSM scenes.
    expect(pos.getY(0)).toBeGreaterThan(0.16);
    expect(pos.getY(0)).toBeLessThan(0.5);

    ribbon.dispose();
  });

  it('goes dark for a degenerate plan and comes back', () => {
    const ribbon = new PathRibbon();
    ribbon.update([[0, 0]]);
    expect(ribbon.mesh.visible).toBe(false);
    ribbon.update([
      [0, 0],
      [10, 0],
      [20, 0],
    ]);
    expect(ribbon.mesh.visible).toBe(true);
    ribbon.setVisible(false);
    expect(ribbon.mesh.visible).toBe(false);
    ribbon.dispose();
  });
});

/** Every UI layer on: what the main camera sees by default (`Renderer.tsx`). */
const ALL_LAYERS_ON = Object.fromEntries(LAYER_KEYS.map((k) => [k, true])) as Record<LayerKey, boolean>;

describe('ChaseCamera', () => {
  const pose = (x: number, y: number, heading: number) => ({ x, y, heading });

  it('pulls in for a wall on its own layer channel, unless that layer is off', () => {
    // Buildings and trees moved to their own THREE.Layers channels so the UI
    // can hide them from the main camera alone. The occlusion ray kept
    // Raycaster's default mask -- layer 0 only -- and stopped seeing either.
    const wall = new THREE.Mesh(new THREE.BoxGeometry(20, 10, 0.5), new THREE.MeshBasicMaterial());
    wall.position.set(0, 5, 4); // 4 m behind a car facing north (+z is south)
    assignChannel(wall, CH.BUILDINGS);
    wall.updateMatrixWorld(true);
    const settle = (buildingsOn: boolean) => {
      const cam = new ChaseCamera(16 / 9);
      applyMainLayers(cam.camera, { ...ALL_LAYERS_ON, buildings: buildingsOn });
      const p = pose(0, 0, Math.PI / 2);
      cam.reset(p, [wall]);
      for (let i = 0; i < 300; i++) cam.update(p, 12, 'chase', 1 / 60, [wall]);
      return cam.camera.position.z;
    };
    expect(settle(true)).toBeLessThan(4);
    expect(settle(false)).toBeGreaterThan(6);
  });

  it('settles behind the ego and looks ahead of it', () => {
    const cam = new ChaseCamera(16 / 9);
    // Ego heading north (+y world) at the origin.
    const p = pose(0, 0, Math.PI / 2);
    cam.reset(p);
    for (let i = 0; i < 240; i++) cam.update(p, 12, 'chase', 1 / 60);

    // North is -z in three.js, so "behind" the car is +z.
    expect(cam.camera.position.z).toBeGreaterThan(6);
    expect(Math.abs(cam.camera.position.x)).toBeLessThan(0.5);
    expect(cam.camera.position.y).toBeGreaterThan(2.5);

    // The camera faces roughly -z, i.e. the direction of travel.
    const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(cam.camera.quaternion);
    expect(forward.z).toBeLessThan(-0.8);
  });

  it('trails smoothly through a turn instead of snapping', () => {
    const cam = new ChaseCamera(16 / 9);
    cam.reset(pose(0, 0, 0));
    let prev = cam.camera.position.clone();
    let maxStep = 0;
    for (let i = 0; i < 300; i++) {
      // Drive a quarter circle of radius 20 at 10 m/s.
      const t = i / 60;
      const a = (10 * t) / 20;
      cam.update(pose(Math.sin(a) * 20, 20 - Math.cos(a) * 20, a), 10, 'chase', 1 / 60);
      maxStep = Math.max(maxStep, cam.camera.position.distanceTo(prev));
      prev = cam.camera.position.clone();
    }
    // At 10 m/s a frame moves ~0.17 m; allow generous headroom but no jumps.
    expect(maxStep).toBeLessThan(1.2);
  });

  it('puts the cockpit view at the driver and the overhead view above', () => {
    const cam = new ChaseCamera(16 / 9);
    const p = pose(10, -4, 0);
    cam.reset(p);
    cam.update(p, 8, 'cockpit', 1 / 60);
    expect(cam.camera.position.y).toBeGreaterThan(1);
    expect(cam.camera.position.y).toBeLessThan(2);
    expect(cam.camera.position.distanceTo(new THREE.Vector3(10, 1.33, 4))).toBeLessThan(1);

    for (let i = 0; i < 400; i++) cam.update(p, 8, 'overhead', 1 / 60);
    expect(cam.camera.position.y).toBeGreaterThan(30);
  });

  describe('building occlusion', () => {
    // Heading pi/2 is "north" in this rig's convention (see the test above):
    // forward is three.js -z, so the trail sits behind the car at +z.
    const p = pose(0, 0, Math.PI / 2);

    /** A flush-to-kerb wall, the shape SyntheticGrid never produces but real OSM does. */
    function wallAt(z: number): THREE.Mesh {
      const wall = new THREE.Mesh(new THREE.BoxGeometry(40, 20, 1), new THREE.MeshBasicMaterial());
      wall.position.set(0, 10, z);
      // Standalone (not parented into a rendered scene), so nothing else
      // will ever sync its matrixWorld from `position` for the raycaster.
      wall.updateMatrixWorld(true);
      return wall;
    }

    it('pulls the camera in rather than sitting inside a building', () => {
      const cam = new ChaseCamera(16 / 9);
      cam.reset(p);
      // Near face at z=3.5 — well inside the ~8.4 m rest distance, so an
      // unclamped camera would end up on the far side of the wall.
      const wall = wallAt(4);
      for (let i = 0; i < 60; i++) cam.update(p, 0, 'chase', 1 / 60, wall);

      const d = Math.hypot(cam.camera.position.x, cam.camera.position.z);
      expect(d).toBeLessThan(4);
      // And it should not have been clamped down to nothing either.
      expect(d).toBeGreaterThan(1);
    });

    // NOTE ON THE NEXT TWO TESTS: neither can fail against the pre-fix
    // chaseCam.ts, which ignores `blockers` entirely — any geometry placed
    // beyond the ray's `far` bound produces identical output whether the
    // occlusion feature exists or not, by construction. They are regression
    // guards against a *different* bug (over-eager or unconditionally wrong
    // clamping), not proof that occlusion works — that proof is the two
    // tests above. Kept and labelled honestly rather than deleted, per
    // task-8 review round 1.

    it('regression: a blocker just past the farthest possible trail is not treated as a hit', () => {
      const cam = new ChaseCamera(16 / 9);
      cam.reset(p);
      // Top speed puts the rest distance at CHASE.distFar (14.5 m); the wall's
      // near face sits a full metre past that — tight enough to catch an
      // off-by-one on the `raycaster.far = desiredDist` bound (e.g. treating
      // it as inclusive when it shouldn't be, or a stray +margin on the far
      // side), without sitting exactly on the boundary where float rounding
      // could make the assertion flaky.
      const wall = wallAt(15.5);
      for (let i = 0; i < 60; i++) cam.update(p, 30, 'chase', 1 / 60, wall);

      const d = Math.hypot(cam.camera.position.x, cam.camera.position.z);
      expect(d).toBeGreaterThan(13);
    });

    it('opens back up smoothly and without overshoot once the building is gone', () => {
      const cam = new ChaseCamera(16 / 9);
      cam.reset(p);
      const wall = wallAt(4);
      // Sit behind the wall long enough to fully pull in.
      for (let i = 0; i < 60; i++) cam.update(p, 0, 'chase', 1 / 60, wall);
      const pulledIn = Math.hypot(cam.camera.position.x, cam.camera.position.z);
      expect(pulledIn).toBeLessThan(4);

      // The building is gone (car has turned a corner) — track the distance
      // opening back up frame by frame: it should climb steadily and never
      // overshoot past the natural rest distance.
      let prev = pulledIn;
      let sawGradualStep = false;
      for (let i = 0; i < 90; i++) {
        cam.update(p, 0, 'chase', 1 / 60, null);
        const d = Math.hypot(cam.camera.position.x, cam.camera.position.z);
        expect(d).toBeGreaterThanOrEqual(prev - 1e-6); // monotonically opening up
        expect(d).toBeLessThanOrEqual(8.4 + 1e-6); // never overshoots the rest distance
        const step = d - prev;
        if (step > 1e-6 && step < 1) sawGradualStep = true;
        prev = d;
      }
      expect(sawGradualStep).toBe(true);
      expect(prev).toBeGreaterThan(8);
    });

    it('damps out a flickering ray instead of chattering every frame', () => {
      // Rounding a building corner, the ray can toggle hit/no-hit from one
      // frame to the next as it grazes the edge. A hard clamp would recompute
      // `desired` all the way back and forth between the clamped and full
      // distance every single frame; proven below by running the identical
      // scenario against a hard-clamped variant, whose peak step is ~18x
      // larger (see task-8-report.md for the measured numbers).
      const cam = new ChaseCamera(16 / 9);
      cam.reset(p);
      const wall = wallAt(4);

      let prev = cam.camera.position.clone();
      let maxStep = 0;
      for (let i = 0; i < 240; i++) {
        cam.update(p, 0, 'chase', 1 / 60, i % 2 === 0 ? wall : null);
        if (i > 60) maxStep = Math.max(maxStep, cam.camera.position.distanceTo(prev));
        prev = cam.camera.position.clone();
      }
      // Comfortably above the eased implementation's actual peak (~0.016 m)
      // and comfortably below a hard clamp's (~0.30 m) for this scenario.
      expect(maxStep).toBeLessThan(0.1);
    });

    it('regression: does not disturb the synthetic grid, which always has open space behind the car', () => {
      // Reproduces the actual call shape used against SyntheticGrid: buildings
      // exist (blockers is non-null) but are inset well behind the trail. See
      // the NOTE above the previous test — this also cannot fail against the
      // pre-fix code (it never reads `blockers` either), so it isn't proof
      // the feature works, only proof it stays out of the way when it
      // shouldn't engage. The real guarantee this documents is structural,
      // not just empirical: `pullback` eases a *delta* from the natural
      // distance (`dist - clampTrailDistance(...)`), and that delta is
      // exactly 0 — not merely close to 0 — every frame nothing is hit,
      // because `desiredDist - desiredDist` is exact IEEE-754 zero and
      // `damp(0, 0, s, dt)` is exactly 0 for any `s`/`dt` (see `units.ts`'s
      // `damp`/`lerp`). This test is the black-box confirmation of that
      // white-box argument.
      const withBlocker = new ChaseCamera(16 / 9);
      withBlocker.reset(p);
      const farWall = wallAt(200);
      for (let i = 0; i < 120; i++) withBlocker.update(p, 12, 'chase', 1 / 60, farWall);

      const withoutBlocker = new ChaseCamera(16 / 9);
      withoutBlocker.reset(p);
      for (let i = 0; i < 120; i++) withoutBlocker.update(p, 12, 'chase', 1 / 60, null);

      expect(withBlocker.camera.position.distanceTo(withoutBlocker.camera.position)).toBeLessThan(
        1e-6,
      );
    });

    it('clamps when the car itself is inside a blocker, instead of trailing out through the far wall', () => {
      // An OSM footprint can overlap the drivable lane, putting the car inside
      // a solid. `buildingMaterial()` is single-sided, so a ray leaving the
      // volume sees only back faces and used to return the trail unclamped,
      // parking the camera on the far side of the wall (the old "known
      // limitation" test pinned that). The exit face is now a hit, so the
      // camera stays inside the volume with the car.
      const cam = new ChaseCamera(16 / 9);
      cam.reset(p);
      const enclosing = new THREE.Mesh(
        new THREE.BoxGeometry(40, 20, 6),
        new THREE.MeshBasicMaterial(), // FrontSide, like the real buildings
      );
      enclosing.position.set(0, 10, 0);
      enclosing.updateMatrixWorld(true);

      for (let i = 0; i < 30; i++) cam.update(p, 0, 'chase', 1 / 60, enclosing);

      // Exit face at z=3: the rest trail is 8.4 m, so unclamped is > 8.
      const d = Math.hypot(cam.camera.position.x, cam.camera.position.z);
      expect(d).toBeLessThan(4);
      // The material the renderer draws with is left exactly as it was.
      expect(enclosing.material.side).toBe(THREE.FrontSide);
    });

    it('is blocked by a low wall that the camera-height ray would pass over', () => {
      // The ray used to run level at camera height (3.1 m). A 2.5 m wall 2 m
      // behind the car is under that, yet it hides a car whose eye-line runs
      // from 1 m up to the camera.
      const cam = new ChaseCamera(16 / 9);
      cam.reset(p);
      const low = new THREE.Mesh(new THREE.BoxGeometry(40, 2.5, 1), new THREE.MeshBasicMaterial());
      low.position.set(0, 1.25, 3);
      low.updateMatrixWorld(true);
      for (let i = 0; i < 60; i++) cam.update(p, 0, 'chase', 1 / 60, low);
      expect(Math.hypot(cam.camera.position.x, cam.camera.position.z)).toBeLessThan(3);
    });

    it('casts the occlusion ray at most 30 times a second, however fast frames come', () => {
      const cam = new ChaseCamera(16 / 9);
      cam.reset(p);
      const wall = wallAt(200);
      let casts = 0;
      const raycast = wall.raycast.bind(wall);
      wall.raycast = (rc, hits) => {
        casts++;
        raycast(rc, hits);
      };
      for (let i = 0; i < 240; i++) cam.update(p, 12, 'chase', 1 / 240, wall); // 1 s at 240 fps
      expect(casts).toBeGreaterThan(25);
      expect(casts).toBeLessThanOrEqual(31);
    });

    it('pulls in for a tree canopy between the camera and the car, given as one of several blockers', () => {
      const cam = new ChaseCamera(16 / 9);
      cam.reset(p);
      const canopy = new THREE.Mesh(new THREE.SphereGeometry(2.5, 12, 8), new THREE.MeshBasicMaterial());
      canopy.position.set(0, 3, 6); // behind the car, level with the camera line
      canopy.updateMatrixWorld(true);
      const farWall = new THREE.Mesh(new THREE.BoxGeometry(40, 20, 1), new THREE.MeshBasicMaterial());
      farWall.position.set(0, 10, 200);
      farWall.updateMatrixWorld(true);
      for (let i = 0; i < 60; i++) cam.update(p, 0, 'chase', 1 / 60, [farWall, canopy]);
      expect(Math.hypot(cam.camera.position.x, cam.camera.position.z)).toBeLessThan(4.5);

      // Switch the layer off and the camera opens back up.
      canopy.visible = false;
      for (let i = 0; i < 400; i++) cam.update(p, 0, 'chase', 1 / 60, [farWall, canopy]);
      expect(Math.hypot(cam.camera.position.x, cam.camera.position.z)).toBeGreaterThan(8);
    });
  });
});

describe('TrafficFleet', () => {
  it('pools one mesh per detection and recycles on disappearance', () => {
    const fleet = new TrafficFleet();
    const sim = new MockSim();
    for (let i = 0; i < 120; i++) sim.step();
    const frame = sim.frame();

    fleet.update(frame.world_agents);
    expect(fleet.group.children.filter((c) => c.visible)).toHaveLength(3);
    // One draw call per vehicle: the whole car is a single merged mesh.
    expect(drawables(fleet.group)).toHaveLength(3);

    fleet.update(frame.world_agents.slice(0, 1));
    expect(fleet.group.children.filter((c) => c.visible)).toHaveLength(1);

    fleet.update(frame.world_agents);
    expect(fleet.group.children.filter((c) => c.visible)).toHaveLength(3);
    fleet.dispose();
  });

  it('draws the reported pose', () => {
    const fleet = new TrafficFleet();
    const sim = new MockSim();
    for (let i = 0; i < 120; i++) sim.step();
    const frame = sim.frame();
    fleet.update(frame.world_agents);

    const holder = fleet.group.children.find((c) => c.visible)!;
    const d = frame.world_agents[0];
    expect(holder.position.x).toBeCloseTo(d.pose.x, 2);
    expect(holder.position.z).toBeCloseTo(-d.pose.y, 2);
    fleet.dispose();
  });
});

describe('one clock for traffic and its outlines', () => {
  it('samples a traffic agent and its detection box to the same interpolated pose', () => {
    // A car crossing due west (heading flips +pi -> -pi): the short way round
    // must hold for both. The detection list is in a different order from the
    // agents', and a second agent arrives in the newer frame.
    const car = (x: number, heading: number) => ({
      id: 'veh_1',
      cls: 'car' as const,
      pose: { x, y: 2, heading },
      size: { length: 4.6, width: 1.9, height: 1.46 },
      speed_mps: 12,
    });
    const other = (x: number) => ({ ...car(x, 0), id: 'veh_2', pose: { x, y: -6, heading: 0 } });
    const frameAt = (t: number, a: ReturnType<typeof car>[]) =>
      ({
        t,
        paused: false,
        ego: { pose: { x: 0, y: 0, heading: 0 }, speed_mps: 0, accel_mps2: 0, steering_angle: 0 },
        plan: { polyline: [] },
        world_agents: a,
        detections: [...a].reverse().map((w) => ({ ...w, confidence: 1, hazard: false })),
      }) as unknown as StateUpdate;

    const tl = new RenderTimeline();
    tl.push(frameAt(1, [car(10, Math.PI - 0.1)]));
    tl.push(frameAt(1 + 1 / 60, [other(30), car(9.8, -Math.PI + 0.1)]));
    const s = tl.sampleAt(1 + 1 / 120)!;
    expect(s.u).toBeCloseTo(0.5, 9);

    const fleet = new TrafficFleet();
    const scene = new THREE.Scene();
    const boxes = createShadowBoxes(scene);
    fleet.update(s.next.world_agents, null, s.prev.world_agents, s.u);
    boxes.update(s.next.detections, null, s.prev.detections, s.u);

    const cars = fleet.group.children.filter((c) => c.visible);
    const outlines = scene.getObjectByName('shadow-detections')!.children.filter((c) => c.visible);
    expect(cars).toHaveLength(2);
    expect(outlines).toHaveLength(2);
    // Detections are reversed, so outline 0 is veh_1 and outline 1 is veh_2.
    const carOf = (x: number) => cars.find((c) => Math.abs(c.position.x - x) < 0.5)!;
    expect(carOf(9.9).position.x).toBeCloseTo(9.9, 9);
    expect(outlines[0].position.x).toBeCloseTo(9.9, 9);
    expect(outlines[0].position.z).toBeCloseTo(carOf(9.9).position.z, 9);
    // Halfway through the wrap is due west, not due east.
    expect(Math.cos(carOf(9.9).rotation.y)).toBeCloseTo(-1, 9);
    expect(outlines[0].rotation.y).toBeCloseTo(carOf(9.9).rotation.y, 9);
    // The arrival snaps in where it is rather than sliding from anywhere.
    expect(carOf(30).position.x).toBe(30);
    expect(outlines[1].position.x).toBe(30);
    fleet.dispose();
    boxes.dispose();
  });
});

describe('EgoVehicle', () => {
  const SIZE = { length: 4.7, width: 1.9, height: 1.5 };
  const named = (ego: EgoVehicle, name: string) => {
    const out: THREE.Object3D[] = [];
    ego.group.traverse((o) => o.name === name && out.push(o));
    return out;
  };
  const glow = (ego: EgoVehicle, lamp: string) =>
    (named(ego, `ego-lamp-${lamp}`)[0] as THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardNodeMaterial>)
      .material.emissiveIntensity;

  it('is a shell, four wheels and four lamp groups, placed by pose', () => {
    const ego = new EgoVehicle(SIZE);
    expect(drawables(ego.group)).toHaveLength(1 + 4 + 4);

    ego.setPose({ x: 12, y: -7, heading: Math.PI / 2 });
    expect(ego.group.position.toArray()).toEqual([12, 0, 7]);
    expect(ego.group.rotation.y).toBeCloseTo(Math.PI / 2, 6);
    ego.dispose();
  });

  it('is drawn at the size the sim collides with', () => {
    const ego = new EgoVehicle({ length: 4.9, width: 1.96, height: 1.44 });
    ego.setSize(SIZE);
    const box = new THREE.Box3().setFromObject(ego.group);
    const dims = box.getSize(new THREE.Vector3());
    expect(dims.x).toBeCloseTo(SIZE.length, 1);
    expect(Math.abs(dims.x / SIZE.length - 1)).toBeLessThan(0.02);
    expect(Math.abs(dims.z / SIZE.width - 1)).toBeLessThan(0.02);
    expect(Math.abs(dims.y / SIZE.height - 1)).toBeLessThan(0.02);
    expect(box.min.y).toBeCloseTo(0, 2); // tyres on the ground
    ego.dispose();
  });

  it('pitches with acceleration and rolls out of a turn, gently', () => {
    const ego = new EgoVehicle(SIZE);
    for (let i = 0; i < 120; i++) ego.setAttitude(0.4, 2, 1 / 60);
    expect(ego.mesh.rotation.z).toBeGreaterThan(0); // nose up under throttle
    expect(ego.mesh.rotation.x).toBeGreaterThan(0); // roof leans right in a left turn
    expect(Math.abs(ego.mesh.rotation.z)).toBeLessThan(0.05);
    expect(Math.abs(ego.mesh.rotation.x)).toBeLessThan(0.05);
    for (let i = 0; i < 120; i++) ego.setAttitude(0, -4, 1 / 60);
    expect(ego.mesh.rotation.z).toBeLessThan(0); // nose dips under braking
    ego.dispose();
  });

  it('eases the body into a new pitch instead of snapping on one frame', () => {
    // The pedal law steps the accel at pull-away; set straight from it, the
    // nose jumped on the same frame.
    const ego = new EgoVehicle(SIZE);
    ego.setAttitude(0, 0, 1 / 60); // first call snaps to rest
    ego.setAttitude(0, 2, 1 / 60);
    expect(ego.mesh.rotation.z).toBeGreaterThan(0);
    expect(ego.mesh.rotation.z).toBeLessThan(0.25 * 0.024);
    ego.dispose();
  });

  it('rolls its wheels with speed and steers only the front pair', () => {
    const ego = new EgoVehicle(SIZE);
    const wheels = named(ego, 'ego-wheel');
    expect(wheels).toHaveLength(4);
    const tyre = wheels[0] as THREE.Mesh;
    tyre.geometry.computeBoundingBox();
    const r = tyre.geometry.boundingBox!.max.y;
    for (let i = 0; i < 5; i++) ego.update(10, 0.2, 0, 'off', 0, 0.1);
    for (const w of wheels) {
      const spin = w.parent!;
      const pivot = spin.parent!;
      expect(spin.rotation.z).toBeCloseTo(-((10 * 0.5) / r) % (2 * Math.PI), 5);
      const front = pivot.position.x > 0;
      expect(pivot.rotation.y).toBeCloseTo(front ? 0.2 : 0, 6);
    }
    ego.dispose();
  });

  it('switches headlights and their beams together', () => {
    const ego = new EgoVehicle(SIZE);
    expect(ego.beams.every((b) => b.intensity === 0)).toBe(true);
    ego.setHeadlights(true);
    expect(ego.beams.every((b) => b.intensity > 0)).toBe(true);
    expect(glow(ego, 'head')).toBeGreaterThan(0);
    ego.update(0, 0, 0, 'off', 0, 0);
    expect(glow(ego, 'tail')).toBeGreaterThan(0); // running lights
    ego.setHeadlights(false);
    ego.update(0, 0, 0, 'off', 0, 0);
    expect(ego.beams.every((b) => b.intensity === 0)).toBe(true);
    expect(glow(ego, 'head')).toBe(0);
    expect(glow(ego, 'tail')).toBe(0);
    ego.dispose();
  });

  it('lights the brake lights brighter than the running lights, headlights or not', () => {
    const ego = new EgoVehicle(SIZE);
    ego.setHeadlights(true);
    ego.update(0, 0, 0, 'off', 0, 0);
    const running = glow(ego, 'tail');
    ego.update(0, 0, 0.5, 'off', 0, 0);
    expect(glow(ego, 'tail')).toBeGreaterThan(running);
    ego.setHeadlights(false);
    ego.update(0, 0, 0.5, 'off', 0, 0);
    expect(glow(ego, 'tail')).toBeGreaterThan(running);
    ego.dispose();
  });

  it('blinks only the indicators on the signalled side', () => {
    const ego = new EgoVehicle(SIZE);
    ego.update(0, 0, 0, 'left', 0.1, 0); // on-phase
    expect(glow(ego, 'indicatorLeft')).toBeGreaterThan(0);
    expect(glow(ego, 'indicatorRight')).toBe(0);
    ego.update(0, 0, 0, 'left', 0.5, 0); // off-phase
    expect(glow(ego, 'indicatorLeft')).toBe(0);
    ego.update(0, 0, 0, 'right', 0.1, 0);
    expect(glow(ego, 'indicatorRight')).toBeGreaterThan(0);
    expect(glow(ego, 'indicatorLeft')).toBe(0);
    // The left indicators really are on the car's left (-Z).
    const left = named(ego, 'ego-lamp-indicatorLeft')[0] as THREE.Mesh;
    left.geometry.computeBoundingBox();
    expect(left.geometry.boundingBox!.max.z).toBeLessThan(0);
    ego.dispose();
  });
  it('lights both indicators for hazards, in phase', () => {
    const ego = new EgoVehicle(SIZE);
    ego.update(0, 0, 0, 'hazard', 0.1, 0); // on-phase
    expect(glow(ego, 'indicatorLeft')).toBeGreaterThan(0);
    expect(glow(ego, 'indicatorRight')).toBeGreaterThan(0);
    ego.update(0, 0, 0, 'hazard', 0.5, 0); // off-phase
    expect(glow(ego, 'indicatorLeft')).toBe(0);
    expect(glow(ego, 'indicatorRight')).toBe(0);
    ego.dispose();
  });

  it('strobes the brake lights under forceful braking above 50 km/h only', () => {
    const ego = new EgoVehicle(SIZE);
    ego.update(20, 0, 1, 'off', 0, 0);
    const lit = glow(ego, 'tail');
    expect(lit).toBeGreaterThan(0);
    ego.update(20, 0, 1, 'off', 0.125, 0); // 4 Hz: the dark half
    expect(glow(ego, 'tail')).toBe(0);
    // Slow, or gentle braking: steady.
    ego.update(5, 0, 1, 'off', 0.125, 0);
    expect(glow(ego, 'tail')).toBe(lit);
    ego.update(20, 0, 0.5, 'off', 0.125, 0);
    expect(glow(ego, 'tail')).toBe(lit);
    ego.dispose();
  });
});

describe('TrafficFleet emergency lights', () => {
  it('puts a red/blue bar on an emergency vehicle, alternating, and takes it off after', () => {
    const fleet = new TrafficFleet();
    const agent = {
      id: 'veh_1',
      cls: 'car' as const,
      pose: { x: 0, y: 0, heading: 0 },
      size: { length: 4.6, width: 1.9, height: 1.46 },
      speed_mps: 10,
    };
    fleet.update([agent]);
    fleet.setEmergency(new Set(['veh_1']), 0.1);
    const red = fleet.group.getObjectByName('emergency-light-red')!;
    const blue = fleet.group.getObjectByName('emergency-light-blue')!;
    expect(red.visible).toBe(true);
    expect(blue.visible).toBe(false);
    fleet.setEmergency(new Set(['veh_1']), 0.35);
    expect(red.visible).toBe(false);
    expect(blue.visible).toBe(true);
    fleet.setEmergency(new Set(), 0.5);
    expect(fleet.group.getObjectByName('emergency-light-red')).toBeUndefined();
    fleet.dispose();
  });
});

describe('ChaseCamera on the real Nob Hill route', () => {
  /**
   * The test the original occlusion fix never had.
   *
   * `ChaseCamera`'s other tests exercise `clampTrailDistance` in isolation —
   * they hand it a single pose and check the clamp shortened the trail. But
   * the clamp only decides a *desired* point on a straight ray cast back from
   * the damped virtual ego; `camera.position` is then separately damped toward
   * that point, so the path the camera actually travels is never the segment
   * that was ray-tested. Nothing pinned the thing users care about: across a
   * real drive, does the camera ever end up inside a building, or lose sight
   * of the car?
   *
   * Fixture is a real recorded Nob Hill drive — poses straight off the
   * backend at 60 Hz, and every OSM building within 60 m of the route (the
   * camera never trails more than ~15 m, so nothing reachable is trimmed).
   * `buildWorld` builds the mesh, so this runs against the same
   * `ExtrudeGeometry` the renderer draws, not a reimplementation of it.
   *
   * `stride` matters and is not cosmetic: the render loop consumes
   * `frameBus.latest` once per DISPLAY frame, so at 30 fps it skips every
   * other 60 Hz sim frame. Replaying all 60 Hz poses at a 30 fps `dt` would
   * hand the damping twice the settling time per metre travelled and quietly
   * flatter the result.
   *
   * WHAT THESE TESTS DO NOT PROVE, measured rather than assumed: they still
   * pass with `clampTrailDistance` stubbed out to `return desiredDist`, so
   * they are NOT evidence that the occlusion clamp works. The reason is that
   * on this route the clamp never engages at all — instrumenting `pullback`
   * across a full lap gives 0 engaged frames out of 750, max pullback 0.00 m.
   * The ego simply never gets close enough to a kerb-flush facade for the
   * trail ray to hit one. These are forward-looking guards: they fail if a
   * future change to the trail geometry (`distNear`/`distFar`, the heights,
   * `lookAhead`) starts driving the camera into buildings on real streets.
   * Anyone wanting a test that pins the CLAMP itself needs a location whose
   * geometry actually triggers it; Nob Hill is not one, and the freeform
   * address box means users can load places that are.
   */
  const fixture = JSON.parse(
    readFileSync(resolve(process.cwd(), 'tests/fixtures/nobHillChaseRoute.json'), 'utf8'),
  ) as {
    buildings: { footprint: [number, number][]; height_m: number }[];
    poses: { pose: { x: number; y: number; heading: number }; speed: number }[];
  };

  /** World (x, y, z) maps to footprint (x, -z) at height y — see world.ts's `rotateX`. */
  function insideFootprint(px: number, pz: number, poly: [number, number][]): boolean {
    let hit = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i];
      const [xj, yj] = poly[j];
      if (yi > pz !== yj > pz && px < ((xj - xi) * (pz - yi)) / (yj - yi) + xi) hit = !hit;
    }
    return hit;
  }

  function drive(dt: number, stride: number) {
    const scene = {
      buildings: fixture.buildings.map((b, i) => ({
        id: `b${i}`,
        footprint: b.footprint,
        height_m: b.height_m,
        color: '#b09070',
        roof_color: '#8a7057',
      })),
      roads: [],
      crosswalks: [],
      trees: [],
      traffic_lights: [],
      stop_signs: [],
      street_signs: [],
      reference_path: [],
    } as never;
    const world = buildWorld(scene);
    const blockers = world.root.getObjectByName('buildings') ?? null;
    expect(blockers).not.toBeNull();

    const cam = new ChaseCamera(16 / 9);
    applyMainLayers(cam.camera, ALL_LAYERS_ON); // as Renderer.tsx does
    cam.reset(fixture.poses[0].pose, blockers);
    const ray = new THREE.Raycaster();
    ray.layers.enableAll(); // measure every channel the camera might miss
    const dir = new THREE.Vector3();
    const ego = new THREE.Vector3();
    let inside = 0;
    let blocked = 0;
    for (let i = 0; i < fixture.poses.length; i += stride) {
      const p = fixture.poses[i];
      cam.update(p.pose, p.speed, 'chase', dt, blockers);
      const c = cam.camera.position;
      for (const b of fixture.buildings) {
        if (c.y > b.height_m) continue;
        if (insideFootprint(c.x, -c.z, b.footprint)) {
          inside++;
          break;
        }
      }
      ego.set(p.pose.x, 1.0, -p.pose.y);
      dir.copy(ego).sub(c);
      const dist = dir.length();
      dir.normalize();
      ray.set(c, dir);
      ray.near = 0;
      ray.far = dist;
      if (ray.intersectObject(blockers!, true).length) blocked++;
    }
    world.dispose();
    return { inside, blocked, frames: Math.ceil(fixture.poses.length / stride) };
  }

  it('never puts the camera inside a building, at any frame rate', () => {
    for (const [dt, stride] of [
      [1 / 60, 1],
      [1 / 30, 2],
      [1 / 20, 3],
    ] as [number, number][]) {
      const { inside, frames } = drive(dt, stride);
      expect({ dt, inside, frames }).toEqual({ dt, inside: 0, frames });
    }
  });

  it('never loses sight of the car behind a building', () => {
    // Line of sight from the camera to the ego, against the same merged mesh
    // the clamp uses. A camera that is technically outside every footprint but
    // parked on the wrong side of a wall is just as broken to look at.
    const { blocked, frames } = drive(1 / 30, 2);
    expect({ blocked, frames }).toEqual({ blocked: 0, frames });
  });
});

describe('ChaseCamera and tree canopies on the real Nob Hill scene', () => {
  /**
   * Drives Nob Hill's original reference loop (`nobHillTreeRoute.json`: kept
   * because the longer default loop since shipped never passes under these
   * canopies, so it measures 0 frames with or without the fix) at 24 mph (the cruise speed
   * where the trail is long enough to reach roadside canopies) and counts the
   * frames where the camera-to-car sight line crosses a tree. Measured when
   * written: 53 of 3273 frames with the buildings alone as blockers, 21 with
   * the trees too. Not zero -- the camera is damped behind the target -- so
   * the bound is "at least halved", not "none".
   *
   * It read 0 and 0 once buildings and trees moved to their own layer
   * channels: both this test's ray and the camera's occlusion ray kept
   * Raycaster's default layer-0 mask and hit nothing. Re-measured with both
   * fixed (2026-10-16): 53 and 21 again.
   */
  it('hides the car behind a canopy far less often when trees are blockers', () => {
    const scene = JSON.parse(
      readFileSync(resolve(process.cwd(), 'tests/fixtures/nobHillScene.json'), 'utf8'),
    );
    // Sign/lamp textures need a DOM canvas; neither matters to occlusion.
    const world = buildWorld({ ...scene, stop_signs: [], traffic_lights: [], street_signs: [] });
    world.root.updateMatrixWorld(true);
    const bld = world.root.getObjectByName('buildings')!;
    const trees = world.root.getObjectByName('trees')!;

    const pts: [number, number][] = JSON.parse(
      readFileSync(resolve(process.cwd(), 'tests/fixtures/nobHillTreeRoute.json'), 'utf8'),
    );
    const cum = [0];
    for (let i = 1; i < pts.length; i++) {
      cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
    }
    const at = (s: number): [number, number] => {
      let i = 1;
      while (i < cum.length - 1 && cum[i] < s) i++;
      const f = (s - cum[i - 1]) / (cum[i] - cum[i - 1] || 1);
      return [
        pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * f,
        pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * f,
      ];
    };
    const dt = 1 / 30;

    const blockedFrames = (blockers: THREE.Object3D[], speed = 24 * 0.44704) => {
      const cam = new ChaseCamera(16 / 9);
      applyMainLayers(cam.camera, ALL_LAYERS_ON); // as Renderer.tsx does
      cam.setGround(world.heightAt);
      const ray = new THREE.Raycaster();
      ray.layers.enableAll(); // measure every channel the camera might miss
      const dir = new THREE.Vector3();
      let blocked = 0;
      let first = true;
      for (let s = 0; s < cum[cum.length - 1] - 2; s += speed * dt) {
        const [x, y] = at(s);
        const [x2, y2] = at(s + 1.5);
        const pose = { x, y, heading: Math.atan2(y2 - y, x2 - x) };
        if (first) cam.reset(pose, blockers);
        first = false;
        cam.update(pose, speed, 'chase', dt, blockers);
        const ego = new THREE.Vector3(x, world.heightAt(x, y) + 1.0, -y);
        dir.copy(ego).sub(cam.camera.position);
        const len = dir.length();
        ray.set(cam.camera.position, dir.normalize());
        ray.near = 0;
        ray.far = len;
        if (ray.intersectObject(trees, true).length) blocked++;
      }
      return blocked;
    };

    const without = blockedFrames([bld]);
    const withTrees = blockedFrames([bld, trees]);
    world.dispose();
    expect(without).toBeGreaterThan(20); // the problem is real on this route
    expect(withTrees).toBeLessThanOrEqual(without / 2);
  }, 60_000);
});
