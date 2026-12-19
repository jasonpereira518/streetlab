/**
 * Wireframe outlines for `detections_shadow` -- the perception source that is
 * NOT driving the car this frame (see `schema.ts`). Two sources run in
 * shadow mode; the driving one is drawn as solid vehicles by `agents.ts`, and
 * this module draws the other as unfilled outlines so the two readings stay
 * visually distinct at a glance. A shadow box with no vehicle inside it is a
 * false positive; a vehicle with no shadow box is a miss.
 *
 * `detections_shadow` is nullable-not-optional and the two empty-ish values
 * mean different things: `null` is "no second source running" (the default
 * configuration, so this must be the safe, no-throw path), `[]` is "the
 * other source ran and saw nothing." Both draw nothing.
 *
 * Pooling mirrors `hazardOverlay.ts`: one shared box geometry/material, and
 * an index-addressed slot array that grows on demand and hides (never
 * destroys) entries when the incoming list shrinks, so per-frame churn in
 * the detection count never allocates or leaks GPU resources.
 */
import * as THREE from 'three/webgpu';
import { float, min, smoothstep, uniform, uv } from 'three/tsl';
import type { Detection, Pose } from '../schema';
import { CH } from './layers';
import { poseBetween } from './renderTimeline';
import type { HeightFn } from './terrain';

/** Distinct from the hazard overlay's orange and the plan ribbon's blue. */
const OUTLINE_COLOR = '#8B5CF6';
/** Boxes are padded slightly so the outline reads as an annotation, not coplanar bodywork. */
const PAD = 0.08;

/**
 * `color`/`name` let a second instance outline the DRIVING source's detections
 * (protocol 10: traffic is drawn from `world_agents`, so what perception
 * reported is only an annotation) in a different tint.
 */
export function createShadowBoxes(
  scene: THREE.Scene,
  color: string = OUTLINE_COLOR,
  name = 'shadow-detections',
) {
  const group = new THREE.Group();
  group.name = name;
  scene.add(group);

  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  const boxMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
  });

  // Distance to the nearest edge of each face, in UV space -- same
  // edge-highlight trick as hazardOverlay.ts, tightened and with no interior
  // fill, so the box reads as an unfilled wireframe outline rather than a
  // translucent solid.
  const d = min(min(uv().x, uv().x.oneMinus()), min(uv().y, uv().y.oneMinus()));
  const edge = smoothstep(float(0.035), float(0.008), d);
  boxMat.colorNode = uniform(new THREE.Color(color));
  boxMat.opacityNode = edge;

  const boxes: THREE.Mesh[] = [];
  const pose: Pose = { x: 0, y: 0, heading: 0 };

  function boxAt(i: number): THREE.Mesh {
    let box = boxes[i];
    if (box) return box;
    box = new THREE.Mesh(boxGeo, boxMat);
    box.renderOrder = 6;
    // Culled like any mesh: a unit box placed by its matrix, so its bounds
    // are exact. Each one is two draws (double-sided transparent), so a box
    // behind the camera was two draws for nothing.
    box.layers.set(CH.OVERLAY);
    group.add(box);
    boxes[i] = box;
    return box;
  }

  /** `prev` and `u` interpolate each box as `TrafficFleet.update` does its car. */
  function update(
    detections: Detection[] | null,
    ground: HeightFn | null = null,
    prev: Detection[] | null = detections,
    u = 1,
  ): void {
    const list = detections ?? [];

    for (let i = 0; i < list.length; i++) {
      const det = list[i];
      const box = boxAt(i);
      const p = poseBetween(prev ?? list, det, i, u, pose);

      box.visible = true;
      box.position.set(p.x, (ground ? ground(p.x, p.y) : 0) + det.size.height / 2, -p.y);
      box.rotation.y = p.heading;
      box.scale.set(
        det.size.length + PAD * 2,
        det.size.height + PAD,
        det.size.width + PAD * 2,
      );
    }

    for (let i = list.length; i < boxes.length; i++) boxes[i].visible = false;
  }

  function setVisible(visible: boolean): void {
    group.visible = visible;
  }

  function dispose(): void {
    boxGeo.dispose();
    boxMat.dispose();
    boxes.length = 0;
    group.clear();
    scene.remove(group);
  }

  return { update, setVisible, dispose };
}
