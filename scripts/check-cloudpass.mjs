// Run offline with Node 22. Use the same vertex deformation as the runtime.
import { readFileSync } from "node:fs";
import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { dressIceRock } from "../src/cloudpass/icerock.js";
import { pose, duration, frameCamera } from "../src/cloudpass/route.js";
import assert from "node:assert/strict";

const b = readFileSync(
  new URL("../public/models/cloudpass_ice_rock.glb", import.meta.url),
);
const end = 20 + b.readUInt32LE(12),
  json = JSON.parse(b.toString("utf8", 20, end));
// No image decoding in Node. Keep every triangle, transform and mesh name.
globalThis.ProgressEvent ??= class {};
for (const m of json.meshes)
  for (const primitive of m.primitives) delete primitive.material;
json.buffers[0].uri =
  "data:application/octet-stream;base64," +
  b.subarray(end + 8).toString("base64");
const { scene } = await new GLTFLoader().parseAsync(JSON.stringify(json), "");
const { box } = dressIceRock(scene, null);
const faces = [];
scene.traverse((o) => {
  if (!o.isMesh) return;
  const geo = o.geometry;
  const vertex = (i) =>
    new T.Vector3()
      .fromBufferAttribute(
        geo.attributes.position,
        geo.index ? geo.index.getX(i) : i,
      )
      .applyMatrix4(o.matrixWorld);
  const count = geo.index?.count ?? geo.attributes.position.count;
  for (let i = 0; i < count; i += 3) {
    const tri = new T.Triangle(vertex(i), vertex(i + 1), vertex(i + 2));
    const bounds = new T.Box3().setFromPoints([tri.a, tri.b, tri.c]);
    faces.push({ tri, bounds, name: o.name });
  }
});
// Index triangles by Z slice. Any triangle closer than the search radius
// intersects the expanded slab and its expanded AABB contains the sample.
const radius = 5,
  slices = new Map(),
  point = new T.Vector3();
for (const face of faces) {
  const { min, max } = face.bounds.expandByScalar(radius);
  for (let z = Math.floor(min.z); z <= Math.floor(max.z); z++) {
    if (!slices.has(z)) slices.set(z, []);
    slices.get(z).push(face);
  }
}
const cam = new T.PerspectiveCamera(46, 1, 0.1, 30000);
const rad = Math.PI / 180;
const coverage = [-39 * rad, 35 * rad];
const focus = { blend: 0, zoom: 0, pitch: 0, yaw: 0 };
let nearest = radius,
  beat,
  name,
  last,
  maxStep = 0,
  maxNear = 0,
  margin = Infinity;
const hz = 240;
for (let i = 0; i <= duration * hz; i++) {
  const p = 50 + (34 * i) / (duration * hz);
  const view = pose(p),
    eye = view.eye;
  if (eye.y <= box.max.y + radius) {
    if (last) maxStep = Math.max(maxStep, last.distanceTo(eye));
    for (const face of slices.get(Math.floor(eye.z)) ?? []) {
      if (!face.bounds.containsPoint(eye)) continue;
      const d = face.tri.closestPointToPoint(eye, point).distanceTo(eye);
      if (d < nearest) {
        nearest = d;
        beat = p;
        name = face.name;
      }
    }
  }
  last = eye;
  for (const aspect of [390 / 844, 0.75, 1, 4 / 3, 16 / 9, 21 / 9, 32 / 9]) {
    for (const pan of [-0.21, 0, 0.21])
      for (const tilt of [-0.08, 0, 0.08]) {
        frameCamera(cam, view, aspect, false, pan, tilt, focus, coverage);
        const h = Math.tan((cam.fov * rad) / 2);
        maxNear = Math.max(maxNear, cam.near * Math.hypot(1, h, h * aspect));
        if (eye.y < 65) continue;
        for (const x of [-1, 1])
          for (const y of [-1, 1]) {
            point
              .set(x * aspect * h, y * h, -1)
              .applyQuaternion(cam.quaternion);
            const a = Math.atan2(point.x, -point.z);
            margin = Math.min(margin, a - coverage[0], coverage[1] - a);
          }
      }
  }
}
console.log({
  samples: duration * hz + 1,
  triangles: faces.length,
  nearest,
  beat,
  name,
  maxStep,
  maxNear,
  marginDegrees: margin / rad,
});
assert.ok(beat && nearest > maxNear + maxStep, "Insufficient clearance");
assert.ok(margin > 1.59 * rad, "Panorama edge exposed");
