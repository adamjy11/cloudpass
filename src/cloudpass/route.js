import { MathUtils, Vector3 } from "three";

const { clamp, lerp, smoothstep, DEG2RAD: rad } = MathUtils;
export const duration = 18;

// Shared journey time p (50..84), metres. Monotone cubic Hermite per channel
// keeps the velocity continuous across uneven beats, without overshooting a wall.
function track(rows) {
  const slope = (i, k) =>
    (rows[i + 1][k] - rows[i][k]) / (rows[i + 1][0] - rows[i][0]);
  const tangents = rows.map((row, i) =>
    row.map((_, k) => {
      if (!i || i === rows.length - 1) return 0;
      const a = slope(i - 1, k),
        b = slope(i, k);
      return a * b <= 0 ? 0 : (2 * a * b) / (a + b);
    }),
  );
  return (time) => {
    let i = 0;
    while (i < rows.length - 2 && rows[i + 1][0] < time) i++;
    const a = rows[i],
      b = rows[i + 1],
      span = b[0] - a[0];
    const t = clamp((time - a[0]) / span, 0, 1);
    const out = [];
    for (let k = 1; k < a.length; k++) {
      const m = (1 - t) * tangents[i][k] - t * tangents[i + 1][k];
      out.push(lerp(a[k], b[k], t * t * (3 - 2 * t)) + span * t * (1 - t) * m);
    }
    return out;
  };
}

// First skim the ice on the right, cross to the opposite cornice, then
// accelerate vertically under occlusion. The last half second holds still.
// prettier-ignore
const flight = track([
  // p       X      Y      Z
  [50,    -2.8,   5.7,   33],
  [52,    -1.9,   5.1,   30],
  [54,     1.9,   4.95,  24],
  [55.6,   5.0,   6.4,   16],
  [56.3,   5.25,  7.35,  11],
  [58,     0.4,   9.7,   -1],
  [59.4,  -4.6,  12.5,  -10],
  [60.2,  -5.2,  16.7,  -15],
  [62,    -2,    36,    -28],
  [63,     1,    69,    -43],
  [64.6,   2,   173,    -83],
  [65.5,   0,   202,   -110],
  [67,    -8,   213,   -149],
  [70,   -36,   220,   -192],
  [76,   -94,   244,   -252],
  [81,  -120,   257,   -273],
  [83,  -122,   258,   -275],
]);

// Independent gimbal cues. The operator picks up the exit BEFORE crossing
// the pass. The lens tightens in the cloud, opens on release, then pushes in
// optically as the flight arcs left and runs out of speed.
// prettier-ignore
const head = track([
  // p    yaw   pitch   bank    vertical FOV at 16:9 (degrees)
  [50,    8,    12,     -1,    56],
  [52,   15,     8,     -4,    54],
  [54,   19,     6,     -6,    59],
  [55,   11,     8,     -1,    64],
  [56,   -9,    10,      8,    67],
  [57.3,-25,    13,     11,    65],
  [58.5,-19,    16,      4,    59],
  [60,    2,    23,     -6,    52],
  [61.5,  9,    29,     -5,    43],
  [63,    6,    19,     -2,    31],
  [64,    3,     6,     -1,    27],
  [64.9,  1,     0.4,    1,    32],
  [66.6,  0,     3,      1.7,  36],
  [70,   -4,     5.4,    0.5,  34],
  [76,   -9,     6.3,    0,    30],
  [81,  -10.6,   6.6,    0,    28.2],
  [82.5,-10.7,   6.6,    0,    28],
]);

// Dampen the head on a fixed time grid, not in the display loop. Reversing,
// dragging or deep-linking to a beat always gives the same framing.
const hz = 120;
const frames = duration * hz;
const cues = [head(50)];
for (let i = 1; i <= frames; i++) {
  const goal = head(50 + (34 * i) / frames);
  cues.push(
    goal.map((v, k) =>
      MathUtils.damp(cues[i - 1][k], v, [8, 7, 6, 10][k], 1 / hz),
    ),
  );
}

export function pose(p, reduced = false) {
  const f = clamp((p - 50) / 34, 0, 1) * frames;
  const i = Math.min(frames - 1, Math.floor(f));
  let [yaw, pitch, roll, fov] = cues[i].map((v, k) =>
    lerp(v, cues[i + 1][k], f - i),
  );
  const eye = new Vector3(...flight(p));
  const t = f / hz;
  const gust = reduced
    ? 0
    : (1 - smoothstep(p, 59, 63)) * (0.65 + 0.35 * Math.sin(4.3 * t + 1.2));
  yaw += gust * (0.11 * Math.sin(32 * t) + 0.04 * Math.sin(55 * t));
  pitch += gust * (0.09 * Math.sin(43 * t) + 0.17 * Math.sin(13 * t));
  roll += gust * 0.23 * Math.sin(19 * t);
  return {
    eye,
    yaw: yaw * rad,
    pitch: pitch * rad,
    roll: reduced ? 0 : roll * rad,
    fov,
  };
}

// In YXZ order, each corner's horizontal angle relative to the optical
// axis is atan2(x, cos(pitch) - y*sin(pitch)). Include roll AND tilt.
// Bound the lens first, then slide the whole cone inside the photo arc.
export function frameCamera(
  cam,
  shot,
  aspect,
  cover,
  pan,
  tilt,
  focus,
  coverage,
) {
  const { eye, yaw, pitch, roll, fov } = shot;
  const open = smoothstep(eye.y, 32, 65);
  const wide = smoothstep(aspect, 0.82, 1.5);
  const portrait = 1 - smoothstep(aspect, 0.54, 1.04);
  const azimuth = cover ? -7.35 * rad : yaw;
  // Keep a small sweep on phones without losing the peak on the left.
  let heading = lerp(azimuth, -14 * rad, 0.82 * portrait * open);
  let elevation = cover ? 7.1 * rad : pitch;
  let lens = (cover ? 34 : fov) + 9 * (1 - wide);
  // Save the requested direction before the panoramic crop, so the
  // landmark offset stays accurate even at a drag limit.
  cam.userData.baseYaw = heading + pan;
  heading = cam.userData.baseYaw + focus.yaw;
  elevation += tilt + focus.pitch;
  const bank = roll * (1 - focus.blend);
  if (open > 0) {
    const c = Math.cos(bank),
      s = Math.sin(bank);
    const cp = Math.cos(elevation),
      sp = Math.sin(elevation);
    const w = aspect * Math.abs(c) + Math.abs(s);
    const h = aspect * Math.abs(s) + Math.abs(c);
    const limit = Math.tan(32 * rad);
    const maxLens =
      (2 * Math.atan((limit * cp) / (w + limit * h * Math.abs(sp)))) / rad;
    // Preserve the reveal and push-in on ultra-wide displays, where
    // simply limiting the lens would leave it pinned at the cap.
    const horizontalFit =
      (2 * Math.atan((Math.tan((lens * rad) / 2) * (16 / 9)) / aspect)) / rad;
    lens = lerp(lens, Math.min(lens, maxLens, horizontalFit), open);
    const half = Math.tan(0.5 * lens * (1 - focus.zoom) * rad);
    let lo = -Infinity,
      hi = Infinity;
    for (const x of [-aspect, aspect])
      for (const y of [-1, 1]) {
        const angle = Math.atan2(
          half * (c * x - s * y),
          cp - half * (s * x + c * y) * sp,
        );
        lo = Math.max(lo, coverage[0] + 1.6 * rad - angle);
        hi = Math.min(hi, coverage[1] - 1.6 * rad - angle);
      }
    heading = lerp(heading, clamp(heading, lo, hi), open);
  }
  lens *= 1 - focus.zoom;
  cam.position.copy(eye);
  cam.rotation.set(elevation, -heading, bank, "YXZ");
  if (cam.fov !== lens || cam.aspect !== aspect) {
    cam.aspect = aspect;
    cam.fov = lens;
    cam.updateProjectionMatrix();
  }
  cam.updateMatrixWorld();
}
