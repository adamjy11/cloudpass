import * as T from "three";
import { landmarks } from "./landmarks.js";
import { duration, pose, frameCamera } from "./route.js";
import { loadIceRock, dressIceRock } from "./icerock.js";
import {
  loadBackdrop,
  backdropUniforms,
  sunDirection,
  coverage,
  summitPosition,
} from "./backdrop.js";
import { CLOUD, makeNoiseVolume, cloudMarch } from "./clouds.js";
import {
  quadVertex,
  compositeFragment,
  envFragment,
  flakeVertex,
  flakeFragment,
} from "./atmosphere.js";

const $ = (s) => document.querySelector(s);
const canvas = $("canvas"),
  { smoothstep, lerp, clamp } = T.MathUtils;
const reduced = matchMedia("(prefers-reduced-motion:reduce)").matches;

let relock = 0,
  travel;
let p = 50,
  target = 50,
  cover = true,
  playing = false,
  weather = "auto",
  clean = false;
let poi;
let pan = 0,
  tilt = 0,
  grab,
  previousLabel = "";
const tickButtons = [...document.querySelectorAll("#ticks button")];
const modes = [...document.querySelectorAll("[data-mode]")];
const fraction = (v) => (v - 50) / 34;
function sync() {
  $("main").hidden = !cover;
  const text = playing ? "暂停" : p >= 83.99 ? "重播" : "播放";
  $("#toggle").setAttribute("aria-label", text);
  $("#toggle").title = text;
  $("#glyph").setAttribute(
    "d",
    playing ? "M6 4h4v16H6ZM14 4h4v16h-4Z" : "M7 4 20 12 7 20Z",
  );
  const t = cover ? 0 : fraction(p);
  $("#seek").value = Math.round(t * 1000);
  $("#seek").style.setProperty("--p", t * 100 + "%");
  const label = "00:" + String(Math.floor(t * duration)).padStart(2, "0");
  if (label !== previousLabel) {
    $("time").firstChild.nodeValue = label + " ";
    previousLabel = label;
  }
  $("#chapter").hidden = cover || p >= 69;
  const chapter = p < 60 ? "风口" : p < 66 ? "穿云" : "初见";
  if ($("#chapter").dataset.key !== chapter) {
    $("#chapter").dataset.key = chapter;
    $("#chapter").innerHTML =
      "<span>" + (p < 60 ? "03" : "04") + "</span> " + chapter;
  }
  tickButtons.forEach((b) =>
    b.setAttribute(
      "aria-pressed",
      !cover && (p >= 76 ? "金山" : chapter) === b.textContent,
    ),
  );
}
function seek(v, snap = false, glide = false) {
  poi?.close();
  cover = playing = false;
  target = clamp(v, 50, 84);
  if (snap || reduced) p = target;
  travel =
    glide && p !== target
      ? {
          from: p,
          time: 0,
          duration: 0.45 + (1.25 * Math.abs(target - p)) / 34,
        }
      : null;
  pan = tilt = 0;
  sync();
}
function toggle() {
  poi?.close();
  travel = null;
  if (playing) {
    playing = false;
    target = p;
  } else {
    if (cover || p >= 83.99) seek(50, true);
    pan = tilt = 0;
    playing = true;
  }
  sync();
}
function openMenu(v) {
  $("#modes").hidden = !v;
  $("#weather").setAttribute("aria-expanded", v);
}
function select(b) {
  if (weather !== "auto" && b.dataset.mode === "auto") relock = 1.6;
  weather = b.dataset.mode;
  if (weather === "snow") poi?.hideSummit();
  modes.forEach((m) => m.setAttribute("aria-pressed", b === m));
  $("#weather span").textContent = b.textContent;
  openMenu(false);
}
select(modes[0]);
modes.forEach((b) => (b.onclick = () => select(b)));
$("#weather").onclick = () => openMenu($("#modes").hidden);
document.addEventListener("pointerdown", (e) => {
  if (!e.target.closest(".tools")) openMenu(false);
});
$("#toggle").onclick = $("#begin").onclick = toggle;
$("#seek").oninput = (e) => {
  const v = 50 + (34 * e.target.value) / 1000;
  const snap = [50, 60, 66, 76, 84].find((mark) => Math.abs(mark - v) < 0.018);
  seek(snap ?? v, true);
};
for (const b of tickButtons) {
  b.style.left = fraction(+b.dataset.p) * 100 + "%";
  b.onclick = () => seek(+b.dataset.p, cover, true);
}
function hide() {
  poi?.close();
  clean = !clean;
  document.body.classList.toggle("clean", clean);
  $("#restore").hidden = !clean;
  openMenu(false);
}
$("#clean").onclick = $("#restore").onclick = hide;
$("#full").hidden = !document.fullscreenEnabled;
$("#full").onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else await document.documentElement.requestFullscreen();
};
document.onfullscreenchange = () =>
  ($("#full").title = document.fullscreenElement ? "退出全屏" : "全屏");
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    poi?.close();
    openMenu(false);
    if (clean) hide();
    pan = tilt = 0;
  }
  if (e.key.toLowerCase() === "h") hide();
  if (e.target.matches("input,button") && [" ", "Enter"].includes(e.key))
    return;
  if (e.target.matches("input")) return;
  if (e.key === " ") {
    e.preventDefault();
    toggle();
  }
  if (e.key === "Home") seek(50, true);
  if (e.key === "End") seek(84, true);
  if (e.key.startsWith("Arrow"))
    seek(target + (["ArrowRight", "ArrowDown"].includes(e.key) ? 1.5 : -1.5));
});
window.addEventListener(
  "wheel",
  (e) => {
    if (e.ctrlKey || e.target.closest("#modes")) return;
    seek(target + clamp(e.deltaY * (e.deltaMode === 1 ? 0.28 : 0.012), -3, 3));
  },
  { passive: true },
);
canvas.onpointerdown = (e) => {
  if (!e.isPrimary) return;
  canvas.setPointerCapture(e.pointerId);
  grab = { x: e.clientX, y: e.clientY, p, pan, tilt };
};
canvas.onpointermove = (e) => {
  if (!grab || !e.isPrimary) return;
  const dx = e.clientX - grab.x,
    dy = e.clientY - grab.y;
  if (!grab.axis && Math.hypot(dx, dy) > 6)
    grab.axis = Math.abs(dx) > Math.abs(dy) ? "x" : "y";
  if (grab.axis === "y") seek(grab.p - (dy * 23) / innerHeight);
  if (grab.axis === "x" && !cover) {
    poi?.close();
    playing = false;
    travel = null;
    target = p;
    // Portrait needs a longer sweep to reach both sides of the gorge.
    const narrow = 1 - smoothstep(innerWidth / innerHeight, 0.55, 1);
    const reach = 0.21 + 0.38 * narrow * (1 - smoothstep(p, 58, 62));
    pan = clamp(grab.pan - (dx / innerWidth) * 2.3 * reach, -reach, reach);
    tilt = clamp(grab.tilt + (dy / innerHeight) * 0.25, -0.08, 0.08);
    sync();
  }
};
canvas.onpointercancel = canvas.onlostpointercapture = () => (grab = null);
canvas.onpointerup = () => {
  if (grab && !grab.axis) {
    if (clean) hide();
    else if (poi?.active) poi.close();
    else if (pan || tilt) pan = tilt = 0;
    else toggle();
  }
  grab = null;
};
sync();
// Deep links for review: #p=66&w=gold (p = 50..84 on the journey, w = auto|gold|snow|night).
function applyHash(initial) {
  const params = new URLSearchParams(location.hash.slice(1));
  const m = modes.find((b) => b.dataset.mode === params.get("w"));
  if (m) select(m);
  if (params.has("p") && Number.isFinite(+params.get("p")))
    seek(+params.get("p"), initial || cover, true);
}
applyHash(true);
window.addEventListener("hashchange", () => applyHash(false));

// ---------------------------------------------------------------------------
// Renderer: 3D ice rock -> half-res volumetric cloud sea -> photographic sky &
// ranges composite (ACES) -> soft spindrift and blizzard particles.
// ---------------------------------------------------------------------------
const deg = Math.PI / 180;
const WEATHER = {
  // linear radiance; the photo layers are inverse-tone-mapped into the same space
  gold: {
    sun: [1.0, 0.66, 0.4],
    sunI: 3.4,
    top: [0.3, 0.42, 0.72],
    low: [0.95, 0.74, 0.6],
    haze: [0.42, 0.47, 0.62],
    rim: [1.0, 0.62, 0.32],
  },
  day: {
    sun: [1.0, 0.86, 0.72],
    sunI: 2.8,
    top: [0.34, 0.47, 0.78],
    low: [0.7, 0.72, 0.78],
    haze: [0.7, 0.75, 0.84],
    rim: [0.9, 0.78, 0.62],
  },
  storm: {
    sun: [0.86, 0.9, 1.0],
    sunI: 1.74,
    top: [0.135, 0.24, 0.435],
    low: [0.58, 0.74, 0.94],
    haze: [0.43, 0.56, 0.74],
    rim: [0.25, 0.28, 0.32],
  },
  night: {
    sun: [0.55, 0.66, 1.0],
    sunI: 0.3,
    top: [0.012, 0.02, 0.045],
    low: [0.01, 0.015, 0.03],
    haze: [0.018, 0.026, 0.05],
    rim: [0.16, 0.22, 0.4],
  },
};
const mixArr = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
function weatherColors(storm, glow, night) {
  const keys = ["sun", "top", "low", "haze", "rim"];
  const out = {};
  for (const k of keys) {
    let c = mixArr(WEATHER.day[k], WEATHER.gold[k], glow);
    c = mixArr(c, WEATHER.storm[k], storm);
    c = mixArr(c, WEATHER.night[k], night);
    out[k] = c;
  }
  let i = lerp(WEATHER.day.sunI, WEATHER.gold.sunI, glow);
  i = lerp(i, WEATHER.storm.sunI, storm);
  out.sunI = lerp(i, WEATHER.night.sunI, night);
  return out;
}

async function start() {
  const renderer = new T.WebGLRenderer({
    canvas,
    alpha: false,
    antialias: false,
    powerPreference: "high-performance",
  });
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.type = T.PCFShadowMap;
  renderer.autoClear = false;
  renderer.setClearColor(0x000000, 0);
  const float = renderer.extensions.has("EXT_color_buffer_float");
  const hdr = float ? T.HalfFloatType : T.UnsignedByteType;

  const [textures, rock] = await Promise.all([
    loadBackdrop(renderer),
    loadIceRock(),
  ]);
  $("#status").textContent = "正在生成云海…";
  const noise = makeNoiseVolume(renderer, 96);

  const scene = new T.Scene();
  const cam = new T.PerspectiveCamera(46, 1, 0.1, 30000);
  scene.add(cam);
  const sceneRT = new T.WebGLRenderTarget(1, 1, {
    type: hdr,
    samples: 4,
    depthTexture: new T.DepthTexture(1, 1),
  });
  const cloudRT = new T.WebGLRenderTarget(1, 1, {
    type: hdr,
    depthBuffer: false,
  });
  cloudRT.texture.minFilter = cloudRT.texture.magFilter = T.LinearFilter;

  // --- near field: the ice rock -------------------------------------------------
  const dressed = dressIceRock(rock, noise);
  scene.add(rock);
  const sun = new T.DirectionalLight(0xffffff, 3);
  const rockCenter = dressed.box.getCenter(new T.Vector3());
  sun.position.copy(sunDirection).multiplyScalar(140).add(rockCenter);
  sun.target.position.copy(rockCenter);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, {
    left: -62,
    right: 62,
    top: 62,
    bottom: -62,
    near: 10,
    far: 320,
  });
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.05;
  scene.add(sun, sun.target);

  // Orthographic 1:1 metre depth reference for terrain-following snow.
  const top = new T.OrthographicCamera(-50, 50, 50, -50, 1, 65);
  top.position.set(0, 60, 0);
  top.up.set(0, 0, -1);
  top.lookAt(0, 0, 0);
  top.updateMatrixWorld();
  const surface = new T.WebGLRenderTarget(512, 512, {
    depthTexture: new T.DepthTexture(512, 512),
  });
  const capture = new T.MeshDepthMaterial({ side: T.DoubleSide });
  scene.overrideMaterial = capture;
  renderer.setRenderTarget(surface);
  renderer.clear();
  renderer.render(scene, top);
  renderer.setRenderTarget(null);
  scene.overrideMaterial = null;
  capture.dispose();

  // --- shared uniforms ------------------------------------------------------------
  const u = {
    ...backdropUniforms(textures),
    uNoise: { value: noise },
    clockTime: { value: 0 },
    storm: { value: 1 },
    sun: { value: 0 },
    night: { value: 0 },
    surfaceDepth: { value: surface.depthTexture },
    surfaceMatrix: {
      value: new T.Matrix4().multiplyMatrices(
        top.projectionMatrix,
        top.matrixWorldInverse,
      ),
    },
    sunDir: { value: sunDirection.clone() },
    sunColor: { value: new T.Color() },
    skyTop: { value: new T.Color() },
    skyLow: { value: new T.Color() },
    hazeColor: { value: new T.Color() },
    depth: { value: sceneRT.depthTexture },
    sceneColor: { value: sceneRT.texture },
    cloudMap: { value: cloudRT.texture },
    cloudSize: { value: new T.Vector2(1, 1) },
    screen: { value: new T.Vector2(1, 1) },
    eye: { value: cam.position },
    orientation: { value: cam.matrixWorld },
    invProj: { value: cam.projectionMatrixInverse },
    cameraNear: { value: cam.near },
    cameraFar: { value: cam.far },
    marchMax: { value: CLOUD.march },
    steps: { value: 40 },
    pixelScale: { value: 600 },
  };
  if (import.meta.env.DEV) window.__u = u;
  const fullscreen = (fragmentShader, uniforms = u) => {
    const m = new T.Mesh(
      new T.PlaneGeometry(2, 2),
      new T.ShaderMaterial({
        uniforms,
        vertexShader: quadVertex,
        fragmentShader,
        depthTest: false,
        depthWrite: false,
      }),
    );
    m.frustumCulled = false;
    return m;
  };
  const cloudPass = fullscreen(cloudMarch);
  cloudPass.material.toneMapped = false;
  const composite = fullscreen(compositeFragment);

  // --- environment for image-based lighting and refraction ------------------------
  const envRT = new T.WebGLRenderTarget(512, 256, {
    type: hdr,
    depthBuffer: false,
  });
  const envQuad = fullscreen(envFragment);
  envQuad.material.toneMapped = false;
  const pmrem = new T.PMREMGenerator(renderer);
  let envTarget = null,
    envKey = "",
    envAge = 1e9;
  function refreshEnvironment(force) {
    const k = [u.storm.value, u.sun.value, u.night.value]
      .concat(u.sunDir.value.y)
      .map((v) => v.toFixed(2))
      .join();
    if (!force && (k === envKey || (!reduced && envAge < 0.2))) return;
    envKey = k;
    envAge = 0;
    renderer.setRenderTarget(envRT);
    renderer.render(envQuad, cam);
    renderer.setRenderTarget(null);
    const next = pmrem.fromEquirectangular(envRT.texture, envTarget);
    scene.environment = next.texture;
    if (envTarget !== next) envTarget?.dispose();
    envTarget = next;
  }

  // --- particles --------------------------------------------------------------------
  let seed = 777;
  const rand = () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const flakeGeo = new T.BufferGeometry();
  flakeGeo.setAttribute(
    "position",
    new T.BufferAttribute(Float32Array.from({ length: 3 * 24000 }, rand), 3),
  );
  flakeGeo.setAttribute(
    "seed",
    new T.BufferAttribute(
      Float32Array.from({ length: 4 * 24000 }, (_, i) =>
        i % 4 === 3 ? Number(i >= 4 * 2450) : rand(),
      ),
      4,
    ),
  );
  const flakes = new T.Points(
    flakeGeo,
    new T.ShaderMaterial({
      uniforms: u,
      vertexShader: flakeVertex,
      fragmentShader: flakeFragment,
      transparent: true,
      depthTest: false,
      depthWrite: false,
    }),
  );
  flakes.frustumCulled = false;
  const overlay = new T.Scene();
  overlay.add(flakes);

  // --- landmarks -----------------------------------------------------------------------
  const at = (name) =>
    rock.getObjectByName(name).getWorldPosition(new T.Vector3());
  poi = landmarks([
    {
      title: "风口",
      anchor: at("POI_WindPass"),
      range: [50, 58],
      note: "风从垭口一侧灌进来，把背风面的雪压成悬在岩脊上的雪檐。迎风的片岩层理几乎不留雪，雪粉被不断扯离檐口。",
    },
    {
      title: "蓝冰",
      anchor: at("POI_BlueIce"),
      range: [50, 56],
      note: "冰川冰经多年压实挤走气泡，吸收红光后呈深青蓝色。新鲜断面湿滑反光，薄边能透出背后的天光。",
    },
    {
      title: "主峰",
      anchor: summitPosition(new T.Vector3()),
      range: [70, 84],
      far: true,
      note: "从尼泊尔梅拉峰顶望向昆布喜马拉雅。斜阳照亮山脊，背光的雪坡仍映着蓝色天光。",
    },
  ]);

  let budget = 2200000;
  function resize() {
    const ratio = Math.min(
      devicePixelRatio,
      2,
      Math.sqrt(budget / (innerWidth * innerHeight)),
    );
    renderer.setPixelRatio(ratio);
    renderer.setSize(innerWidth, innerHeight, false);
    sceneRT.setSize(canvas.width, canvas.height);
    const cw = Math.ceil(canvas.width / 2),
      ch = Math.ceil(canvas.height / 2);
    cloudRT.setSize(cw, ch);
    u.cloudSize.value.set(cw, ch);
    u.screen.value.set(canvas.width, canvas.height);
    u.steps.value = budget < 900000 ? 42 : 76;
  }
  resize();
  window.addEventListener("resize", resize);

  // The cover has no ice, shadows or snow. Draw an entry frame under
  // the loading screen to compile the actual transmission + PMREM passes.
  $("#status").textContent = "正在准备风口…";

  const timer = new T.Timer();
  timer.connect(document);
  let prevShotAbove = true,
    frames = 0,
    seconds = 0,
    prevCover = true,
    lastFrame = "",
    shownPan = 0,
    shownTilt = 0,
    drawn = 0;
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      playing = false;
      travel = null;
      target = p;
      sync();
    }
  });
  const sunView = dressed.shared.sunView.value;
  const shadowDirection = new T.Vector3();
  const passLight = new T.Vector3(-0.42, 0.61, -0.72);
  draw(0, true);
  timer.reset();
  renderer.setAnimationLoop(() => {
    timer.update();
    const dt = Math.min(0.15, timer.getDelta());
    envAge += dt;
    if (playing) {
      target = p = Math.min(84, p + (dt * 34) / duration);
      if (p === 84) playing = false;
      sync();
    } else if (travel) {
      travel.time += dt;
      p = lerp(
        travel.from,
        target,
        smoothstep(travel.time, 0, travel.duration),
      );
      if (travel.time >= travel.duration) {
        p = target;
        travel = null;
      }
      sync();
    } else if (p !== target) {
      p = lerp(p, target, 1 - Math.exp(-dt * 10));
      if (Math.abs(p - target) < 0.005) p = target;
      sync();
    }
    draw(dt);
  });

  function draw(dt, warming = false) {
    if (reduced && !warming) {
      const key = [
        cover,
        clean,
        playing,
        poi.active,
        p,
        pan,
        tilt,
        weather,
        canvas.width,
        canvas.height,
      ].join(",");
      if (key === lastFrame) return;
      lastFrame = key;
    }

    // Camera on the authored route.
    const shot = warming ? 50 : cover ? 76 : p;
    const view = pose(shot, reduced);
    const { eye } = view;
    const follow = (value, goal) =>
      reduced || Math.abs(value - goal) < 1e-5
        ? goal
        : T.MathUtils.damp(value, goal, 10, dt);
    shownPan = follow(shownPan, pan);
    shownTilt = follow(shownTilt, tilt);
    frameCamera(
      cam,
      view,
      innerWidth / innerHeight,
      cover && !warming,
      shownPan,
      shownTilt,
      poi.focus(dt, reduced),
      coverage,
    );
    if (!warming)
      poi.update(cam, p, !cover && !playing && !clean && p === target, weather);

    // Weather.
    const auto = warming || weather === "auto";
    const stormGoal = auto
      ? 1 - smoothstep(shot, 59, 65.5)
      : weather === "snow"
        ? 1 - 0.28 * smoothstep(shot, 60, 69)
        : 0;
    const glowGoal = auto
      ? smoothstep(shot, 63, 76)
      : Number(weather === "gold");
    relock = Math.max(0, relock - dt);
    const mix =
      reduced || !drawn || prevCover !== cover || (auto && !relock)
        ? 1
        : 1 - Math.exp(-dt * 3.4);
    prevCover = cover;
    u.storm.value = lerp(u.storm.value, stormGoal, mix);
    u.sun.value = lerp(u.sun.value, glowGoal, mix);
    u.night.value = lerp(
      u.night.value,
      Number(!warming && weather === "night"),
      mix,
    );
    const w = weatherColors(u.storm.value, u.sun.value, u.night.value);
    u.sunColor.value.setRGB(...w.sun).multiplyScalar(w.sunI);
    const light = u.sunDir.value.copy(sunDirection);
    if (eye.y < 90) {
      // Light entering through the open end of the pass.
      const gap = 1 - smoothstep(eye.y, 30, 90);
      light.lerp(passLight, gap * (0.62 + 0.38 * u.storm.value)).normalize();
    }
    rock.visible = eye.y < 90;
    if (rock.visible && shadowDirection.distanceToSquared(light) > 1e-6) {
      sun.position.copy(light).multiplyScalar(140).add(rockCenter);
      shadowDirection.copy(light);
      renderer.shadowMap.needsUpdate = true;
    }
    u.skyTop.value.setRGB(...w.top);
    u.skyLow.value.setRGB(...w.low);
    u.hazeColor.value.setRGB(...w.haze);
    sun.color.setRGB(...w.sun);
    sun.intensity = w.sunI * 1.15;
    scene.environmentIntensity = lerp(1, 0.75, u.night.value);
    dressed.shared.rimColor.value
      .setRGB(...w.rim)
      .multiplyScalar(0.55 * (1 - 0.6 * u.storm.value));
    sunView.copy(light).transformDirection(cam.matrixWorldInverse);
    if (reduced || (prevShotAbove && shot < 50.4)) {
      u.clockTime.value = duration * fraction(shot);
    } else u.clockTime.value += dt;
    if (rock.visible) refreshEnvironment(!envTarget || prevShotAbove || !drawn);
    prevShotAbove = eye.y >= 90;

    // Passes.
    renderer.setRenderTarget(sceneRT);
    renderer.clear();
    renderer.render(scene, cam);
    renderer.setRenderTarget(cloudRT);
    renderer.render(cloudPass, cam);
    renderer.setRenderTarget(null);
    renderer.clear();
    renderer.render(composite, cam);
    u.pixelScale.value = canvas.height / (2 * Math.tan((cam.fov * deg) / 2));
    if (u.storm.value > 0.01) renderer.render(overlay, cam);
    if (warming) return;
    $("#status").hidden = true;
    if (++drawn === 1) document.body.dataset.ready = "1";
    frames++;
    seconds += dt;
    if (seconds > 2.5) {
      if (frames / seconds < 40 && budget > 700000 && !reduced) {
        budget *= 0.7;
        resize();
      }
      frames = seconds = 0;
    }
  }
}
start().catch((error) => {
  console.error(error);
  $("#status").innerHTML =
    '场景加载失败，请用启用 WebGL 2 的浏览器打开。<button onclick="location.reload()">重新加载</button>';
});
