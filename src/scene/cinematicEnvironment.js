import * as THREE from "three";

/**
 * Builds a custom high-contrast physical studio environment via PMREMGenerator.
 * Unlike the uniformly bright RoomEnvironment, dark charcoal walls paired with
 * HDR softbox strips give metallic bevels crisp cinematic specular separation.
 */
export function createCinematicStudioEnvironment(renderer) {
  const studio = new THREE.Scene();
  studio.background = new THREE.Color(0x06080d);

  const makePanel = (w, h, rgb, pos, lookTarget) => {
    const color = new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.LinearSRGBColorSpace);
    const mat = new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.lookAt(lookTarget[0], lookTarget[1], lookTarget[2]);
    studio.add(mesh);
    return mesh;
  };

  // Large overhead warm-neutral gallery diffuser
  makePanel(10, 6, [3.6, 3.3, 2.9], [0, 7.5, 0.5], [0, 0, 0]);

  // Front-right golden key softbox strip (rakes across brushed gold & beveled obsidian)
  makePanel(3.4, 7.5, [7.2, 5.4, 3.2], [6.5, 3.6, 5.2], [0, 1.4, 0]);

  // Secondary narrow warm kicker highlight
  makePanel(1.2, 5.5, [4.8, 3.6, 2.2], [4.5, 1.8, -5.0], [0, 1.4, 0]);

  // Back-left cool cyan/ice-blue rim softbox strip (sculpts silhouette edges)
  makePanel(3.2, 8.0, [2.1, 4.9, 7.8], [-6.8, 3.4, -4.6], [0, 1.4, 0]);

  // Front-left subtle cool fill card to preserve shadow detail on ceramic & titanium
  makePanel(4.2, 4.0, [1.1, 1.5, 2.1], [-6.0, 2.0, 4.5], [0, 1.2, 0]);

  // Subtle low architectural bounce ring around the horizon
  const ringMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color().setRGB(0.65, 0.58, 0.52, THREE.LinearSRGBColorSpace),
    side: THREE.DoubleSide,
  });
  const horizonRing = new THREE.Mesh(new THREE.CylinderGeometry(9.5, 9.5, 0.7, 36, 1, true), ringMat);
  horizonRing.position.y = 0.6;
  studio.add(horizonRing);

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envRT = pmrem.fromScene(studio, 0.032);
  pmrem.dispose();

  studio.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) obj.material.dispose();
  });

  return envRT.texture;
}

/**
 * Generates procedural studio textures offline (zero external network fetches):
 * - Architectural stage floor radial roughness + bump + alpha fade
 * - Soft contact shadow under the hero pedestal
 * - Fine brushed-metal micro-roughness map for machined PBR highlights
 */
export function createStudioMicroTextures() {
  const floorAlpha = createRadialAlphaTexture(512);
  const floorRoughness = createArchitecturalFloorRoughness(1024);
  const floorBump = createArchitecturalFloorBump(1024);
  const contactShadow = createContactShadowTexture(256);
  const brushedMetalRoughness = createBrushedMetalTexture(512);

  return {
    floorAlpha,
    floorRoughness,
    floorBump,
    contactShadow,
    brushedMetalRoughness,
    dispose() {
      floorAlpha.dispose();
      floorRoughness.dispose();
      floorBump.dispose();
      contactShadow.dispose();
      brushedMetalRoughness.dispose();
    },
  };
}

function createRadialAlphaTexture(size) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const c = size / 2;
  const grad = ctx.createRadialGradient(c, c, size * 0.08, c, c, c);
  grad.addColorStop(0.0, "rgba(255,255,255,1.0)");
  grad.addColorStop(0.42, "rgba(255,255,255,0.88)");
  grad.addColorStop(0.72, "rgba(255,255,255,0.28)");
  grad.addColorStop(0.92, "rgba(255,255,255,0.04)");
  grad.addColorStop(1.0, "rgba(255,255,255,0.0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function createArchitecturalFloorRoughness(size) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const c = size / 2;

  // Base polished dark slate roughness (~0.32 in center, rougher at outer edge)
  const baseGrad = ctx.createRadialGradient(c, c, size * 0.05, c, c, c);
  baseGrad.addColorStop(0.0, "#3b3b3b");
  baseGrad.addColorStop(0.38, "#525252");
  baseGrad.addColorStop(0.75, "#787878");
  baseGrad.addColorStop(1.0, "#9e9e9e");
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, size, size);

  // Subtle concentric lathe-machined sheen bands
  for (let i = 0; i < 180; i++) {
    const r = (i / 180) * c;
    const v = 64 + Math.round(Math.sin(i * 1.7) * 18 + Math.cos(i * 0.43) * 12);
    ctx.strokeStyle = `rgba(${v},${v},${v},0.16)`;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(c, c, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Fine radial architectural seam lines (12 sectors matching the 12-gon pedestal)
  ctx.strokeStyle = "rgba(185,185,185,0.34)";
  ctx.lineWidth = 1.6;
  for (let i = 0; i < 12; i++) {
    const a = (i * Math.PI * 2) / 12;
    ctx.beginPath();
    ctx.moveTo(c + Math.cos(a) * size * 0.14, c + Math.sin(a) * size * 0.14);
    ctx.lineTo(c + Math.cos(a) * size * 0.48, c + Math.sin(a) * size * 0.48);
    ctx.stroke();
  }

  // Precision concentric measurement grooves
  const grooveRadii = [0.165, 0.225, 0.305, 0.395];
  ctx.strokeStyle = "rgba(210,210,210,0.45)";
  ctx.lineWidth = 2.0;
  for (const frac of grooveRadii) {
    ctx.beginPath();
    ctx.arc(c, c, size * frac, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Subtle micro-speckle grain for natural specular breakup
  for (let i = 0; i < 4200; i++) {
    const x = Math.random() * size;
    const y = Math.random() * size;
    const lum = 40 + Math.floor(Math.random() * 95);
    ctx.fillStyle = `rgba(${lum},${lum},${lum},0.12)`;
    ctx.fillRect(x, y, 2, 2);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function createArchitecturalFloorBump(size) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const c = size / 2;

  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, size, size);

  // Subtle recessed architectural rings & radial joints
  ctx.strokeStyle = "#3a3a3a";
  ctx.lineWidth = 2.2;
  for (const frac of [0.165, 0.225, 0.305, 0.395]) {
    ctx.beginPath();
    ctx.arc(c, c, size * frac, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Compass degree ticks around outer exhibition ring
  ctx.strokeStyle = "#555555";
  ctx.lineWidth = 1.4;
  for (let i = 0; i < 72; i++) {
    const a = (i * Math.PI * 2) / 72;
    const inner = i % 6 === 0 ? size * 0.212 : size * 0.218;
    const outer = size * 0.225;
    ctx.beginPath();
    ctx.moveTo(c + Math.cos(a) * inner, c + Math.sin(a) * inner);
    ctx.lineTo(c + Math.cos(a) * outer, c + Math.sin(a) * outer);
    ctx.stroke();
  }

  ctx.strokeStyle = "#484848";
  ctx.lineWidth = 1.5;
  for (let i = 0; i < 12; i++) {
    const a = (i * Math.PI * 2) / 12;
    ctx.beginPath();
    ctx.moveTo(c + Math.cos(a) * size * 0.14, c + Math.sin(a) * size * 0.14);
    ctx.lineTo(c + Math.cos(a) * size * 0.46, c + Math.sin(a) * size * 0.46);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function createContactShadowTexture(size) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const c = size / 2;

  const grad = ctx.createRadialGradient(c, c, size * 0.12, c, c, c);
  grad.addColorStop(0.0, "rgba(0,0,0,0.88)");
  grad.addColorStop(0.45, "rgba(0,0,0,0.62)");
  grad.addColorStop(0.75, "rgba(0,0,0,0.18)");
  grad.addColorStop(1.0, "rgba(0,0,0,0.0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createBrushedMetalTexture(size) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#c4c4c4";
  ctx.fillRect(0, 0, size, size);

  // Fine directional brushed streaks (scalar map -> linear)
  for (let y = 0; y < size; y++) {
    const streak = 178 + Math.round(Math.sin(y * 0.7) * 16 + (Math.random() - 0.5) * 38);
    ctx.fillStyle = `rgb(${streak},${streak},${streak})`;
    ctx.fillRect(0, y, size, 1);
  }

  // Subtle cross micro-variation
  for (let i = 0; i < 1600; i++) {
    const x = Math.random() * size;
    const y = Math.random() * size;
    const w = 12 + Math.random() * 64;
    const lum = 155 + Math.floor(Math.random() * 80);
    ctx.fillStyle = `rgba(${lum},${lum},${lum},0.18)`;
    ctx.fillRect(x, y, w, 1);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}
