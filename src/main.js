import "./styles.css";
import { THEMES } from "./config/themes.js";
import { ThreeStage } from "./scene/ThreeStage.js";

const canvas = document.getElementById("scene-canvas");
const loadingOverlay = document.getElementById("loading-overlay");
const loadingText = document.getElementById("loading-text");
const statAsset = document.getElementById("stat-asset");
const statTris = document.getElementById("stat-tris");
const statClips = document.getElementById("stat-clips");
const statFps = document.getElementById("stat-fps");
const inspectorName = document.getElementById("inspector-name");
const inspectorDesc = document.getElementById("inspector-desc");
const inspectorMat = document.getElementById("inspector-mat");
const inspectorTris = document.getElementById("inspector-tris");

const toggleOrbitBtn = document.getElementById("toggle-orbit");
const enterExploreBtn = document.getElementById("btn-enter-explore");
const cinemaBtn = document.getElementById("btn-cinema");
const wireframeBtn = document.getElementById("btn-wireframe");
const pauseBtn = document.getElementById("btn-pause");
const resetCamBtn = document.getElementById("btn-reset-cam");
const themeSwitcher = document.getElementById("theme-switcher");
const themeCards = document.getElementById("theme-cards");
const navPills = Array.from(document.querySelectorAll(".nav-pill"));
const chapters = Array.from(document.querySelectorAll(".chapter"));
const partChips = Array.from(document.querySelectorAll(".part-chip"));

let currentThemeId = "obsidian";
let freeOrbit = false;
let cinemaPost = true;
let wireframe = false;
let paused = false;

const stage = new ThreeStage(canvas, {
  onLoaded({ meshes, tris, clips }) {
    statAsset.textContent = `hero.glb (${meshes} meshes)`;
    statTris.textContent = tris.toLocaleString();
    statClips.textContent = `${clips} clip${clips === 1 ? "" : "s"}`;
    loadingOverlay.classList.add("hidden");
  },
  onFps(fps) {
    statFps.textContent = `${fps}`;
  },
  onPartInspect({ title, desc, material, tris }) {
    inspectorName.textContent = title;
    inspectorDesc.textContent = desc;
    inspectorMat.textContent = `Material: ${material}`;
    inspectorTris.textContent = `Tris: ${tris.toLocaleString()}`;
  },
});

function setTheme(themeId) {
  const theme = THEMES[themeId];
  if (!theme) return;
  currentThemeId = themeId;
  document.documentElement.dataset.theme = theme.uiTheme;
  stage.applyTheme(themeId);

  document.querySelectorAll("[data-theme-pick]").forEach((el) => {
    el.classList.toggle("active", el.dataset.themePick === themeId);
  });
}

function buildThemeControls() {
  for (const theme of Object.values(THEMES)) {
    const dotBtn = document.createElement("button");
    dotBtn.type = "button";
    dotBtn.className = "theme-dot-btn";
    dotBtn.dataset.themePick = theme.id;
    dotBtn.title = `${theme.name} — ${theme.subtitle}`;
    dotBtn.innerHTML = `<span class="swatch" style="background:${theme.swatch}"></span><span>${theme.name}</span>`;
    dotBtn.addEventListener("click", () => setTheme(theme.id));
    themeSwitcher.appendChild(dotBtn);

    const card = document.createElement("button");
    card.type = "button";
    card.className = "theme-card";
    card.dataset.themePick = theme.id;
    card.innerHTML = `
      <span class="theme-card-swatch" style="background:${theme.swatch}"></span>
      <span class="theme-card-title">${theme.name}</span>
      <span class="theme-card-sub">${theme.subtitle}</span>
    `;
    card.addEventListener("click", () => setTheme(theme.id));
    themeCards.appendChild(card);
  }
  setTheme(currentThemeId);
}

function setFreeOrbitMode(next) {
  freeOrbit = next;
  stage.setFreeOrbit(freeOrbit);
  document.body.classList.toggle("orbit-mode", freeOrbit);
  toggleOrbitBtn.textContent = freeOrbit ? "自由探索：开" : "自由探索：关";
  toggleOrbitBtn.classList.toggle("active", freeOrbit);
  enterExploreBtn.textContent = freeOrbit ? "返回滚动叙事模式" : "开启自由 3D 交互";
}

toggleOrbitBtn.addEventListener("click", () => setFreeOrbitMode(!freeOrbit));
enterExploreBtn.addEventListener("click", () => setFreeOrbitMode(!freeOrbit));

cinemaBtn.addEventListener("click", () => {
  cinemaPost = !cinemaPost;
  stage.setPostProcessing(cinemaPost);
  cinemaBtn.classList.toggle("active", cinemaPost);
});

wireframeBtn.addEventListener("click", () => {
  wireframe = !wireframe;
  stage.setWireframe(wireframe);
  wireframeBtn.classList.toggle("active", wireframe);
});

pauseBtn.addEventListener("click", () => {
  paused = !paused;
  stage.setPaused(paused);
  pauseBtn.textContent = paused ? "继续动画" : "暂停动画";
  pauseBtn.classList.toggle("active", paused);
});

resetCamBtn.addEventListener("click", () => {
  stage.resetCamera();
  partChips.forEach((c) => c.classList.remove("active"));
});

partChips.forEach((chip) => {
  chip.addEventListener("click", () => {
    const partName = chip.dataset.part;
    partChips.forEach((c) => c.classList.toggle("active", c === chip));
    stage.selectPartByName(partName, true);
  });
});

navPills.forEach((pill) => {
  pill.addEventListener("click", () => {
    if (freeOrbit) setFreeOrbitMode(false);
    const idx = Number(pill.dataset.section);
    chapters[idx]?.scrollIntoView({ behavior: "smooth" });
  });
});

function updateScroll() {
  const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
  const progress = Math.min(1, Math.max(0, window.scrollY / maxScroll));
  stage.setScrollProgress(progress);

  const activeIdx = Math.min(chapters.length - 1, Math.round(progress * (chapters.length - 1)));
  navPills.forEach((pill, i) => pill.classList.toggle("active", i === activeIdx));
}

window.addEventListener("scroll", updateScroll, { passive: true });

buildThemeControls();
stage.start();
updateScroll();

window.__studio = {
  stage,
  setTheme,
  setFreeOrbitMode,
};

const modelUrl = `${import.meta.env.BASE_URL}models/hero.glb`;
stage.loadHeroAsset(modelUrl).catch((err) => {
  console.error("Failed to load Blender GLB:", err);
  loadingText.textContent = `加载 hero.glb 失败：${err.message}`;
  statAsset.textContent = "Load error";
});
