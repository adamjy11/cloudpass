import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { RectAreaLightUniformsLib } from "three/addons/lights/RectAreaLightUniformsLib.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { CAMERA_CHAPTERS, PART_METADATA, THEMES } from "../config/themes.js";
import { createCinematicStudioEnvironment, createStudioMicroTextures } from "./cinematicEnvironment.js";
import {
  CinematicGradeShader,
  createBackdropDomeMaterial,
  createCoreAuraMaterial,
  createDustMotesSystem,
  createVolumetricBeamMaterial,
} from "./cinematicShaders.js";

export class ThreeStage {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.callbacks = callbacks;
    this.activeTheme = THEMES.obsidian;
    this.scrollProgress = 0;
    this.freeOrbit = false;
    this.paused = false;
    this.wireframe = false;
    this.postProcessingEnabled = true;

    this.pointer = new THREE.Vector2(99, 99);
    this.pointerActive = false;
    this.raycaster = new THREE.Raycaster();
    this.interactiveMeshes = [];
    this.hoveredMesh = null;
    this.selectedMesh = null;
    this.focusOverride = null;
    this.mixer = null;
    this.modelRoot = null;
    this.meshMaterials = [];
    this.fpsFrames = 0;
    this.fpsAccum = 0;

    this._desiredCamPos = new THREE.Vector3(...CAMERA_CHAPTERS[0].pos);
    this._desiredTarget = new THREE.Vector3(...CAMERA_CHAPTERS[0].target);

    // Theme transition color targets
    this._bgTarget = new THREE.Color(this.activeTheme.background);
    this._fogTarget = new THREE.Color(this.activeTheme.fogColor);
    this._backdropTopTarget = new THREE.Color(this.activeTheme.backdropTop);
    this._backdropHorizonTarget = new THREE.Color(this.activeTheme.backdropHorizon);
    this._backdropGlowTarget = new THREE.Color(this.activeTheme.backdropGlow);
    this._hemiSkyTarget = new THREE.Color(this.activeTheme.hemiSky);
    this._hemiGroundTarget = new THREE.Color(this.activeTheme.hemiGround);
    this._keyTarget = new THREE.Color(this.activeTheme.keyLight.color);
    this._spotTarget = new THREE.Color(this.activeTheme.spotLight.color);
    this._rimTarget = new THREE.Color(this.activeTheme.rimLight.color);
    this._softboxKeyTarget = new THREE.Color(this.activeTheme.softboxKey.color);
    this._softboxRimTarget = new THREE.Color(this.activeTheme.softboxRim.color);
    this._coreLightTarget = new THREE.Color(this.activeTheme.coreLight.color);
    this._beamTarget = new THREE.Color(this.activeTheme.beamColor);
    this._floorTarget = new THREE.Color(this.activeTheme.floorTint);
    this._particleTarget = new THREE.Color(this.activeTheme.particleColor);
    this._coreEmissiveTarget = new THREE.Color(this.activeTheme.coreEmissive);
    this._accentEmissiveTarget = new THREE.Color(this.activeTheme.accentEmissive);

    this._initRenderer();
    this._initScene();
    this._initLighting();
    this._initStageAndAtmosphere();
    this._initPostProcessing();
    this._initControls();
    this._bindEvents();
  }

  _initRenderer() {
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = this.activeTheme.exposure;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;

    // Initialize RectAreaLight LTC lookup textures for studio softboxes
    RectAreaLightUniformsLib.init();

    this.timer = new THREE.Timer();
    this.timer.connect(document);
  }

  _initScene() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(this.activeTheme.background);
    this.scene.fog = new THREE.FogExp2(this.activeTheme.fogColor, this.activeTheme.fogDensity);

    // High-contrast studio softbox IBL environment
    this.envTexture = createCinematicStudioEnvironment(this.renderer);
    this.scene.environment = this.envTexture;
    this.scene.environmentIntensity = this.activeTheme.envIntensity;

    // Procedural offline micro-textures for floor, contact shadow & brushed metals
    this.microTextures = createStudioMicroTextures();

    this.camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 0.1, 120);
    this.camera.position.set(...CAMERA_CHAPTERS[0].pos);
  }

  _initLighting() {
    // 1. Subtle hemisphere bounce for shadow floor legibility
    this.hemiLight = new THREE.HemisphereLight(
      this.activeTheme.hemiSky,
      this.activeTheme.hemiGround,
      this.activeTheme.hemiIntensity,
    );
    this.scene.add(this.hemiLight);

    // 2. Primary sculpted key directional light with tight 2048px PCF shadows
    this.keyLight = new THREE.DirectionalLight(this.activeTheme.keyLight.color, this.activeTheme.keyLight.intensity);
    this.keyLight.position.set(4.6, 7.2, 4.4);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(2048, 2048);
    this.keyLight.shadow.camera.near = 1.0;
    this.keyLight.shadow.camera.far = 18.0;
    this.keyLight.shadow.camera.left = -3.4;
    this.keyLight.shadow.camera.right = 3.4;
    this.keyLight.shadow.camera.top = 3.6;
    this.keyLight.shadow.camera.bottom = -3.2;
    this.keyLight.shadow.normalBias = 0.022;
    this.keyLight.shadow.bias = -0.0002;
    this.keyLight.shadow.radius = 3.2;
    this.keyLight.shadow.intensity = 0.85;
    this.scene.add(this.keyLight);

    // 3. Dramatic overhead theatrical gallery SpotLight (candela units, inverse-square decay)
    this.spotLight = new THREE.SpotLight(
      this.activeTheme.spotLight.color,
      this.activeTheme.spotLight.intensity,
      16,
      Math.PI / 5.2,
      0.72,
      2,
    );
    this.spotLight.position.set(0.35, 6.2, 0.45);
    this.spotLight.target.position.set(0.0, 0.9, 0.0);
    this.spotLight.castShadow = true;
    this.spotLight.shadow.mapSize.set(1024, 1024);
    this.spotLight.shadow.focus = 0.88;
    this.spotLight.shadow.normalBias = 0.02;
    this.spotLight.shadow.bias = -0.0002;
    this.scene.add(this.spotLight);
    this.scene.add(this.spotLight.target);

    // 4. Crisp cool/accent rim directional light separating dark obsidian silhouette from backdrop
    this.rimLight = new THREE.DirectionalLight(this.activeTheme.rimLight.color, this.activeTheme.rimLight.intensity);
    this.rimLight.position.set(-5.2, 3.8, -4.6);
    this.scene.add(this.rimLight);

    // 5. Dual studio RectAreaLight softboxes for authentic stretched metallic specular gradients
    this.softboxKey = new THREE.RectAreaLight(
      this.activeTheme.softboxKey.color,
      this.activeTheme.softboxKey.intensity,
      3.8,
      5.2,
    );
    this.softboxKey.position.set(4.8, 3.0, 2.8);
    this.softboxKey.lookAt(0, 1.45, 0);
    this.scene.add(this.softboxKey);

    this.softboxRim = new THREE.RectAreaLight(
      this.activeTheme.softboxRim.color,
      this.activeTheme.softboxRim.intensity,
      3.4,
      5.6,
    );
    this.softboxRim.position.set(-4.8, 2.7, -3.2);
    this.softboxRim.lookAt(0, 1.45, 0);
    this.scene.add(this.softboxRim);

    // 6. Dynamic crystal-core internal bounce light (candela-scaled, illuminates rotating inner rings!)
    this.coreLight = new THREE.PointLight(
      this.activeTheme.coreLight.color,
      this.activeTheme.coreLight.intensity,
      7.5,
      2,
    );
    this.coreLight.position.set(0.0, 1.55, 0.0);
    this.scene.add(this.coreLight);
  }

  _initStageAndAtmosphere() {
    // 1. Studio infinity cyclorama dome
    this.backdropMat = createBackdropDomeMaterial(
      this.activeTheme.backdropTop,
      this.activeTheme.backdropHorizon,
      this.activeTheme.backdropGlow,
    );
    this.backdropMat.uniforms.uGlowStrength.value = this.activeTheme.backdropGlowStrength;
    this.backdropDome = new THREE.Mesh(new THREE.SphereGeometry(42, 32, 24), this.backdropMat);
    this.scene.add(this.backdropDome);

    // 2. Reflective engraved architectural gallery floor
    const floorGeo = new THREE.CircleGeometry(8.5, 96);
    floorGeo.rotateX(-Math.PI / 2);
    this.floorMat = new THREE.MeshPhysicalMaterial({
      color: this.activeTheme.floorTint,
      roughness: 0.72,
      roughnessMap: this.microTextures.floorRoughness,
      bumpMap: this.microTextures.floorBump,
      bumpScale: 0.015,
      metalness: 0.42,
      clearcoat: 0.42,
      clearcoatRoughness: 0.24,
      transparent: true,
      alphaMap: this.microTextures.floorAlpha,
      depthWrite: false,
    });
    this.floor = new THREE.Mesh(floorGeo, this.floorMat);
    this.floor.position.y = -0.004;
    this.floor.receiveShadow = true;
    this.scene.add(this.floor);

    // 3. Soft grounded contact shadow beneath SM_Pedestal
    const contactGeo = new THREE.PlaneGeometry(3.45, 3.45);
    contactGeo.rotateX(-Math.PI / 2);
    this.contactShadowMat = new THREE.MeshBasicMaterial({
      map: this.microTextures.contactShadow,
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
    });
    this.contactShadow = new THREE.Mesh(contactGeo, this.contactShadowMat);
    this.contactShadow.position.y = 0.002;
    this.scene.add(this.contactShadow);

    // 4. Precision luminous architectural floor rings (outer reference + inner rotating telemetry arc)
    const outerRingGeo = new THREE.RingGeometry(1.74, 1.768, 96);
    outerRingGeo.rotateX(-Math.PI / 2);
    this.floorRingMat = new THREE.MeshBasicMaterial({
      color: this.activeTheme.particleColor,
      transparent: true,
      opacity: 0.34,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.floorRing = new THREE.Mesh(outerRingGeo, this.floorRingMat);
    this.floorRing.position.y = 0.005;
    this.scene.add(this.floorRing);

    const accentArcGeo = new THREE.RingGeometry(2.38, 2.405, 64, 1, 0, Math.PI * 0.65);
    accentArcGeo.rotateX(-Math.PI / 2);
    this.floorArcMat = new THREE.MeshBasicMaterial({
      color: this.activeTheme.coreEmissive,
      transparent: true,
      opacity: 0.26,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.floorArcGroup = new THREE.Group();
    this.floorArcGroup.position.y = 0.006;
    const arcA = new THREE.Mesh(accentArcGeo, this.floorArcMat);
    const arcB = new THREE.Mesh(accentArcGeo, this.floorArcMat);
    arcB.rotation.y = Math.PI;
    this.floorArcGroup.add(arcA, arcB);
    this.scene.add(this.floorArcGroup);

    // 5. Volumetric overhead spotlight shaft (god-ray cone)
    const beamGeo = new THREE.CylinderGeometry(0.42, 2.75, 6.2, 48, 1, true);
    this.beamMat = createVolumetricBeamMaterial(this.activeTheme.beamColor, this.activeTheme.beamOpacity);
    this.volumetricBeam = new THREE.Mesh(beamGeo, this.beamMat);
    this.volumetricBeam.position.set(0.16, 3.1, 0.2);
    this.volumetricBeam.rotation.z = 0.055;
    this.volumetricBeam.rotation.x = -0.065;
    this.scene.add(this.volumetricBeam);

    // 6. Subtle Fresnel energy halo surrounding the crystal core
    this.coreAuraMat = createCoreAuraMaterial(this.activeTheme.coreEmissive);
    this.coreAura = new THREE.Mesh(new THREE.SphereGeometry(0.49, 32, 24), this.coreAuraMat);
    this.coreAura.position.set(0.0, 1.55, 0.0);
    this.scene.add(this.coreAura);

    // 7. Atmospheric dust motes & bokeh particles
    this.dustMotes = createDustMotesSystem(240, this.activeTheme.particleColor);
    this.dustMotes.material.uniforms.uOpacity.value = this.activeTheme.particleOpacity;
    this.scene.add(this.dustMotes);
  }

  _initPostProcessing() {
    const w = window.innerWidth;
    const h = window.innerHeight;

    // MSAA HalfFloat render target so edges remain crisp inside EffectComposer
    this.composerTarget = new THREE.WebGLRenderTarget(w, h, {
      type: THREE.HalfFloatType,
      samples: 4,
    });
    this.composer = new EffectComposer(this.renderer, this.composerTarget);
    this.composer.setSize(w, h);

    this.renderPass = new RenderPass(this.scene, this.camera);
    this.composer.addPass(this.renderPass);

    this.bloomPass = new UnrealBloomPass(
      new THREE.Vector2(w, h),
      this.activeTheme.bloom.strength,
      this.activeTheme.bloom.radius,
      this.activeTheme.bloom.threshold,
    );
    this.composer.addPass(this.bloomPass);

    this.gradePass = new ShaderPass(CinematicGradeShader);
    this.gradePass.uniforms.uVignetteOffset.value = this.activeTheme.vignette.offset;
    this.gradePass.uniforms.uVignetteDarkness.value = this.activeTheme.vignette.darkness;
    this.composer.addPass(this.gradePass);

    // OutputPass applies ACESFilmicToneMapping + sRGB conversion once at the end of the chain
    this.outputPass = new OutputPass();
    this.composer.addPass(this.outputPass);
  }

  _initControls() {
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 2.0;
    this.controls.maxDistance = 10.5;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.target.set(...CAMERA_CHAPTERS[0].target);
    this.controls.enabled = false;
  }

  _bindEvents() {
    this._onResize = () => {
      const w = window.innerWidth;
      const h = window.innerHeight;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
      this.composer.setSize(w, h);
      this.dustMotes.material.uniforms.uPixelRatio.value = Math.min(window.devicePixelRatio, 2);
    };

    this._onPointerMove = (e) => {
      this.pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
      this.pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
      this.pointerActive = true;
    };

    this._onClick = (e) => {
      if (e.target !== this.canvas) return;
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObjects(this.interactiveMeshes, false);
      if (hits.length > 0) {
        this.selectPartByName(hits[0].object.name, false);
      } else {
        this.selectedMesh = null;
        this.focusOverride = null;
      }
    };

    window.addEventListener("resize", this._onResize);
    window.addEventListener("pointermove", this._onPointerMove);
    window.addEventListener("click", this._onClick);
  }

  async loadHeroAsset(url) {
    const loader = new GLTFLoader()
      .setDRACOLoader(new DRACOLoader())
      .setMeshoptDecoder(MeshoptDecoder);

    const gltf = await loader.loadAsync(url);
    this.modelRoot = gltf.scene;
    let totalTris = 0;

    this.modelRoot.traverse((child) => {
      if (child.isMesh) {
        child.castShadow = true;
        child.receiveShadow = true;
        this.interactiveMeshes.push(child);

        const geo = child.geometry;
        if (geo.index) {
          totalTris += geo.index.count / 3;
        } else if (geo.attributes.position) {
          totalTris += geo.attributes.position.count / 3;
        }

        const mats = Array.isArray(child.material) ? child.material : [child.material];
        for (const m of mats) {
          if (!m) continue;
          this._enhancePbrMaterial(m);
          m.userData.baseEmissiveIntensity = m.emissiveIntensity ?? 1.0;
          this.meshMaterials.push({ mesh: child, material: m });
        }
      }
    });

    this.scene.add(this.modelRoot);

    if (gltf.animations && gltf.animations.length > 0) {
      this.mixer = new THREE.AnimationMixer(this.modelRoot);
      for (const clip of gltf.animations) {
        this.mixer.clipAction(clip).play();
      }
    }

    this.applyTheme(this.activeTheme.id, true);

    if (this.callbacks.onLoaded) {
      this.callbacks.onLoaded({
        meshes: this.interactiveMeshes.length,
        tris: Math.round(totalTris),
        clips: gltf.animations.length,
      });
    }
  }

  _enhancePbrMaterial(mat) {
    // Apply subtle machined brushed-metal roughness variation & refine studio specular response
    if (mat.name === "M_ObsidianMetal") {
      mat.roughness = 0.34;
      mat.metalness = 0.9;
      mat.roughnessMap = this.microTextures.brushedMetalRoughness;
      mat.needsUpdate = true;
    } else if (mat.name === "M_BrushedGold") {
      mat.roughness = 0.28;
      mat.metalness = 0.96;
      mat.roughnessMap = this.microTextures.brushedMetalRoughness;
      mat.needsUpdate = true;
    } else if (mat.name === "M_TitaniumCage") {
      mat.roughness = 0.26;
      mat.metalness = 0.94;
      mat.roughnessMap = this.microTextures.brushedMetalRoughness;
      mat.needsUpdate = true;
    } else if (mat.name === "M_CeramicWhite") {
      mat.roughness = 0.16;
      mat.metalness = 0.08;
      mat.needsUpdate = true;
    } else if (mat.name === "M_EmissiveCore") {
      mat.roughness = 0.08;
      mat.metalness = 0.15;
      mat.needsUpdate = true;
    }
  }

  setScrollProgress(progress) {
    this.scrollProgress = THREE.MathUtils.clamp(progress, 0, 1);
  }

  setFreeOrbit(enabled) {
    this.freeOrbit = enabled;
    this.controls.enabled = enabled;
    if (enabled) {
      this.focusOverride = null;
    }
  }

  setCameraView(pos, target) {
    this.focusOverride = null;
    this._desiredCamPos.set(pos[0], pos[1], pos[2]);
    this._desiredTarget.set(target[0], target[1], target[2]);
    this.camera.position.copy(this._desiredCamPos);
    this.controls.target.copy(this._desiredTarget);
    this.camera.lookAt(this.controls.target);
    this.controls.update();
  }

  setWireframe(enabled) {
    this.wireframe = enabled;
    for (const { material } of this.meshMaterials) {
      material.wireframe = enabled;
    }
  }

  setPostProcessing(enabled) {
    this.postProcessingEnabled = enabled;
    this.bloomPass.enabled = enabled;
    this.gradePass.enabled = enabled;
    this.volumetricBeam.visible = enabled;
    this.coreAura.visible = enabled;
  }

  setPaused(paused) {
    this.paused = paused;
  }

  resetCamera() {
    this.focusOverride = null;
    this.selectedMesh = null;
    const targetChapter = CAMERA_CHAPTERS[0];
    this._desiredCamPos.set(...targetChapter.pos);
    this._desiredTarget.set(...targetChapter.target);
    if (this.freeOrbit) {
      this.camera.position.copy(this._desiredCamPos);
      this.controls.target.copy(this._desiredTarget);
      this.controls.update();
    }
  }

  selectPartByName(name, moveCamera = true) {
    const mesh = this.interactiveMeshes.find((m) => m.name === name);
    if (!mesh) return;
    this.selectedMesh = mesh;

    if (moveCamera) {
      const worldPos = new THREE.Vector3();
      mesh.getWorldPosition(worldPos);
      this.focusOverride = {
        pos: worldPos.clone().add(new THREE.Vector3(2.15, 0.92, 2.45)),
        target: worldPos.clone(),
      };
    }

    this._emitPartInfo(mesh);
  }

  _emitPartInfo(mesh) {
    if (!this.callbacks.onPartInspect || !mesh) return;
    const meta = PART_METADATA[mesh.name] || {
      title: mesh.name,
      desc: "Blender 导出网格部件。",
    };
    const mat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    const geo = mesh.geometry;
    const tris = geo.index
      ? Math.round(geo.index.count / 3)
      : geo.attributes.position
        ? Math.round(geo.attributes.position.count / 3)
        : 0;
    this.callbacks.onPartInspect({
      name: mesh.name,
      title: meta.title,
      desc: meta.desc,
      material: mat?.name || "Standard",
      tris,
    });
  }

  applyTheme(themeId, immediate = false) {
    const theme = THEMES[themeId];
    if (!theme) return;
    this.activeTheme = theme;

    this._bgTarget.setHex(theme.background);
    this._fogTarget.setHex(theme.fogColor);
    this._backdropTopTarget.setHex(theme.backdropTop);
    this._backdropHorizonTarget.setHex(theme.backdropHorizon);
    this._backdropGlowTarget.setHex(theme.backdropGlow);
    this._hemiSkyTarget.setHex(theme.hemiSky);
    this._hemiGroundTarget.setHex(theme.hemiGround);
    this._keyTarget.setHex(theme.keyLight.color);
    this._spotTarget.setHex(theme.spotLight.color);
    this._rimTarget.setHex(theme.rimLight.color);
    this._softboxKeyTarget.setHex(theme.softboxKey.color);
    this._softboxRimTarget.setHex(theme.softboxRim.color);
    this._coreLightTarget.setHex(theme.coreLight.color);
    this._beamTarget.setHex(theme.beamColor);
    this._floorTarget.setHex(theme.floorTint);
    this._particleTarget.setHex(theme.particleColor);
    this._coreEmissiveTarget.setHex(theme.coreEmissive);
    this._accentEmissiveTarget.setHex(theme.accentEmissive);

    if (immediate) {
      this.scene.background.copy(this._bgTarget);
      this.scene.fog.color.copy(this._fogTarget);
      this.scene.fog.density = theme.fogDensity;
      this.scene.environmentIntensity = theme.envIntensity;
      this.renderer.toneMappingExposure = theme.exposure;

      this.backdropMat.uniforms.uTopColor.value.copy(this._backdropTopTarget);
      this.backdropMat.uniforms.uHorizonColor.value.copy(this._backdropHorizonTarget);
      this.backdropMat.uniforms.uGlowColor.value.copy(this._backdropGlowTarget);
      this.backdropMat.uniforms.uGlowStrength.value = theme.backdropGlowStrength;

      this.hemiLight.color.copy(this._hemiSkyTarget);
      this.hemiLight.groundColor.copy(this._hemiGroundTarget);
      this.hemiLight.intensity = theme.hemiIntensity;

      this.keyLight.color.copy(this._keyTarget);
      this.keyLight.intensity = theme.keyLight.intensity;
      this.spotLight.color.copy(this._spotTarget);
      this.spotLight.intensity = theme.spotLight.intensity;
      this.rimLight.color.copy(this._rimTarget);
      this.rimLight.intensity = theme.rimLight.intensity;
      this.softboxKey.color.copy(this._softboxKeyTarget);
      this.softboxKey.intensity = theme.softboxKey.intensity;
      this.softboxRim.color.copy(this._softboxRimTarget);
      this.softboxRim.intensity = theme.softboxRim.intensity;
      this.coreLight.color.copy(this._coreLightTarget);
      this.coreLight.intensity = theme.coreLight.intensity;

      this.beamMat.uniforms.uColor.value.copy(this._beamTarget);
      this.beamMat.uniforms.uOpacity.value = theme.beamOpacity;
      this.coreAuraMat.uniforms.uColor.value.copy(this._coreEmissiveTarget);

      this.floorMat.color.copy(this._floorTarget);
      this.floorRingMat.color.copy(this._particleTarget);
      this.floorArcMat.color.copy(this._coreEmissiveTarget);
      this.dustMotes.material.uniforms.uColor.value.copy(this._particleTarget);
      this.dustMotes.material.uniforms.uOpacity.value = theme.particleOpacity;

      this.bloomPass.strength = theme.bloom.strength;
      this.bloomPass.radius = theme.bloom.radius;
      this.bloomPass.threshold = theme.bloom.threshold;
      this.gradePass.uniforms.uVignetteOffset.value = theme.vignette.offset;
      this.gradePass.uniforms.uVignetteDarkness.value = theme.vignette.darkness;

      for (const { material } of this.meshMaterials) {
        if (material.name === "M_EmissiveCore" && material.emissive) {
          material.emissive.copy(this._coreEmissiveTarget);
          material.emissiveIntensity = theme.coreEmissiveIntensity;
        } else if (material.name === "M_AccentCyan" && material.emissive) {
          material.emissive.copy(this._accentEmissiveTarget);
          material.emissiveIntensity = theme.accentEmissiveIntensity;
        }
      }
    }
  }

  _updateScrollCamera(dt) {
    if (this.freeOrbit) {
      this.controls.update();
      return;
    }

    if (this.focusOverride) {
      this._desiredCamPos.copy(this.focusOverride.pos);
      this._desiredTarget.copy(this.focusOverride.target);
    } else {
      const totalSegments = CAMERA_CHAPTERS.length - 1;
      const scaled = this.scrollProgress * totalSegments;
      const idx = Math.min(Math.floor(scaled), totalSegments - 1);
      const localT = THREE.MathUtils.smoothstep(scaled - idx, 0, 1);

      const from = CAMERA_CHAPTERS[idx];
      const to = CAMERA_CHAPTERS[idx + 1];

      this._desiredCamPos.set(
        THREE.MathUtils.lerp(from.pos[0], to.pos[0], localT),
        THREE.MathUtils.lerp(from.pos[1], to.pos[1], localT),
        THREE.MathUtils.lerp(from.pos[2], to.pos[2], localT),
      );
      this._desiredTarget.set(
        THREE.MathUtils.lerp(from.target[0], to.target[0], localT),
        THREE.MathUtils.lerp(from.target[1], to.target[1], localT),
        THREE.MathUtils.lerp(from.target[2], to.target[2], localT),
      );

      if (this.pointerActive) {
        this._desiredCamPos.x += this.pointer.x * 0.24;
        this._desiredCamPos.y += this.pointer.y * 0.14;
      }
    }

    const damp = 1 - Math.exp(-4.5 * dt);
    this.camera.position.lerp(this._desiredCamPos, damp);
    this.controls.target.lerp(this._desiredTarget, damp);
    this.camera.lookAt(this.controls.target);
  }

  _updateThemeAndAtmosphere(dt, elapsed) {
    const k = 1 - Math.exp(-5.0 * dt);
    const t = this.activeTheme;

    this.scene.background.lerp(this._bgTarget, k);
    this.scene.fog.color.lerp(this._fogTarget, k);
    this.scene.fog.density = THREE.MathUtils.lerp(this.scene.fog.density, t.fogDensity, k);
    this.scene.environmentIntensity = THREE.MathUtils.lerp(this.scene.environmentIntensity, t.envIntensity, k);
    this.renderer.toneMappingExposure = THREE.MathUtils.lerp(this.renderer.toneMappingExposure, t.exposure, k);

    this.backdropMat.uniforms.uTopColor.value.lerp(this._backdropTopTarget, k);
    this.backdropMat.uniforms.uHorizonColor.value.lerp(this._backdropHorizonTarget, k);
    this.backdropMat.uniforms.uGlowColor.value.lerp(this._backdropGlowTarget, k);
    this.backdropMat.uniforms.uGlowStrength.value = THREE.MathUtils.lerp(
      this.backdropMat.uniforms.uGlowStrength.value,
      t.backdropGlowStrength,
      k,
    );

    this.hemiLight.color.lerp(this._hemiSkyTarget, k);
    this.hemiLight.groundColor.lerp(this._hemiGroundTarget, k);
    this.hemiLight.intensity = THREE.MathUtils.lerp(this.hemiLight.intensity, t.hemiIntensity, k);

    this.keyLight.color.lerp(this._keyTarget, k);
    this.keyLight.intensity = THREE.MathUtils.lerp(this.keyLight.intensity, t.keyLight.intensity, k);
    this.spotLight.color.lerp(this._spotTarget, k);
    this.spotLight.intensity = THREE.MathUtils.lerp(this.spotLight.intensity, t.spotLight.intensity, k);
    this.rimLight.color.lerp(this._rimTarget, k);
    this.rimLight.intensity = THREE.MathUtils.lerp(this.rimLight.intensity, t.rimLight.intensity, k);
    this.softboxKey.color.lerp(this._softboxKeyTarget, k);
    this.softboxKey.intensity = THREE.MathUtils.lerp(this.softboxKey.intensity, t.softboxKey.intensity, k);
    this.softboxRim.color.lerp(this._softboxRimTarget, k);
    this.softboxRim.intensity = THREE.MathUtils.lerp(this.softboxRim.intensity, t.softboxRim.intensity, k);

    // Subtle organic breathing on the internal crystal core bounce light
    const pulse = 1.0 + Math.sin(elapsed * 2.1) * 0.14;
    this.coreLight.color.lerp(this._coreLightTarget, k);
    this.coreLight.intensity = THREE.MathUtils.lerp(this.coreLight.intensity, t.coreLight.intensity * pulse, k);
    const coreY = 1.55 + Math.sin(elapsed * 1.25) * 0.08;
    this.coreLight.position.y = coreY;
    this.coreAura.position.y = coreY;

    this.beamMat.uniforms.uColor.value.lerp(this._beamTarget, k);
    this.beamMat.uniforms.uOpacity.value = THREE.MathUtils.lerp(this.beamMat.uniforms.uOpacity.value, t.beamOpacity, k);
    this.beamMat.uniforms.uTime.value = elapsed;

    this.coreAuraMat.uniforms.uColor.value.lerp(this._coreEmissiveTarget, k);
    this.coreAuraMat.uniforms.uTime.value = elapsed;

    this.floorMat.color.lerp(this._floorTarget, k);
    this.floorRingMat.color.lerp(this._particleTarget, k);
    this.floorArcMat.color.lerp(this._coreEmissiveTarget, k);
    if (!this.paused) {
      this.floorArcGroup.rotation.y += dt * 0.18;
    }

    this.dustMotes.material.uniforms.uColor.value.lerp(this._particleTarget, k);
    this.dustMotes.material.uniforms.uOpacity.value = THREE.MathUtils.lerp(
      this.dustMotes.material.uniforms.uOpacity.value,
      t.particleOpacity,
      k,
    );
    this.dustMotes.material.uniforms.uTime.value = elapsed;

    this.bloomPass.strength = THREE.MathUtils.lerp(this.bloomPass.strength, t.bloom.strength, k);
    this.bloomPass.radius = THREE.MathUtils.lerp(this.bloomPass.radius, t.bloom.radius, k);
    this.bloomPass.threshold = THREE.MathUtils.lerp(this.bloomPass.threshold, t.bloom.threshold, k);
    this.gradePass.uniforms.uVignetteOffset.value = THREE.MathUtils.lerp(
      this.gradePass.uniforms.uVignetteOffset.value,
      t.vignette.offset,
      k,
    );
    this.gradePass.uniforms.uVignetteDarkness.value = THREE.MathUtils.lerp(
      this.gradePass.uniforms.uVignetteDarkness.value,
      t.vignette.darkness,
      k,
    );
    this.gradePass.uniforms.uTime.value = elapsed;

    for (const { mesh, material } of this.meshMaterials) {
      if (material.name === "M_EmissiveCore" && material.emissive) {
        material.emissive.lerp(this._coreEmissiveTarget, k);
        material.emissiveIntensity = THREE.MathUtils.lerp(
          material.emissiveIntensity,
          t.coreEmissiveIntensity * pulse,
          k,
        );
      } else if (material.name === "M_AccentCyan" && material.emissive) {
        material.emissive.lerp(this._accentEmissiveTarget, k);
        material.emissiveIntensity = THREE.MathUtils.lerp(
          material.emissiveIntensity,
          t.accentEmissiveIntensity,
          k,
        );
      }

      if (mesh === this.hoveredMesh || mesh === this.selectedMesh) {
        if (material.emissive && material.name !== "M_EmissiveCore" && material.name !== "M_AccentCyan") {
          material.emissive.lerp(this._coreEmissiveTarget, k);
          material.emissiveIntensity = THREE.MathUtils.lerp(material.emissiveIntensity, 0.42, k);
        }
      } else if (material.emissive && material.name !== "M_EmissiveCore" && material.name !== "M_AccentCyan") {
        material.emissiveIntensity = THREE.MathUtils.lerp(material.emissiveIntensity, 0.0, k);
      }
    }
  }

  _updateRaycaster() {
    if (!this.pointerActive || this.interactiveMeshes.length === 0) return;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.interactiveMeshes, false);
    const nextHover = hits.length > 0 ? hits[0].object : null;
    if (nextHover !== this.hoveredMesh) {
      this.hoveredMesh = nextHover;
      this.canvas.style.cursor = nextHover ? "pointer" : this.freeOrbit ? "grab" : "default";
      if (nextHover) {
        this._emitPartInfo(nextHover);
      } else if (this.selectedMesh) {
        this._emitPartInfo(this.selectedMesh);
      }
    }
  }

  start() {
    const animate = () => {
      this.timer.update();
      const dt = Math.min(this.timer.getDelta(), 0.05);
      const elapsed = this.timer.getElapsed();

      if (this.mixer && !this.paused) {
        this.mixer.update(dt);
      }
      if (this.modelRoot && !this.paused) {
        this.modelRoot.rotation.y += dt * 0.14;
      }

      this._updateScrollCamera(dt);
      this._updateThemeAndAtmosphere(dt, elapsed);
      this._updateRaycaster();

      this.composer.render();

      this.fpsFrames += 1;
      this.fpsAccum += dt;
      if (this.fpsAccum >= 0.5) {
        const fps = Math.round(this.fpsFrames / this.fpsAccum);
        if (this.callbacks.onFps) this.callbacks.onFps(fps);
        this.fpsFrames = 0;
        this.fpsAccum = 0;
      }
    };
    this.renderer.setAnimationLoop(animate);
  }

  dispose() {
    this.renderer.setAnimationLoop(null);
    window.removeEventListener("resize", this._onResize);
    window.removeEventListener("pointermove", this._onPointerMove);
    window.removeEventListener("click", this._onClick);
    this.controls.dispose();
    this.timer.dispose();
    this.composer.dispose();
    this.composerTarget?.dispose();
    this.envTexture?.dispose();
    this.microTextures?.dispose();
    this.scene.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          for (const v of Object.values(m)) {
            if (v?.isTexture) v.dispose();
          }
          m.dispose();
        }
      }
      obj.dispose?.();
    });
    this.renderer.dispose();
  }
}
