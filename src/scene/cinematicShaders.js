import * as THREE from "three";

/**
 * Studio infinity cyclorama backdrop dome (BackSide sphere).
 * Renders a smooth zenith-to-horizon studio falloff + subtle halo behind the hero.
 * Outputs linear color for EffectComposer + OutputPass.
 */
export function createBackdropDomeMaterial(topHex, horizonHex, glowHex) {
  return new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uTopColor: { value: new THREE.Color(topHex) },
      uHorizonColor: { value: new THREE.Color(horizonHex) },
      uGlowColor: { value: new THREE.Color(glowHex) },
      uGlowStrength: { value: 0.34 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldDir = normalize(wp.xyz);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uTopColor;
      uniform vec3 uHorizonColor;
      uniform vec3 uGlowColor;
      uniform float uGlowStrength;
      varying vec3 vWorldDir;

      void main() {
        vec3 d = normalize(vWorldDir);
        float h = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
        float horizonBand = exp(-abs(d.y - 0.06) * 5.2);
        vec3 col = mix(uHorizonColor, uTopColor, smoothstep(0.32, 0.92, h));
        // Subtle radial stage backdrop glow around the lower horizon
        col += uGlowColor * horizonBand * uGlowStrength;
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
}

/**
 * Volumetric overhead theatrical spotlight shaft (god-ray cone).
 * Uses view-angle Fresnel edge softening + vertical attenuation + subtle drifting haze.
 */
export function createVolumetricBeamMaterial(colorHex, opacity = 0.16) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uColor: { value: new THREE.Color(colorHex) },
      uOpacity: { value: opacity },
      uTime: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;

      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uOpacity;
      uniform float uTime;
      varying vec2 vUv;
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;

      void main() {
        vec3 viewDir = normalize(cameraPosition - vWorldPos);
        // Dissolve hard silhouette edges smoothly at grazing angles
        float facing = abs(dot(normalize(vWorldNormal), viewDir));
        float edgeFade = pow(facing, 2.35);

        // Soft vertical fade: brightest near top emitter, feathers smoothly toward floor
        float topFade = smoothstep(1.0, 0.78, vUv.y);
        float bottomFade = smoothstep(0.0, 0.42, vUv.y);
        float verticalAtten = topFade * bottomFade * (0.45 + 0.55 * vUv.y);

        // Gentle animated atmospheric light streaks
        float angle = atan(vWorldPos.z, vWorldPos.x);
        float streak1 = 0.5 + 0.5 * sin(angle * 3.0 + uTime * 0.25 + vUv.y * 2.2);
        float streak2 = 0.5 + 0.5 * cos(angle * 5.0 - uTime * 0.18 + vUv.y * 3.8);
        float haze = 0.72 + 0.28 * (streak1 * 0.6 + streak2 * 0.4);

        float alpha = edgeFade * verticalAtten * haze * uOpacity;
        gl_FragColor = vec4(uColor * alpha, alpha);
      }
    `,
  });
}

/**
 * Delicate Fresnel energy halo wrapping the levitating crystal core.
 */
export function createCoreAuraMaterial(colorHex) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.FrontSide,
    uniforms: {
      uColor: { value: new THREE.Color(colorHex) },
      uTime: { value: 0 },
      uIntensity: { value: 0.42 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uTime;
      uniform float uIntensity;
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;

      void main() {
        vec3 viewDir = normalize(cameraPosition - vWorldPos);
        float fresnel = pow(1.0 - max(dot(normalize(vWorldNormal), viewDir), 0.0), 3.1);
        float pulse = 0.86 + 0.14 * sin(uTime * 2.1);
        float a = fresnel * uIntensity * pulse;
        gl_FragColor = vec4(uColor * a * 1.4, a);
      }
    `,
  });
}

/**
 * Soft circular bokeh dust-motes floating inside the studio light beam & gallery space.
 */
export function createDustMotesSystem(count = 240, colorHex = 0x8ae8ff) {
  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count);
  const phases = new Float32Array(count);
  const speeds = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    // 45% concentrated inside the central spotlight shaft, 55% outer gallery atmosphere
    const inShaft = i < count * 0.45;
    const radius = inShaft ? 0.45 + Math.random() * 2.1 : 2.2 + Math.random() * 6.2;
    const angle = Math.random() * Math.PI * 2;
    const y = inShaft ? 0.35 + Math.random() * 4.5 : 0.25 + Math.random() * 4.8;

    positions[i * 3] = Math.cos(angle) * radius;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = Math.sin(angle) * radius;

    scales[i] = inShaft ? 0.65 + Math.random() * 1.35 : 0.45 + Math.random() * 1.1;
    phases[i] = Math.random() * Math.PI * 2;
    speeds[i] = (0.04 + Math.random() * 0.1) * (i % 2 === 0 ? 1 : -1);
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("aScale", new THREE.BufferAttribute(scales, 1));
  geometry.setAttribute("aPhase", new THREE.BufferAttribute(phases, 1));
  geometry.setAttribute("aSpeed", new THREE.BufferAttribute(speeds, 1));

  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uColor: { value: new THREE.Color(colorHex) },
      uTime: { value: 0 },
      uPixelRatio: { value: Math.min(window.devicePixelRatio, 2) },
      uOpacity: { value: 0.68 },
    },
    vertexShader: /* glsl */ `
      attribute float aScale;
      attribute float aPhase;
      attribute float aSpeed;
      uniform float uTime;
      uniform float uPixelRatio;
      varying float vAlpha;

      void main() {
        // Orbital drift + gentle thermal rise
        float a = uTime * aSpeed;
        float cs = cos(a);
        float sn = sin(a);
        vec3 p = position;
        p.xz = mat2(cs, -sn, sn, cs) * p.xz;
        p.y += sin(uTime * 0.55 + aPhase) * 0.16;

        vec4 mvPosition = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mvPosition;

        float dist = max(-mvPosition.z, 0.5);
        gl_PointSize = clamp((28.0 * aScale * uPixelRatio) / dist, 1.5, 22.0);

        float twinkle = 0.55 + 0.45 * sin(uTime * 1.4 + aPhase * 3.0);
        vAlpha = twinkle * smoothstep(14.0, 2.2, dist);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uOpacity;
      varying float vAlpha;

      void main() {
        vec2 uv = gl_PointCoord - 0.5;
        float d = length(uv);
        if (d > 0.5) discard;
        // Soft bokeh disc with luminous core
        float core = smoothstep(0.5, 0.08, d);
        float glow = pow(core, 2.1);
        float alpha = glow * vAlpha * uOpacity;
        gl_FragColor = vec4(uColor * (0.9 + 0.6 * core), alpha);
      }
    `,
  });

  const points = new THREE.Points(geometry, material);
  points.frustumCulled = false;
  return points;
}

/**
 * Linear-space cinematic post-grade shader run inside EffectComposer right before OutputPass:
 * - Optical lens vignette framing the hero subject
 * - Whisper-subtle anamorphic radial chromatic fringe near frame corners
 * - Fine filmic grain (breaks up dark banding in gradients)
 */
export const CinematicGradeShader = {
  uniforms: {
    tDiffuse: { value: null },
    uTime: { value: 0 },
    uVignetteOffset: { value: 1.05 },
    uVignetteDarkness: { value: 0.92 },
    uGrainIntensity: { value: 0.018 },
    uChromaticStrength: { value: 0.0011 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform float uTime;
    uniform float uVignetteOffset;
    uniform float uVignetteDarkness;
    uniform float uGrainIntensity;
    uniform float uChromaticStrength;
    varying vec2 vUv;

    float hash12(vec2 p) {
      vec3 p3 = fract(vec3(p.xyx) * 0.1031);
      p3 += dot(p3, p3.yzx + 33.33);
      return fract((p3.x + p3.y) * p3.z);
    }

    void main() {
      vec2 centered = vUv - 0.5;
      float dist = length(centered);

      // Subtle corner-only optical chromatic separation
      vec2 chromaDir = centered * (dist * dist) * uChromaticStrength;
      float r = texture2D(tDiffuse, vUv + chromaDir).r;
      float g = texture2D(tDiffuse, vUv).g;
      float b = texture2D(tDiffuse, vUv - chromaDir).b;
      vec3 col = vec3(r, g, b);

      // Smooth optical vignette
      float vig = smoothstep(0.95, 0.22, dist * uVignetteOffset);
      col *= mix(1.0 - uVignetteDarkness * 0.55, 1.0, vig);

      // Fine animated filmic grain (breaks up subtle linear dark banding)
      float grain = (hash12(vUv * 900.0 + fract(uTime) * 37.0) - 0.5) * uGrainIntensity;
      col = max(col + grain, 0.0);

      gl_FragColor = vec4(col, 1.0);
    }
  `,
};
