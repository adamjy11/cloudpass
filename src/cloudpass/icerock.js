import * as T from "three";
import { ImprovedNoise } from "three/addons/math/ImprovedNoise.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";

// Near-field 3D wind-pass cliff, glacier blue-ice seracs and cornices authored in Blender.
export async function loadIceRock() {
  const loader = new GLTFLoader()
    .setDRACOLoader(new DRACOLoader())
    .setMeshoptDecoder(MeshoptDecoder);
  const inline = window.__icerock;
  if (inline) {
    const buffer = await (
      await fetch("data:application/octet-stream;base64," + inline)
    ).arrayBuffer();
    window.__icerock = null;
    return (await loader.parseAsync(buffer, "")).scene;
  }
  const url = import.meta.env.BASE_URL + "models/cloudpass_ice_rock.glb";
  return (await loader.loadAsync(url)).scene;
}

const ownerName = (o) => {
  for (let n = o; n; n = n.parent) if (/^SM_/.test(n.name)) return n.name;
  return "";
};

// Vary the profile of the cliff between ledges. The same world-space
// displacement applies to touching surfaces and the depth/shadow passes.
// x is sheared by a function of (y,z) so the warp cannot fold a face.
function weatherPass(geometry) {
  const { position, normal, tangent } = geometry.attributes;
  const noise = new ImprovedNoise();
  function offset(y, z) {
    const bed = y + 0.23 * z;
    return (
      0.95 * noise.noise(bed * 0.38, z * 0.18, 1.31) +
      0.31 * noise.noise(bed * 1.15, z * 0.62, 7.12) +
      0.09 * noise.noise(bed * 2.35, z * 1.6, 2.61)
    );
  }
  const n = new T.Vector3();
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i),
      y = position.getY(i),
      z = position.getZ(i);
    const edge = T.MathUtils.smoothstep(Math.abs(x), 5, 11);
    if (!edge) continue;
    const delta = offset(y, z);
    const dy = (edge * (offset(y + 0.04, z) - delta)) / 0.04;
    const dz = (edge * (offset(y, z + 0.04) - delta)) / 0.04;
    const dx =
      1 +
      (delta * (T.MathUtils.smoothstep(Math.abs(x + 0.04), 5, 11) - edge)) /
        0.04;
    position.setX(i, x + delta * edge);
    n.fromBufferAttribute(normal, i);
    n.set(n.x / dx, n.y - (dy * n.x) / dx, n.z - (dz * n.x) / dx).normalize();
    normal.setXYZ(i, n.x, n.y, n.z);
    if (tangent) {
      n.fromBufferAttribute(tangent, i);
      n.setX(dx * n.x + dy * n.y + dz * n.z).normalize();
      tangent.setXYZ(i, n.x, n.y, n.z);
    }
  }
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
}

// Smooth only the shading normals shared across split UV vertices. Retain
// the baked hard edges on large breaks, soften the triangulation on ice.
function smoothCreases(geometry) {
  const { position, normal } = geometry.attributes;
  const joined = new Map();
  const n = new T.Vector3(),
    mean = new T.Vector3();
  for (let i = 0; i < position.count; i++) {
    const key = [position.getX(i), position.getY(i), position.getZ(i)].join(
      ",",
    );
    if (!joined.has(key)) joined.set(key, []);
    joined.get(key).push(i);
  }
  for (const indices of joined.values()) {
    if (indices.length < 2) continue;
    mean.set(0, 0, 0);
    for (const i of indices) mean.add(n.fromBufferAttribute(normal, i));
    mean.normalize();
    for (const i of indices) {
      n.fromBufferAttribute(normal, i);
      n.lerp(
        mean,
        0.74 * T.MathUtils.smoothstep(n.dot(mean), 0.2, 0.8),
      ).normalize();
      normal.setXYZ(i, n.x, n.y, n.z);
    }
  }
  normal.needsUpdate = true;
}

// All fine relief is anchored to world metres. UV seams in the baked PBR
// maps cannot change the scale or direction of the added grain.
function finishMaterial(material, shared, surface) {
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, shared);
    shader.vertexShader = shader.vertexShader
      .replace(
        "#include <common>",
        "#include <common>\nvarying vec3 terrainPoint;",
      )
      .replace(
        "#include <begin_vertex>",
        "#include <begin_vertex>\nterrainPoint=(modelMatrix*vec4(position,1.)).xyz;",
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
        varying vec3 terrainPoint;
        uniform vec3 rimColor, sunView;
        uniform highp sampler3D relief;
        #define ${surface}
      `,
      )
      .replace(
        "#include <normal_fragment_maps>",
        `#include <normal_fragment_maps>
        vec3 p=terrainPoint;
        vec3 worldNormal=normalize(normal*mat3(viewMatrix));
        vec4 grain=texture(relief,p*vec3(.32,.55,.27));
        vec4 fleck=texture(relief,p*1.17+grain.a*.36);
        float lodFade=1.-smoothstep(12.,40.,length(vViewPosition));
        vec3 micro=mat3(viewMatrix)*((fleck.gba-.5)*.38+(grain.gba-.5)*.62);
        #ifdef ICE
          // Frost on broken ledges and mineral inclusions in the face.
          vec3 strata=vec3(p.x,p.y+.33*p.z+.22*p.x,p.z);
          vec4 vein=texture(relief,strata*vec3(.168,.19,.13)+grain.a*.28);
          // Irregular veins in cleaved glacier ice, at two physical scales.
          vec3 cleft=vec3(p.x+.31*p.y,p.y,p.z-.22*p.y);
          vec4 cracks=texture(relief,cleft*vec3(.38,.095,.21)+vein.a*.07);
          float fault=1.-smoothstep(.003,.021,abs(cracks.a-.53));
          fault*=smoothstep(.35,.58,vein.a)*(.58+.42*fleck.g);
          float patches=smoothstep(.61,.92,vein.b*.59+grain.a*.48+fleck.a*.13+worldNormal.y*.41);
          vec3 deep=vec3(.043,.154,.249)*(.26+vein.a*1.43);
          diffuseColor.rgb=mix(deep,diffuseColor.rgb,.22);
          diffuseColor.rgb*=clamp(.99+1.19*(cracks.b-.5)+1.73*(grain.a-.5)-.36*fault,.36,1.45);
          diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.61,.79,.88),min(1.,patches*.72+fault*.36));
          roughnessFactor=clamp(roughnessFactor+.17+.32*patches,.29,.87);
          normal=normalize(normal+(micro*.81+mat3(viewMatrix)*(cracks.gba-.5)*.61)*(.48+.52*lodFade));
        #elif defined(CLIFF)
          vec3 bedding=vec3(p.x,p.y-.28*p.x+.19*p.z,p.z);
          vec4 mass=texture(relief,bedding*vec3(.053,.089,.061));
          vec4 split=texture(relief,bedding*vec3(.115,.246,.21)+mass.a*.37);
          float seam=1.-smoothstep(.004,.048,abs(split.a-.50));
          float facet=smoothstep(.44,.57,mass.a);
          vec3 planes=(mass.gba-.5)*1.1+(split.bag-.5)*.68;
          float strata=texture(relief,bedding*vec3(.13,.85,.14)+grain.g*.12).g;
          float crust=smoothstep(.54,.83,worldNormal.y+.49*(grain.g-.45)+.42*(strata-.5));
          diffuseColor.rgb*=mix(.44,1.21,facet)*(1.-seam*.52);
          diffuseColor.rgb*=clamp(.87+(grain.a-.5)*1.45+(strata-.5)*1.38,.39,1.45);
          diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.58,.69,.82),crust*.64);
          normal=normalize(normal+micro*.54*lodFade+mat3(viewMatrix)*planes*.83);

          roughnessFactor=clamp(roughnessFactor*.86+.15+crust*.22,.45,.94);
        #else
          normal=normalize(normal+micro*.105*lodFade);
          diffuseColor.rgb*=.92+(fleck.a-.5)*.21;
        #endif
      `,
      )
      .replace(
        "#include <opaque_fragment>",
        `{
          vec3 Vv=normalize(vViewPosition);
          float fr=pow(1.-saturate(dot(normal,Vv)),3.5);
          float back=saturate(dot(-Vv,sunView))*.8+.2;
          float side=saturate(dot(normal,sunView)+.45);
          outgoingLight+=rimColor*fr*back*side;
          #ifdef ICE
            float scatter=pow(saturate(dot(-Vv,normalize(sunView-normal*.32))),3.);
            outgoingLight+=rimColor*vec3(.029,.092,.20)*scatter*(1.-.7*patches);
          #endif
        }
        #include <opaque_fragment>`,
      );
  };
  material.customProgramCacheKey = () => surface;
}

export function dressIceRock(root, noise) {
  const shared = {
    relief: { value: noise },
    rimColor: { value: new T.Color(0, 0, 0) },
    sunView: { value: new T.Vector3(0, 1, 0) },
  };

  root.updateMatrixWorld(true);
  root.traverse((o) => {
    if (!o.isMesh) return;
    const name = ownerName(o);
    o.castShadow = o.receiveShadow = true;
    weatherPass(o.geometry);
    const src = o.material;
    for (const tex of [src.map, src.normalMap, src.roughnessMap, src.aoMap]) {
      if (tex) tex.anisotropy = 4;
    }

    if (name === "SM_BlueIceSerac") {
      // Glacier ice: dense, bubble-free blue ice with a wet clear-coat skin.
      smoothCreases(o.geometry);
      const ice = new T.MeshPhysicalMaterial({
        name: "M_GlacierBlueIce_Physical",
        map: src.map,
        normalMap: src.normalMap,
        normalScale: new T.Vector2(0.81, 0.81),
        roughnessMap: src.roughnessMap,
        aoMap: src.aoMap,
        aoMapIntensity: 0.85,
        color: new T.Color(0.78, 0.93, 1.0),
        roughness: 0.53,
        metalness: 0,
        transmission: 0.13,
        thickness: 3.2,
        ior: 1.31,
        attenuationColor: new T.Color(0.05, 0.42, 0.62),
        attenuationDistance: 1.9,
        clearcoat: 0.25,
        clearcoatRoughness: 0.35,
        specularIntensity: 1,
        envMapIntensity: 1.25,
        side: T.FrontSide,
      });
      finishMaterial(ice, shared, "ICE");
      o.material = ice;
      src.dispose();
    } else {
      src.normalScale = new T.Vector2().setScalar(
        name === "SM_SnowCornice" ? 0.56 : 1.05,
      );
      src.envMapIntensity = 1;
      if (src.aoMap) src.aoMapIntensity = 1;
      src.side = T.FrontSide;
      finishMaterial(src, shared, name === "SM_SnowCornice" ? "SNOW" : "CLIFF");
      if (name === "SM_SnowCornice") src.roughness = 1;
    }
  });
  const box = new T.Box3().setFromObject(root);
  return { shared, box };
}
