import * as T from "three";
import meta from "./assets/backdrop.json";
import skyUrl from "./assets/sky.jpg";
import mainUrl from "./assets/peaks_main.webp";
import { CLOUD } from "./clouds.js";

const rad = Math.PI / 180;
export const SUN = { azimuth: -68 * rad, elevation: 10 * rad };
export const sunDirection = new T.Vector3(
  Math.sin(SUN.azimuth) * Math.cos(SUN.elevation),
  Math.sin(SUN.elevation),
  -Math.cos(SUN.azimuth) * Math.cos(SUN.elevation),
);

// One continuous Mera Peak photograph. Its bright faces are on the right in the
// original, so mirror both texture coordinates and landmark into the left light.
const start = -41 * rad,
  span = 99 * rad,
  radius = 8600,
  row = 884;
const mpp = (radius * span) / meta.peaks_main.width;
const height = meta.peaks_main.height * mpp;
const bottom = CLOUD.floor + row * mpp - height;
export const coverage = [start + 2 * rad, start + span - 23 * rad];
export function summitPosition(target) {
  const az = start + (1 - 0.734) * span;
  return target.set(
    Math.sin(az) * radius,
    CLOUD.floor + (row - 355) * mpp,
    -Math.cos(az) * radius,
  );
}

export async function loadBackdrop(renderer) {
  return Promise.all(
    [skyUrl, mainUrl].map(async (url) => {
      const image = await createImageBitmap(await (await fetch(url)).blob(), {
        imageOrientation: "flipY",
        premultiplyAlpha: "none",
        colorSpaceConversion: "none",
      });
      const tex = new T.Texture(image);
      tex.colorSpace = T.SRGBColorSpace;
      tex.flipY = false;
      tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      tex.minFilter = T.LinearMipmapLinearFilter;
      tex.wrapS = tex.wrapT = T.ClampToEdgeWrapping;
      tex.needsUpdate = true;
      return tex;
    }),
  );
}

// Upper envelope in the source image (pixels, top left origin). Only the
// original flags of cloud and detached sky islands need a holdout. Fine rock
// edges still come from the full-resolution alpha channel, not this guide.
function ridgeGuide(image) {
  // Find the first clear pixel above solid land in each column of the
  // vertically flipped image. This rejects disconnected scraps of old sky.
  const { width, height } = image;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  context.drawImage(image, 0, 0);
  const rgba = context.getImageData(0, 0, width, height).data;
  const column = Int16Array.from({ length: width }, (_, x) => {
    let y = 0;
    while (y < height && rgba[4 * (y * width + x) + 3] > 90) y++;
    return height - y;
  });
  canvas.width = canvas.height = 1;
  // prettier-ignore
  const points = [
    [0,375],[550,350],[676,382],[719,412],[749,424],[761,442],[813,429],
    [845,431],[889,433],[922,429],[945,440],[1000,418],[1080,426],
    [1110,450],[1149,447],[1163,450],[1172,456],[1202,459],[1237,489],
    [1264,507],[1300,514],[1320,509],[1365,388],[1560,402],[1800,473],
    [1860,522],[1930,537],[1980,558],[2050,530],[2080,535],[2140,484],
    [2340,410],[2366,451],[2380,472],[2406,479],[2435,463],[2474,455],
    [2497,454],[2520,433],[2540,425],[2610,310],[2670,306],[2715,392],
    [2737,417],[2765,437],[2808,432],[2820,430],[2858,415],[2919,480],[2927,487],[2940,493],
    [2962,506],[2983,526],[3004,524],[3017,507],[3048,463],[3069,446],
    [3098,416],[3134,381],[3152,352],[3230,320],[3638,460]
  ];
  let i = 1;
  const data = Float32Array.from({ length: meta.peaks_main.width }, (_, x) => {
    while (x > points[i][0]) i++;
    const [x0, y0] = points[i - 1],
      [x1, y1] = points[i];
    let ridge = column[x];
    for (let j = 1; j <= 9; j++)
      ridge = Math.max(
        ridge,
        Math.min(
          column[Math.max(0, x - j)],
          column[Math.min(width - 1, x + j)],
        ) - j,
      );
    return Math.max(ridge - 2, y0 + ((y1 - y0) * (x - x0)) / (x1 - x0));
  });
  const map = new T.DataTexture(data, data.length, 1, T.RedFormat, T.FloatType);
  map.needsUpdate = true;
  return map;
}

export function backdropUniforms([sky, range]) {
  return {
    guide: { value: ridgeGuide(range.image) },
    skyMap: { value: sky },
    rangeMap: { value: range },
    sunU: { value: meta.sky.sunU },
    sunAz: { value: SUN.azimuth },
    skyElev: {
      value: new T.Vector2(meta.sky.elevTop * rad, meta.sky.elevBottom * rad),
    },
  };
}

export const backdropGLSL = /* glsl */ `
uniform sampler2D skyMap, rangeMap, guide;
uniform float sunU, sunAz;
uniform vec2 skyElev;
vec3 invACES(vec3 y){
    const mat3 OUTINV=mat3(0.64304,0.05927,0.00596,0.31119,0.93144,0.06393,0.04578,0.00929,0.93012);
    const mat3 ININV=mat3(1.76474,-0.14703,-0.03634,-0.67578,1.16025,-0.16244,-0.08896,-0.01322,1.19877);
  y=clamp(OUTINV*clamp(y,0.,.985),0.,.985);
  vec3 A=1.-.983729*y, B=.0245786-.432951*y, C=-(.000090537+.238081*y);
  vec3 v=(-B+sqrt(max(B*B-4.*A*C,0.)))/(2.*A);
  return max(ININV*v*.6,0.);
}
float azimuthOf(vec3 d){return atan(d.x,-d.z);}
vec3 skyPhoto(vec3 ray){
  float az=azimuthOf(ray);
  float el=asin(clamp(ray.y,-1.,1.));
  float u=fract((az-sunAz)/6.28318+sunU);
  float v=clamp((el-skyElev.y)/(skyElev.x-skyElev.y),.002,.998);
  return invACES(textureLod(skyMap,vec2(u,v),0.).rgb);
}
float lum(vec3 c){return dot(c,vec3(.2126,.7152,.0722));}
// Explicit footprint avoids undefined derivatives at the sky / terrain boundary.
vec4 rangeSample(vec3 eye,vec3 ray,out float altitude){
  vec2 d=ray.xz;
  float a=max(1e-7,dot(d,d)),b=dot(eye.xz,d);
  float t=(sqrt(max(0.,b*b+a*(${(radius * radius).toFixed(1)}-dot(eye.xz,eye.xz))))-b)/a;
  vec3 h=eye+t*ray;
  altitude=h.y-CF;
  vec2 uv=vec2(1.-(azimuthOf(h)-(${start}))/${span},(h.y-(${bottom}))/${height});
  vec2 edge=min(uv,1.-uv);
  float mask=smoothstep(.002,.026,edge.x)*smoothstep(.003,.055,edge.y);
  if(mask<=0.) return vec4(0.);
  vec4 s=textureLod(rangeMap,clamp(uv,.001,.999),0.);
  float x=uv.x*3638.-.5;
  vec2 tap=(floor(x)+vec2(.5,1.5))/3638.;
  float guideY=mix(texture(guide,vec2(tap.x,.5)).r,texture(guide,vec2(tap.y,.5)).r,fract(x));
  float row=(1.-uv.y)*1300.;
  s.a=mask*smoothstep(.21,.93,s.a)*smoothstep(-2.,4.,row-guideY);
  return s;
}
`;
