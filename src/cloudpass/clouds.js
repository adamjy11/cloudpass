import * as T from "three";

// Cloud sea slab, metres above the ice-rock base. The rock top is about 38 m.
export const CLOUD = { bottom: 46, top: 202, floor: 100, march: 3600 };

// Tileable Perlin-Worley volume rendered once on the GPU (Nubis-style shape + erosion octaves).
const noiseFragment = /* glsl */ `
precision highp float;
uniform float slice;
varying vec2 vUv;
vec3 h33(vec3 p){
  p=vec3(dot(p,vec3(127.1,311.7,74.7)),dot(p,vec3(269.5,183.3,246.1)),dot(p,vec3(113.5,271.9,124.6)));
  return fract(sin(p)*43758.5453123);
}
float worley(vec3 p,float n){
  vec3 id=floor(p),f=fract(p);
  float d=1.;
  for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)for(int z=-1;z<=1;z++){
    vec3 o=vec3(x,y,z);
    vec3 r=o+h33(mod(id+o,n))-f;
    d=min(d,dot(r,r));
  }
  return 1.-sqrt(d);
}
float grad(vec3 i,vec3 f,float n){
  vec3 g=h33(mod(i,n))*2.-1.;
  return dot(normalize(g+1e-4),f);
}
float perlin(vec3 p,float n){
  vec3 i=floor(p),f=fract(p);
  vec3 u=f*f*f*(f*(f*6.-15.)+10.);
  return mix(mix(mix(grad(i,f,n),grad(i+vec3(1,0,0),f-vec3(1,0,0),n),u.x),
                 mix(grad(i+vec3(0,1,0),f-vec3(0,1,0),n),grad(i+vec3(1,1,0),f-vec3(1,1,0),n),u.x),u.y),
             mix(mix(grad(i+vec3(0,0,1),f-vec3(0,0,1),n),grad(i+vec3(1,0,1),f-vec3(1,0,1),n),u.x),
                 mix(grad(i+vec3(0,1,1),f-vec3(0,1,1),n),grad(i+vec3(1,1,1),f-vec3(1,1,1),n),u.x),u.y),u.z)*.5+.5;
}
float remap(float v,float a,float b,float c,float d){return c+(v-a)/(b-a)*(d-c);}
void main(){
  vec3 p=vec3(vUv,slice);
  float pf=perlin(p*4.,4.)*.5+perlin(p*8.,8.)*.28+perlin(p*16.,16.)*.14+perlin(p*32.,32.)*.08;
  float w1=worley(p*4.,4.),w2=worley(p*8.,8.),w3=worley(p*16.,16.),w4=worley(p*32.,32.);
  float wf=w1*.625+w2*.25+w3*.125;
  float shape=clamp(remap(pf,wf-1.,1.,0.,1.),0.,1.);
  gl_FragColor=vec4(shape,w2*.625+w3*.25+w4*.125,wf,pf);
}`;

export function makeNoiseVolume(renderer, size = 96) {
  const rt = new T.WebGL3DRenderTarget(size, size, size, {
    format: T.RGBAFormat,
    type: T.UnsignedByteType,
    depthBuffer: false,
  });
  rt.texture.wrapS = rt.texture.wrapT = rt.texture.wrapR = T.RepeatWrapping;
  rt.texture.minFilter = rt.texture.magFilter = T.LinearFilter;
  const mat = new T.ShaderMaterial({
    uniforms: { slice: { value: 0 } },
    vertexShader:
      "varying vec2 vUv;void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}",
    fragmentShader: noiseFragment,
    depthTest: false,
    depthWrite: false,
  });
  const quad = new T.Mesh(new T.PlaneGeometry(2, 2), mat);
  quad.frustumCulled = false;
  const cam = new T.Camera();
  for (let z = 0; z < size; z++) {
    mat.uniforms.slice.value = (z + 0.5) / size;
    renderer.setRenderTarget(rt, z);
    renderer.render(quad, cam);
  }
  renderer.setRenderTarget(null);
  quad.geometry.dispose();
  mat.dispose();
  return rt.texture;
}

// Shared GLSL: density field of the cloud sea and the storm drift near the pass.
export const cloudField = /* glsl */ `
uniform highp sampler3D uNoise;
uniform float clockTime, storm, night, sun;
uniform vec3 sunDir, sunColor, skyTop, skyLow, hazeColor;
const float CB=${CLOUD.bottom.toFixed(1)}, CT=${CLOUD.top.toFixed(1)}, CF=${CLOUD.floor.toFixed(1)};
float remap(float v,float a,float b,float c,float d){return c+(v-a)/(b-a)*(d-c);}
vec3 windShift(){return vec3(-clockTime*8.,0.,clockTime*2.);}
float field(vec3 p,bool detail){
  if(p.y<CB||p.y>CT) return -1.;
  vec3 q=p+windShift();
  q.xz+=texture(uNoise,q*.00031).ag*118.;
  float h=(p.y-CF)/(CT-CF);
  vec4 bank=texture(uNoise,q*vec3(.00048,.00082,.00048));
  vec4 n=texture(uNoise,q*.00146+bank.a*.16);
  float profile=.26+(bank.a-.5)*2.8+(bank.b-.49)*.92+(n.r-.67)*2.46;
  float d=profile-h+.07*storm;
  if(detail&&d>-.22){
    vec4 e=texture(uNoise,q*.0058+vec3(0.,clockTime*.0025,0.));
    d+=(e.g-.51)*.41+(e.a-.5)*.78;
    d+=(texture(uNoise,q*.017+e.a*.18).g-.5)*.178;
  }
  return min(d,min(p.y-CB,CT-p.y)*.021-.085);
}
float seaDensity(vec3 p,bool detail){
  return smoothstep(-.075,.38,field(p,detail));
}
float hg(float c,float g){float g2=g*g;return (1.-g2)/(12.566*pow(1.+g2-2.*g*c,1.5));}
`;

export const cloudMarch = /* glsl */ `
${cloudField}
varying vec2 st;
uniform sampler2D depth, surfaceDepth;
uniform mat4 surfaceMatrix;
uniform vec3 eye;
uniform mat4 orientation, invProj;
uniform int steps;
uniform float marchMax;
float ign(vec2 p){return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715))));}
// A fixed per-pixel phase avoids temporal shimmer during playback.
float lattice(vec2 p) {
  vec3 h=fract(p.xyx*vec3(.1031,.1030,.0973));
  h+=dot(h,h.yzx+33.33);
  return fract((h.x+h.y)*h.z);
}
// A top-down depth capture of the actual GLB. Follow both the snow at this
// point and the upwind lip to lift wisps over the lee side of a ridge.
float ground(vec2 xz){
  vec2 uv=(surfaceMatrix*vec4(xz.x,0.,xz.y,1.)).xy*.5+.5;
  return 59.-textureLod(surfaceDepth,uv,0.).r*64.;
}
vec2 spindrift(vec3 p){
  vec3 q=p+vec3(-clockTime*10.,0.,clockTime*2.4);
  vec4 roll=texture(uNoise,q*vec3(.017,.042,.022));
  vec3 curl=(roll.gba-.5)*vec3(2.,1.25,2.);
  vec4 w=texture(uNoise,(q+curl)*vec3(.048,.19,.092));
  float n=roll.a*.64+roll.b*.29+w.g*.31;
  float lift=(roll.a-.43)*4.+.45*w.a;
  float snow=ground(p.xz);
  float lip=ground(p.xz+vec2(-4.2,1.));
  float dz=p.y-max(snow,lip-1.);
  float streamer=texture(uNoise,(q+curl*.42)*vec3(.023,.257,.083)).a;
  float sheet=exp(-abs(dz-lift)*.74)*smoothstep(.41,.82,n);
  sheet+=2.4*exp(-abs(p.y-snow-lift*.56-.33)*1.68)*smoothstep(.41,.7,streamer);
  float bank=smoothstep(.59,.80,n)*(.17+.83*smoothstep(3.,39.,p.y));
  float edge=smoothstep(-.56,2.45,dz)*(.33+w.g);
  return vec2((sheet*1.86+bank*.26)*(.045+.955*storm),edge);
}
void main(){
  float z=texture(depth,st).r;
  vec4 pv=invProj*vec4(st*2.-1.,z*2.-1.,1.);
  vec3 view=pv.xyz/pv.w;
  float dist=z>=1.?1e9:length(view);
  vec3 ray=normalize(mat3(orientation)*view);
  float ry=abs(ray.y)<.0001?.0001:ray.y;
  float jit=.5+.64*(ign(gl_FragCoord.xy)-.5);
  vec3 sum=vec3(0.);
  float trans=1.;
  float cs=dot(ray,sunDir);
  if(eye.y<65.){
    float endT=min(dist,85.);
    float dt=endT/38.;
    for(int i=0;i<38;i++){
      float t=(float(i)+.28+.44*fract(jit*1.5625+float(i)*.618))*dt;
      vec3 p=eye+ray*t;
      if(p.y>53.||p.y<0.) continue;
      vec2 d=spindrift(p);
      float alpha=1.-exp(-d.x*dt*.059*smoothstep(.5,4.,t)*(1.-smoothstep(46.,65.,eye.y)));
      float scatter=pow(max(cs,0.),3.)+.12;
      vec3 rim=sunColor*(.05+.25*scatter)*(.4+d.y);
      vec3 tint=mix(skyTop*.39,skyLow,d.y*.51)+rim*.81;
      sum+=trans*alpha*tint;
      trans*=1.-alpha;
    }
  }
  float a=(CT-eye.y)/ry,b=(CB-eye.y)/ry;
  float lo=max(0.,min(a,b)),hi=min(min(dist,marchMax),max(a,b));
  if(eye.y<CF) hi=min(hi,lo+mix(340.,marchMax,smoothstep(CB,CF,eye.y)));
  if(eye.y>CF&&ray.y<0.) hi=min(hi,(CF-10.-eye.y)/ry+45.);
  if(hi>lo){
    float phase=mix(hg(cs,.57),hg(cs,-.22),.45)*12.566;
    // Empty sky takes large strides, then smooth refinement at the
    // first wisps. Fade the last few intervals if the ray budget runs out.
    vec3 driftSum=sum;
    float driftTrans=trans;
    float t=lo;
    float phaseStep=lattice(gl_FragCoord.xy);
    for(int i=0;i<80;i++){
      if(i>=steps||trans<.009||t>=hi) break;
      float coarse=field(eye+ray*t,false);
      float stride=mix(2.2+.004*t,15.+.028*t,smoothstep(.05,.62,-coarse));
      float dt=min(hi-t,max(stride,(hi-t)/float(steps-i)*.68*smoothstep(60.,294.,t)));
      // Stagger the integration lattice along neighbouring rays to avoid
      // concentric slices where the camera emerges from a dense bank.
      float offset=fract(phaseStep+float(i)*.618034);
      float jitter=mix(.96,.18,smoothstep(CT-21.,CT+9.,eye.y));
      vec3 p=eye+ray*(t+(.5+(offset-.5)*jitter)*dt);
      t+=dt;
      float d=seaDensity(p,true);
      if(d<.002) continue;
      d*=smoothstep(0.,8.,float(steps-i));
      float h=smoothstep(CB,CT,p.y);
      float shadow=seaDensity(p+sunDir*8.,false)*9.
                  +seaDensity(p+sunDir*25.,false)*19.
                  +seaDensity(p+sunDir*61.,false)*37.
                  +seaDensity(p+sunDir*132.,false)*60.;
      float ao=seaDensity(p+vec3(0.,19.,0.),false)*.68
              +seaDensity(p+vec3(0.,51.,0.),false)*.32;
      float direct=exp(-shadow*.090);
      float ms=exp(-shadow*.027);
      vec3 amb=skyTop*(.08+.39*h)*(.96-.63*ao);
      vec3 beam=sunColor*mix(vec3(1.),vec3(1.05,.87,.66),sun);
      vec3 c=amb+beam*(direct*(.082+.14*phase+.118*(1.-d))+.019*ms);
      if(eye.y<CF){
        float backLight=.4+.6*smoothstep(-.48,.9,cs);
        float fissure=texture(uNoise,ray*1.43+vec3(-clockTime*.034,0.,0.)).a;
        float opening=smoothstep(.28,.73,fissure+.18*cs);
        vec3 under=skyTop*(.18+.21*backLight)+sunColor*(.008+.34*pow(max(cs,0.),4.))*mix(.13,1.38,opening);
        under+=skyLow*.23*opening;
        c=mix(c,under,1.-smoothstep(CB,CF,eye.y));
      }
      c=mix(c,hazeColor,1.-exp(-t*(.000067+storm*.00018)));
      float absorb=1.-exp(-.056*d*dt*(1.-smoothstep(.58*marchMax,marchMax,t)));

      sum+=c*trans*absorb;
      trans*=1.-absorb;
    }
    float gap=texture(uNoise,ray*.78+vec3(-clockTime*.016,0.,0.)).a;
    float cover=mix(.12+.71*smoothstep(.36,.68,gap),1.,storm);
    float horizon=mix(cover*smoothstep(.0,.17,ray.y),1.,smoothstep(29.,CB,eye.y));
    sum=mix(driftSum,sum,horizon);
    trans=mix(driftTrans,trans,horizon);
  }
  // Wind-blown veils cross gaps between the viewer and the mountains.
  if(storm>.01 && eye.y>100.){
    vec3 q=ray*vec3(.72,1.95,.72)+vec3(-clockTime*.035,0.,.4);
    vec4 a=texture(uNoise,q);
    vec4 w=texture(uNoise,q*2.6+a.a*.48);
    float opacity=smoothstep(.38,.82,a.a*.72+a.b*.29+w.g*.22)
                  *smoothstep(100.,182.,eye.y)*storm*.68;
    vec3 fog=mix(skyTop*.57,skyLow,smoothstep(-.5,.83,cs+w.a-.5));
    sum=mix(sum,fog,opacity);
    trans*=1.-opacity;
  }
  gl_FragColor=vec4(sum,trans);
}`;
