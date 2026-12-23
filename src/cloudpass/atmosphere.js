import { backdropGLSL } from "./backdrop.js";
import { cloudField } from "./clouds.js";

export const quadVertex = /* glsl */ `
varying vec2 st;
void main(){st=uv;gl_Position=vec4(position.xy,0.,1.);}`;

// Sky, photographic ranges and the far cloud sea, graded for gold / storm / night.
const sceneryGLSL = /* glsl */ `
${cloudField}
${backdropGLSL}
float hash12(vec2 p){vec3 v=fract(vec3(p.xyx)*.1031);v+=dot(v,v.yzx+33.33);return fract((v.x+v.y)*v.z);}
vec3 starfield(vec3 ray){
  float az=atan(ray.x,-ray.z), el=asin(clamp(ray.y,-1.,1.));
  vec3 s=vec3(0.);
  for(int k=0;k<2;k++){
    float cell=k==0?.0042:.0091;
    vec2 g=vec2(az*cos(el),el)/cell;
    vec2 id=floor(g), f=fract(g)-.5;
    float h=hash12(id+float(k)*71.);
    vec2 off=vec2(hash12(id+3.1),hash12(id+7.7))-.5;
    float r=length(f-off*.7);
    float mag=pow(hash12(id+11.3),k==0?18.:6.);
    s+=step(.62,h)*mag*exp(-r*r*(k==0?108.:160.))*mix(vec3(.75,.85,1.),vec3(1.,.9,.78),hash12(id+5.));
  }
  // A faint band of the galaxy.
  float band=exp(-pow(abs(ray.y-.52*ray.x-.18)/.16,2.));
  s+=band*vec3(.012,.016,.03)*(.6+.8*texture(uNoise,ray*1.7).a);
  return s*1.17;
}
vec3 gradeSky(vec3 c,vec3 ray,float stars){
  float up=max(ray.y,0.);
  float l=lum(c);
  float sunSide=pow(max(dot(normalize(ray.xz+1e-5),normalize(sunDir.xz)),0.),3.);
  float horizon=1.-smoothstep(.02,.52,up);
  vec3 warm=mix(vec3(.50,.64,.92),vec3(1.21,.83,.64),horizon);
  vec3 gold=c*warm+vec3(.38,.129,.038)*horizon*(.32+sunSide);
  c=mix(c,gold,sun);
  float bank=texture(uNoise,ray*1.15+vec3(-clockTime*.009,0.,0.)).a;
  float slit=smoothstep(.29,.85,l*.71+bank*.52);
  vec3 overcast=mix(vec3(.059,.105,.19),vec3(.49,.65,.86),slit)
    *(.52+sunSide*.7+horizon*.36)+vec3(.24,.32,.39)*sunSide;
  c=mix(c,overcast,storm);
  // Night: moonlit cloud remnants over a deep blue-black sky with stars.
  float cloudy=smoothstep(.04,.2,l-(c.b-c.r)*.6);
  vec3 nightSky=vec3(.0016,.0032,.009)+vec3(.006,.012,.028)*exp(-up*7.)+l*vec3(.012,.016,.028)*cloudy;
  if(stars>0.) nightSky+=starfield(ray)*(1.-.85*cloudy)*smoothstep(-.02,.06,ray.y);
  return mix(c,nightSky,night);
}
// Use the photo's real light/shadow boundary. Blue skylight on snow can be
// very bright, so derive exposure from the red channel relative to blue.
vec3 gradeRange(vec3 d,float altitude){
  float l=sqrt(max(0.,lum(d)));
  vec3 g=sqrt(max(d,vec3(0.)));
  float lit=smoothstep(.40,.77,g.r-.65*(g.b-g.r)+.035);
  float high=smoothstep(200.-100.*sun,1680.-890.*sun,altitude);
  float beam=lit*high*sun*(1.-storm);
  vec3 cool=mix(vec3(.31,.46,.74),vec3(.60,.76,1.12),smoothstep(.45,.85,l));
  vec3 base=mix(d*.82,mix(d,vec3(l*l),.44)*cool,.53+.47*sun);
  vec3 warm=mix(vec3(1.18,.53,.20),vec3(1.26,.90,.55),smoothstep(.68,1.,g.r));
  vec3 graded=mix(base,warm*pow(l,2.13),beam);
  vec3 L=invACES(graded)+vec3(.005,.011,.023);
  vec3 moon=vec3(.116,.21,.36)*pow(l,3.6)+vec3(.001,.003,.009);
  L=mix(L,moon,night);
  return mix(L,hazeColor*(.48+.53*l),storm*.195);
}
// Turbulent banks overlap the foothills. No plane cut where the photo ends.
vec3 scenery(vec3 ray,vec3 eye){
  vec3 sky=gradeSky(skyPhoto(ray),ray,1.);
  float up;
  vec4 photo=rangeSample(eye,ray,up);
  vec3 mountain=gradeRange(photo.rgb,up);
  vec3 col=mix(sky,mountain,photo.a);
  vec3 q=ray*vec3(1.3,4.,1.3)+vec3(-clockTime*.002,0.,0.);
  vec4 n=texture(uNoise,q);
  vec4 m=texture(uNoise,q*2.74+n.a*.39);
  float bank=(n.a-.5)*2.1+(m.r-.67)*.62+(n.b-.5)*.86;
  float line=up-156.-bank*520.;
  vec3 valley=mix(skyTop*.38,hazeColor,.39+.19*bank);
  valley+=sunColor*(.014+.042*smoothstep(-.3,.6,bank));
  col=mix(valley,col,smoothstep(-260.,610.+storm*620.,line));
  if(eye.y<CT){
    float below=1.-smoothstep(CF-35.,CT,eye.y);
    float sideLight=smoothstep(-.55,.85,dot(ray,sunDir)+bank*.25);
    vec3 pass=mix(skyTop*.43,skyLow,sideLight)*(.62+.61*max(0.,ray.y));
    pass*=.8+.35*smoothstep(-.52,.53,bank);
    // Diffuse skylight through the fog, with the sky occluded by the ridge.
    vec3 gap=mix(pass,sky,smoothstep(.04,.28,ray.y)*(1.-photo.a*smoothstep(CF-35.,CF,eye.y)));
    col=mix(col,gap,below);
  }
  return col;
}
`;

export const compositeFragment = /* glsl */ `
${sceneryGLSL}
varying vec2 st;
uniform sampler2D sceneColor, depth, cloudMap;
uniform vec2 cloudSize;
uniform vec3 eye;
uniform mat4 orientation, invProj;
uniform float cameraNear, cameraFar;
float linearDepth(float z){
  float n=cameraNear,f=cameraFar;
  return 2.*n*f/(f+n-(z*2.-1.)*(f-n));
}
vec4 cloudsAt(vec2 uv,float lin){
  vec2 g=uv*cloudSize-.5;
  vec2 b=floor(g),f=g-b;
  vec4 acc=vec4(0.);float wsum=0.;
  for(int j=0;j<2;j++)for(int i=0;i<2;i++){
    vec2 c=clamp(b+vec2(i,j),vec2(0.),cloudSize-1.);
    vec2 cuv=(c+.5)/cloudSize;
    float l=linearDepth(texture(depth,cuv).r);
    float w=(i==0?1.-f.x:f.x)*(j==0?1.-f.y:f.y);
    w*=1./(.02+abs(l-lin)/lin);
    acc+=texture(cloudMap,cuv)*w;wsum+=w;
  }
  return acc/max(wsum,1e-5);
}
void main(){
  float z=texture(depth,st).r;
  vec4 pv=invProj*vec4(st*2.-1.,z*2.-1.,1.);
  vec3 view=pv.xyz/pv.w;
  float dist=length(view);
  vec3 ray=normalize(mat3(orientation)*view);
  // MSAA resolves colour and coverage, while depth may represent a
  // different sub-sample. Keep the uncovered samples filled with sky.
  vec4 terrain=texture(sceneColor,st);
  float air=1.-exp(-min(dist,80.)*(.00031+storm*.00036));
  vec3 col=mix(terrain.rgb,hazeColor*terrain.a,air);
  if(terrain.a<.999) col+=scenery(ray,eye)*(1.-terrain.a);
  vec4 cl;
  if(eye.y>CT && ray.y>.001 && storm<=.01) cl=vec4(0.,0.,0.,1.);
  else if (eye.y>80.) {
    vec2 r=vec2(.46)/cloudSize;
    cl=(texture(cloudMap,st+r)+texture(cloudMap,st-r)+
        texture(cloudMap,st+vec2(r.x,-r.y))+texture(cloudMap,st+vec2(-r.x,r.y)))*.25;
    // Reconstruct the close, out-of-focus bank separately from the
    // mountains. Sample on whole texel steps to keep the same phase across the kernel.
    float nearBank=smoothstep(80.,102.,eye.y)*(1.-smoothstep(CT-27.,CT+6.,eye.y));
    if(nearBank>0.){
      vec4 soft=vec4(0.);
      for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
        vec2 k=vec2(i,j);
        vec2 delta=k/cloudSize;
        soft+=texture(cloudMap,st+delta)*(.26-.03*k.x*k.x)*(.26-.03*k.y*k.y);
      }
      cl=mix(cl,soft,nearBank);
    }
  } else cl=cloudsAt(st,linearDepth(z));
  col=col*cl.a+cl.rgb;
  col*=1.-.32*dot(st-.5,st-.5);
  gl_FragColor=vec4(col,1.);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  gl_FragColor.rgb+=(hash12(gl_FragCoord.xy+fract(clockTime)*91.)-.5)/255.;
}`;

// Equirectangular environment (three.js equirectUv convention) for IBL and refraction.
export const envFragment = /* glsl */ `
${sceneryGLSL}
varying vec2 st;
void main(){
  float a=(st.x-.5)*6.28318, el=(st.y-.5)*3.14159;
  vec3 ray=vec3(cos(a)*cos(el),sin(el),sin(a)*cos(el));
  // Incident HDR radiance at the pass. The upper hemisphere is the same
  // mountain/sky plate as the view, with a broad break in the storm clouds.
  vec3 upper=scenery(ray,vec3(0.,222.,0.));
  float windowLight=pow(max(0.,dot(ray,sunDir)),12.);
  upper+=sunColor*windowLight*(.48+.74*storm);
  vec3 bounce=skyTop*.31+skyLow*.055;
  gl_FragColor=vec4(mix(bounce,upper,smoothstep(-.14,.12,ray.y)),1.);
}`;

// Two particle volumes, one within a few metres of the lens. Divergence-free
// cross-coupled eddies perturb both the paths and their shutter direction.
export const flakeVertex = /* glsl */ `
attribute vec4 seed;
uniform float clockTime, storm, pixelScale;
varying vec4 shape;
varying vec3 lighting;
uniform vec3 sunDir;
vec3 swirl(vec3 p,float t){
  return vec3(sin(p.y+t)+cos(p.z-t),cos(p.z*.8+t)-sin(p.x-t),sin(p.x+t)+cos(p.y-t));
}
void main(){
  float box=seed.w<.5?8.:42.;
  float speed=3.2+5.8*seed.x;
  vec3 size=box*vec3(2.35,1.55,1.);
  vec3 wind=vec3(speed,-.9-1.6*seed.y,-.38+seed.z);
  vec3 q=mod(position*size+wind*clockTime,size)-size*vec3(.5,.5,1.);
  float phase=clockTime*1.45+seed.z*6.28;
  vec3 p=q+.76*swirl(q*.39,phase)+.25*swirl(q*1.32,phase*1.9);
  float z=-p.z;
  float focus=1.-smoothstep(.35,5.5,z);
  float px=pixelScale/max(z,.42);
  float radius=(.003+.015*seed.y*seed.y+.041*focus*focus)*px+.68;
  vec2 velocity=wind.xy+swirl(q*.65,phase).xy*2.65;
  float ratio=1.+min(2.2,length(velocity)*px*.0019/radius)*(1.-.7*focus);
  float angle=atan(-velocity.y,velocity.x);
  shape=vec4(cos(angle),sin(angle),ratio,seed.z);
  float env=.28+.62*smoothstep(-.6,.8,dot(normalize(p),mat3(viewMatrix)*sunDir));
  float fade=smoothstep(.47,1.6,z)*(1.-smoothstep(box*.64,box,-q.z));
  fade*=1.-smoothstep(.43,.50,abs(q.y)/size.y);
  fade*=1.-smoothstep(.44,.50,abs(q.x)/size.x);
  fade*=smoothstep(0.,1.4,-q.z);
  lighting=vec3(z,storm*fade*(.22+.79*seed.y)*(.95-.63*focus),env);
  gl_Position=projectionMatrix*vec4(p,1.);
  gl_PointSize=clamp(2.95*radius*ratio,2.6,135.);
}`;
export const flakeFragment = /* glsl */ `
uniform sampler2D depth;
uniform vec2 screen;
uniform float cameraNear,cameraFar,night;
varying vec4 shape;
varying vec3 lighting;
void main(){
  vec2 v=(gl_PointCoord-.5)*2.9;
  vec2 q=vec2(dot(v,shape.xy),dot(v,vec2(-shape.y,shape.x))*shape.z);
  q.y+=(shape.w-.5)*.78*q.x*q.x;
  float r=length(q);
  float frost=cos(6.*atan(q.y,q.x+.0001)+shape.w*11.);
  r*=1.+.108*frost*smoothstep(2.,7.,lighting.x);
  float blur=1.-smoothstep(.8,3.9,lighting.x);
  float coverage=mix(exp(-3.45*r*r),1.-smoothstep(.07,.95,r),blur)
                *(1.-smoothstep(.68,1.2,r));
  float z=texture(depth,gl_FragCoord.xy/screen).r;
  float dist=cameraNear*cameraFar/(cameraFar*(1.-z)+cameraNear*z);
  float alpha=lighting.y*coverage*smoothstep(0.,.68,dist-lighting.x);
  vec3 snow=mix(vec3(.73,.84,.97),vec3(1.),lighting.z);
  gl_FragColor=vec4(mix(snow,vec3(.31,.39,.56),night),alpha);
}`;
