window.MetalShader = {
vertex: `#version 300 es
in vec2 position;
void main(){gl_Position=vec4(position,0,1);}`,
fragment: `#version 300 es
precision highp float;
precision highp int;
out vec4 outColor;
uniform vec2 resolution, environmentSize;
uniform sampler2D environmentMap, detailMap;
uniform vec3 metalF0, paintColor, oxideColor;
uniform float roughness, anisotropy, brushAngle, textureScale, textureStrength, scratches, corrosion, paint, paintRoughness;
uniform float worldRotation, exposure, orbit, elevation, cameraDistance, useTexture;
uniform int shape, finish, tangentMode, viewMode, swatch, showWorld, samples;
const float PI=3.14159265359;
float hash(vec2 p){vec3 q=fract(vec3(p.xyx)*0.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
float noise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);}
float fbm(vec2 p){return .52*noise(p)+.28*noise(p*2.13+7.1)+.14*noise(p*4.57+12.7)+.06*noise(p*9.13);}
float hash3(vec3 p){p=fract(p*.1031);p+=dot(p,p.yzx+33.33);return fract((p.x+p.y)*p.z);}
float noise3(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(mix(hash3(i),hash3(i+vec3(1,0,0)),f.x),mix(hash3(i+vec3(0,1,0)),hash3(i+vec3(1,1,0)),f.x),f.y),mix(mix(hash3(i+vec3(0,0,1)),hash3(i+vec3(1,0,1)),f.x),mix(hash3(i+vec3(0,1,1)),hash3(i+vec3(1,1,1)),f.x),f.y),f.z);}
float fbm3(vec3 p){return .55*noise3(p)+.3*noise3(p*2.13+7.1)+.15*noise3(p*4.57+12.7);}
float box(vec3 p,vec3 b,float r){vec3 q=abs(p)-b;return length(max(q,0.))+min(max(q.x,max(q.y,q.z)),0.)-r;}
float capsule(vec3 p,vec3 a,vec3 b,float r){vec3 v=b-a;float t=clamp(dot(p-a,v)/dot(v,v),0.,1.);return length(p-a-v*t)-r;}
float cylinder(vec3 p,float r,float h){vec2 d=abs(vec2(length(p.xz),p.y))-vec2(r,h);return min(max(d.x,d.y),0.)+length(max(d,0.));}
float centerY(){if(shape==0)return -.54;if(shape==1)return -.775;if(shape==2)return -.02;if(shape==3)return -.56;return -.56;}
float objectDistance(vec3 p){
  if(shape==0){p.xz*=1.+.17*p.y;return box(p,vec3(.52,.26,.92),.055)*.84;}
  if(shape==1)return box(p,vec3(.96,.065,.76),.018);
  if(shape==2)return length(p)-.84;
  if(shape==3){
    float a=p.z*.85;mat2 twist=mat2(cos(a),-sin(a),sin(a),cos(a));p.xy=twist*p.xy;
    float d=capsule(p,vec3(0,0,-1),vec3(0,0,1),.104);
    for(int i=0;i<6;i++){float angle=float(i)*PI/3.;vec3 center=vec3(.185*cos(angle),.185*sin(angle),0);d=min(d,capsule(p,center-vec3(0,0,1),center+vec3(0,0,1),.104));}
    return d*.82;
  }
  float outer=cylinder(p, .77+.10*p.y, .24)-.022;
  float inner=-cylinder(p-vec3(0,.11,0),.69+.10*p.y,.28);
  float bowl=max(outer,inner);
  float handle=box(p-vec3(1.03,.04,0),vec3(.43,.035,.09),.045);
  float hole=-cylinder(vec3(p.x-1.34,p.z,p.y-.04),.049,.15);
  return min(bowl,max(handle,hole))*.88;
}
vec2 scene(vec3 p){float d=objectDistance(p-vec3(0,centerY(),0));return d<p.y+.86?vec2(d,1):vec2(p.y+.86,2);}
vec3 surfaceNormal(vec3 p){const float e=.001;return normalize(vec3(scene(p+vec3(e,0,0)).x-scene(p-vec3(e,0,0)).x,scene(p+vec3(0,e,0)).x-scene(p-vec3(0,e,0)).x,scene(p+vec3(0,0,e)).x-scene(p-vec3(0,0,e)).x));}
float occlusion(vec3 p,vec3 n){float sum=0.,weight=1.;for(int i=1;i<=4;i++){float h=.06*float(i);sum+=(h-scene(p+n*h).x)*weight;weight*=.55;}return clamp(1.-sum*2.5,0.,1.);}
mat3 frame(vec3 n){vec3 helper=abs(n.y)<.95?vec3(0,1,0):vec3(0,0,1);vec3 t=normalize(cross(helper,n));return mat3(t,cross(n,t),n);}
vec3 world(vec3 d,float lod){
  float a=worldRotation;d.xz=mat2(cos(a),-sin(a),sin(a),cos(a))*d.xz;
  vec2 uv=vec2(atan(d.z,d.x)/(2.*PI)+.5,acos(clamp(d.y,-1.,1.))/PI);
  return textureLod(environmentMap,uv,lod).rgb;
}
vec3 fresnel(vec3 f0,float cosine){return f0+(1.-f0)*pow(1.-clamp(cosine,0.,1.),5.);}
float lambda(vec3 w,float ax,float ay){return .5*(sqrt(1.+(ax*ax*w.x*w.x+ay*ay*w.y*w.y)/max(w.z*w.z,.00001))-1.);}
float radicalInverse(uint bits){bits=(bits<<16u)|(bits>>16u);bits=((bits&0x55555555u)<<1u)|((bits&0xAAAAAAAAu)>>1u);bits=((bits&0x33333333u)<<2u)|((bits&0xCCCCCCCCu)>>2u);bits=((bits&0x0F0F0F0Fu)<<4u)|((bits&0xF0F0F0F0u)>>4u);bits=((bits&0x00FF00FFu)<<8u)|((bits&0xFF00FF00u)>>8u);return float(bits)*2.3283064365386963e-10;}
// Integrate the same rotated HDR world for conductor, paint, and oxide.
vec3 specularIBL(vec3 n,vec3 t,vec3 v,vec3 f0,float perceptualRoughness,float aniso){
  t=normalize(t-n*dot(t,n));vec3 b=cross(n,t);mat3 basis=mat3(t,b,n);
  vec3 localV=transpose(basis)*v;float nv=max(localV.z,.001);
  float alpha=max(.002,perceptualRoughness*perceptualRoughness),aspect=sqrt(1.-.9*aniso);
  float ax=alpha/aspect,ay=alpha*aspect;
  vec3 sum=vec3(0);
  for(int i=0;i<96;i++){
    if(i>=samples)break;
    vec2 xi=vec2((float(i)+.5)/float(samples),radicalInverse(uint(i)));
    float r=sqrt(xi.x/(1.-xi.x)),phi=2.*PI*xi.y;
    vec3 h=normalize(vec3(ax*r*cos(phi),ay*r*sin(phi),1.));
    float vh=dot(localV,h);if(vh<=0.)continue;
    vec3 l=reflect(-localV,h);if(l.z<=0.)continue;
    float denom=pow(h.x/ax,2.)+pow(h.y/ay,2.)+h.z*h.z;
    float D=1./(PI*ax*ay*denom*denom);
    float pdf=max(.000001,D*h.z/(4.*vh));
    vec3 worldL=basis*l;
    float solidAngleTexel=2.*PI*PI*max(.02,sqrt(1.-worldL.y*worldL.y))/(environmentSize.x*environmentSize.y);
    float solidAngleSample=1./(float(samples)*pdf);
    float lod=max(0.,.5*log2(solidAngleSample/solidAngleTexel));
    float G=1./(1.+lambda(localV,ax,ay)+lambda(l,ax,ay));
    sum+=world(worldL,lod)*fresnel(f0,vh)*(G*vh/(nv*h.z));
  }
  return sum/float(samples);
}
vec3 diffuseIBL(vec3 n){
  mat3 basis=frame(n);vec3 sum=vec3(0);
  for(int i=0;i<12;i++){float u=(float(i)+.5)/12.,phi=2.*PI*radicalInverse(uint(i));vec3 l=vec3(sqrt(u)*cos(phi),sqrt(u)*sin(phi),sqrt(1.-u));sum+=world(basis*l,5.);}
  return sum/12.;
}
// Sparse jittered capsules with coverage-preserving pixel filtering.
float scratchField(vec2 q,float footprint){
  float pitch=.28,aa=max(footprint*.5,.00005),coverage=0.;
  vec2 cell=floor(q/pitch);
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
    vec2 id=cell+vec2(float(x),float(y));float seed=hash3(vec3(id,3.1));
    if(seed<.35)continue;
    vec2 center=(id+vec2(.12)+.76*vec2(hash3(vec3(id,7.)),hash3(vec3(id,19.))))*pitch;
    float angle=(hash3(vec3(id,29.))-.5)*1.2;
    vec2 direction=vec2(cos(angle),sin(angle));
    float halfLength=(.08+.34*hash3(vec3(id,43.)))*pitch;
    vec2 delta=q-center;
    float distance=length(delta-direction*clamp(dot(delta,direction),-halfLength,halfLength));
    float radius=.0005+.0009*seed;
    float mark=(1.-smoothstep(max(0.,radius-aa),radius+aa,distance))*min(1.,radius/aa);
    coverage=max(coverage,mark);
  }
  return coverage*(1.-smoothstep(.02,.05,footprint));
}
float heightField(vec3 p,vec2 uv,float footprint){
  vec2 q=uv*textureScale;
  float fineFade=1.-smoothstep(.002,.015,footprint*textureScale);
  float h=.000035*(fbm3(p*textureScale*40.)-.5);
  if(finish==1||finish==2)h+=.000045*(noise(q*vec2(2.,230.))-.5)*fineFade;
  if(finish==3)h+=.01*(noise3(p*textureScale*18.)-.5);
  if(finish==4)h+=.0025*(fbm3(p*textureScale*55.)-.5);
  h-=scratches*.0005*scratchField(q,footprint*textureScale);
  h+=useTexture*.004*(texture(detailMap,q*.5+.5).r-.5);
  return h*textureStrength;
}
void materialFrame(vec3 p,vec3 n,out vec2 uv,out vec3 tangent,out vec3 bitangent){
  if(abs(n.y)>.6){tangent=vec3(1,0,0);bitangent=vec3(0,0,-sign(n.y));}
  else if(abs(n.x)>abs(n.z)){tangent=vec3(0,0,1);bitangent=vec3(0,-sign(n.x),0);}
  else{tangent=vec3(1,0,0);bitangent=vec3(0,sign(n.z),0);}
  tangent=normalize(tangent-n*dot(tangent,n));bitangent=cross(n,tangent);
  uv=vec2(dot(p,tangent),dot(p,bitangent));
  if(tangentMode==1&&abs(n.y)>.6){
    tangent=normalize(vec3(-p.z,.00001,p.x));bitangent=cross(n,tangent);
    uv=vec2(atan(p.z,p.x)*max(.01,length(p.xz)),length(p.xz));
  }
  if(tangentMode==2){
    vec3 along=vec3(-.85*p.y,.85*p.x,1.);tangent=normalize(along-n*dot(along,n));bitangent=cross(n,tangent);
    uv=vec2(p.z,atan(n.y,n.x)*.105);
  }
  float a=brushAngle;vec3 t=tangent,b=bitangent;
  tangent=cos(a)*t+sin(a)*b;bitangent=-sin(a)*t+cos(a)*b;
  uv=mat2(cos(a),-sin(a),sin(a),cos(a))*uv;
}
vec3 shadeMetal(vec3 p,vec3 n,vec3 v,float ao){
  vec2 uv;vec3 t,b;materialFrame(p,n,uv,t,b);
  float footprint=max(length(dFdx(uv)),length(dFdy(uv)));
  float e=max(.0003,footprint*.6);
  float h=heightField(p,uv,footprint);
  vec2 gradient=vec2(heightField(p+t*e,uv+vec2(e,0),footprint)-heightField(p-t*e,uv-vec2(e,0),footprint),heightField(p+b*e,uv+vec2(0,e),footprint)-heightField(p-b*e,uv-vec2(0,e),footprint))/(2.*e);
  vec2 q=uv*textureScale;
  float patches=fbm3(p*textureScale*6.1)+.12*noise3(p*textureScale*53.);
  float rust=corrosion<=0.?0.:smoothstep(1.-corrosion-.055,1.-corrosion+.055,patches);
  float scratch=scratchField(q,footprint*textureScale)*scratches;
  float chips=fbm3(p*textureScale*9.)+.2*noise3(p*textureScale*60.);
  float coating=paint<=0.?0.:smoothstep(1.-paint-.04,1.-paint+.04,chips);
  coating*=1.-scratch;
  rust*=1.-coating;
  // Paint and oxide bury most substrate microgrooves.
  gradient*=1.-.8*max(rust,coating);
  vec3 sn=normalize(n-t*gradient.x-b*gradient.y);
  float micro=noise3(p*textureScale*48.);
  float r=clamp(roughness+(micro-.5)*.12*textureStrength+scratch*.25,.025,.95);
  r=mix(r,.83,rust);r=mix(r,paintRoughness,coating);
  vec3 oxide=oxideColor*mix(.35,1.35,noise3(p*textureScale*21.));
  float metalness=(1.-rust)*(1.-coating);
  vec3 f0=mix(vec3(.04),metalF0,metalness);
  vec3 base=mix(oxide,paintColor,coating);
  if(viewMode==1)return vec3(clamp(.5+h*35.,0.,1.));
  if(viewMode==2)return sn*.5+.5;
  if(viewMode==3)return vec3(r);
  if(viewMode==4)return vec3(metalness);
  if(viewMode==5)return vec3(coating);
  if(viewMode==6)return vec3(rust);
  if(viewMode==7)return t*.5+.5;
  vec3 specular=specularIBL(sn,t,v,f0,r,anisotropy*metalness);
  vec3 diffuse=diffuseIBL(sn)*base*(1.-metalness)*.96;
  return (specular+diffuse)*ao;
}
vec3 toneMap(vec3 c){c*=exp2(exposure);c=(c*(2.51*c+.03))/(c*(2.43*c+.59)+.14);return pow(clamp(c,0.,1.),vec3(1./2.2));}
void main(){
  vec2 uv=(gl_FragCoord.xy-.5*resolution)/resolution.y;
  vec3 color;
  if(swatch==1){vec3 p=vec3(uv.x*.88,0,-uv.y*.88);vec3 v=vec3(sin(orbit)*cos(elevation),sin(elevation),cos(orbit)*cos(elevation));color=shadeMetal(p,vec3(0,1,0),v,1.);}
  else{
    vec3 target=vec3(.05,-.3,0),camera=target+cameraDistance*vec3(sin(orbit)*cos(elevation),sin(elevation),cos(orbit)*cos(elevation));
    vec3 forward=normalize(target-camera),right=normalize(cross(forward,vec3(0,1,0))),up=cross(right,forward);
    vec3 ray=normalize(forward*2.4+right*uv.x*2.+up*uv.y*2.);
    color=showWorld==1?world(ray,1.):mix(vec3(.014,.018,.023),vec3(.044,.051,.06),uv.y+.5);
    float travel=0.;vec2 hit=vec2(1,0);
    for(int i=0;i<160;i++){hit=scene(camera+ray*travel);if(hit.x<.0007||travel>18.)break;travel+=hit.x;}
    if(hit.x<.0007&&travel<18.){
      vec3 p=camera+ray*travel,n=surfaceNormal(p);float ao=occlusion(p,n);
      if(hit.y<1.5)color=shadeMetal(p-vec3(0,centerY(),0),n,-ray,ao);
      else{
        vec3 ground=diffuseIBL(vec3(0,1,0))*vec3(.055,.06,.065)*ao;
        float distanceFade=exp(-.045*dot(p.xz,p.xz));color=mix(color,ground,distanceFade);
      }
    }
  }
  outColor=vec4(viewMode==0?toneMap(color):clamp(color,0.,1.),1.);
}`
};
