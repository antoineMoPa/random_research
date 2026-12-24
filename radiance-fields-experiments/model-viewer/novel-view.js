// Coordinate-conditioned generator and fusion adapters from novel_view.py.
import { dense, normalize } from './latent-field.js';

const BACKGROUND = [.068, .073, .101];
const ISO = [139, 35.26438968];
const sigmoid = x => 1 / (1 + Math.exp(-x));
const silu = x => x * sigmoid(x);
const radians = x => x * Math.PI / 180;
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

function cameraFeatures(camera) {
  const [yaw, pitch] = camera.map(radians);
  return Float32Array.of(Math.sin(yaw), Math.cos(yaw), Math.sin(pitch), Math.cos(pitch),
    Math.sin(2*yaw), Math.cos(2*yaw), Math.sin(2*pitch), Math.cos(2*pitch));
}

function concatenate(...arrays) {
  const result = new Float32Array(arrays.reduce((n, item) => n + item.length, 0));
  let offset = 0;
  for (const item of arrays) {
    result.set(item, offset);
    offset += item.length;
  }
  return result;
}

// Channel-first convolution. Padding is materialized once to keep the inner
// multiply-accumulate loops identical at the image and voxel boundaries.
function conv(input, side, rank, kernel, stride, padding, tensors, prefix, activate = true) {
  const weight = tensors[prefix + '.weight'];
  const bias = tensors[prefix + '.bias'];
  const inPoints = side ** rank;
  const channels = input.length / inPoints;
  const paddedSide = side + 2*padding;
  const paddedPoints = paddedSide ** rank;
  const outputSide = Math.floor((paddedSide-kernel)/stride)+1;
  const outputPoints = outputSide ** rank;
  const padded = new Float32Array(channels*paddedPoints);
  for (let c=0;c<channels;c++) for (let row=0;row<side**(rank-1);row++) {
    let destination=c*paddedPoints+padding;
    for (let axis=0;axis<rank-1;axis++) {
      const coordinate=Math.floor(row/side**(rank-2-axis))%side;
      destination+=(coordinate+padding)*paddedSide**(rank-axis-1);
    }
    const offset=c*inPoints+row*side;
    padded.set(input.subarray(offset,offset+side),destination);
  }
  const kernelPoints=kernel**rank;
  const offsets=new Int32Array(kernelPoints);
  for (let k=0;k<kernelPoints;k++) for (let axis=0;axis<rank;axis++) {
    offsets[k]+=(Math.floor(k/kernel**(rank-axis-1))%kernel)*paddedSide**(rank-axis-1);
  }
  const starts=new Int32Array(outputPoints);
  for (let point=0;point<outputPoints;point++) for (let axis=0;axis<rank;axis++) {
    starts[point]+=stride*(Math.floor(point/outputSide**(rank-axis-1))%outputSide)*paddedSide**(rank-axis-1);
  }
  const result=new Float32Array(bias.length*outputPoints);
  for (let dst=0;dst<bias.length;dst++) for (let point=0;point<outputPoints;point++) {
    let sum=bias[dst];
    for (let src=0;src<channels;src++) {
      const origin=src*paddedPoints+starts[point], w=(dst*channels+src)*kernelPoints;
      for (let k=0;k<kernelPoints;k++) sum+=padded[origin+offsets[k]]*weight[w+k];
    }
    result[dst*outputPoints+point]=activate?silu(sum):sum;
  }
  return result;
}

// Channel-first transposed convolution.
function transpose(input,side,rank,tensors,prefix,kernel=4,padding=1,activate=true,stride=2) {
  const bias=tensors[prefix+'.bias'], weight=tensors[prefix+'.weight'];
  const inPoints=side**rank,outSide=(side-1)*stride+kernel-2*padding,outPoints=outSide**rank;
  const channels=input.length/inPoints,kernelPoints=kernel**rank;
  const out=new Float32Array(bias.length*outPoints);
  for (let dst=0;dst<bias.length;dst++) out.fill(bias[dst],dst*outPoints,(dst+1)*outPoints);
  const destinations=Array.from({length:inPoints},(_,point)=>{
    const indices=new Int32Array(kernelPoints).fill(-1);
    for (let k=0;k<kernelPoints;k++) {
      let index=0, valid=true;
      for (let axis=0;axis<rank;axis++) {
        const x=stride*(Math.floor(point/side**(rank-axis-1))%side)+(Math.floor(k/kernel**(rank-axis-1))%kernel)-padding;
        if (x<0||x>=outSide) {valid=false;break;}
        index+=x*outSide**(rank-axis-1);
      }
      if (valid) indices[k]=index;
    }
    return indices;
  });
  for (let src=0;src<channels;src++) for (let point=0;point<inPoints;point++) {
    const value=input[src*inPoints+point], indices=destinations[point];
    for (let dst=0;dst<bias.length;dst++) {
      const w=(src*bias.length+dst)*kernelPoints, offset=dst*outPoints;
      for (let k=0;k<kernelPoints;k++) if (indices[k]>=0) out[offset+indices[k]]+=value*weight[w+k];
    }
  }
  return activate ? out.map(silu) : out;
}

function film(features,coordinates,tensors,prefix) {
  if (!tensors[prefix+'.0.weight']) return features;
  const h=dense(coordinates,tensors,prefix+'.0').map(silu);
  const factors=dense(h,tensors,prefix+'.2');
  return features.map((v,i)=>v*(1+factors[i])+factors[i+features.length]);
}

function sourceFeatures(image,tensors,sourceCamera=ISO) {
  const raster=new Float32Array(3*64*64);
  for (let i=0;i<64*64;i++) for (let c=0;c<3;c++) raster[c*64*64+i]=image[3*i+c]-BACKGROUND[c];
  let features=raster,side=64,local;
  for (const i of [0,2,4,6]) {
    features=conv(features,side,2,4,2,1,tensors,`generator.encoder.${i}`);
    side/=2;
    if (i===2) local=features;
  }
  features=normalize(dense(features,tensors,'generator.encoder.9'),tensors,'generator.encoder.10').map(silu);
  return {features:film(features,cameraFeatures(sourceCamera),tensors,'generator.source_film'),local};
}

function sample3d(data,side,channel,x,y,z,zeroPadding=true) {
  const x0=Math.floor(x),y0=Math.floor(y),z0=Math.floor(z);
  const dx=x-x0,dy=y-y0,dz=z-z0,offset=channel*side**3;
  let value=0;
  for (let a=0;a<=1;a++) for (let b=0;b<=1;b++) for (let c=0;c<=1;c++) {
    const ix=x0+a,iy=y0+b,iz=z0+c;
    if (zeroPadding&&(ix<0||iy<0||iz<0||ix>=side||iy>=side||iz>=side)) continue;
    const index=offset+(clamp(ix,0,side-1)*side+clamp(iy,0,side-1))*side+clamp(iz,0,side-1);
    value+=data[index]*(a?dx:1-dx)*(b?dy:1-dy)*(c?dz:1-dz);
  }
  return value;
}

function worldGrid(features,tensors,local,sourceCamera) {
  if (!tensors['generator.world_grid.0.weight']) return null;
  let world=dense(features,tensors,'generator.world_grid.0').map(silu);
  world=transpose(world,8,3,tensors,'generator.world_grid.3');
  world=conv(world,16,3,3,1,1,tensors,'generator.world_grid.5');
  if (local && tensors['generator.world_lift.0.weight']) {
    const [sy,cy,sp,cp]=cameraFeatures(sourceCamera), points=16**3;
    const lifted=new Float32Array(64*points);
    for (let x=0;x<16;x++) for (let y=0;y<16;y++) for (let z=0;z<16;z++) {
      const p=(x*16+y)*16+z,wx=2*x/15-1,wy=2*y/15-1,wz=2*z/15-1;
      const u=(wx*cy-wz*sy)/1.08,v=(-wx*sy*sp+wy*cp-wz*cy*sp)/1.08;
      for (let c=0;c<64;c++) lifted[c*points+p]=samplePlane(local,16,c,u,v);
    }
    const hidden=conv(concatenate(world,lifted),16,3,1,1,0,tensors,'generator.world_lift.0');
    const residual=conv(hidden,16,3,1,1,0,tensors,'generator.world_lift.2',false);
    for (let i=0;i<world.length;i++) world[i]+=residual[i];
  }
  return world;
}

function worldProjection(world,camera,tensors) {
  const [sy,cy,sp,cp]=cameraFeatures(camera);
  const rays=new Float32Array(16*16*8*8);
  for (let y=0;y<8;y++) for (let x=0;x<8;x++) for (let depth=0;depth<16;depth++) {
    const u=((x+.5)*2/8-1)*1.08,v=((y+.5)*2/8-1)*1.08,d=(2*depth/15-1)*Math.sqrt(3);
    const wx=u*cy-v*sy*sp-d*sy*cp;
    const wy=v*cp-d*sp;
    const wz=-u*sy-v*cy*sp-d*cy*cp;
    for (let c=0;c<16;c++) rays[(c*16+depth)*64+y*8+x]=sample3d(world,16,c,(wx+1)*7.5,(wy+1)*7.5,(wz+1)*7.5);
  }
  const projected=conv(rays,8,2,1,1,0,tensors,'generator.world_project.0');
  return conv(projected,8,2,1,1,0,tensors,'generator.world_project.2',false);
}

export function candidateLatents(image,tensors,cameras,sourceCamera=ISO) {
  const {features:source,local}=sourceFeatures(image,tensors,sourceCamera);
  const world=worldGrid(source,tensors,local,sourceCamera);
  return viewLatentsFromParts(source,world,tensors,cameras);
}

function viewLatentsFromParts(source,world,tensors,cameras) {
  return cameras.map(camera=>{
    const coordinates=cameraFeatures(camera);
    const features=film(source,coordinates,tensors,'generator.camera_film');
    const h=normalize(dense(concatenate(features,coordinates),tensors,'generator.condition.0'),tensors,'generator.condition.1').map(silu);
    const latent=dense(h,tensors,'generator.condition.3');
    if (world) {
      const residual=worldProjection(world,camera,tensors);
      for (let i=0;i<latent.length;i++) latent[i]+=residual[i];
    }
    return latent;
  });
}

export function candidateImage(latent,tensors,composite=false) {
  let features=conv(latent,8,2,3,1,1,tensors,'generator.decoder.0');
  for (const [side,index] of [[8,2],[16,4],[32,6]]) features=transpose(features,side,2,tensors,`generator.decoder.${index}`);
  const rgba=conv(features,64,2,3,1,1,tensors,'generator.decoder.8',false).map(sigmoid);
  if (composite) for (let c=0;c<3;c++) for (let i=0;i<4096;i++) rgba[c*4096+i]=rgba[c*4096+i]*rgba[3*4096+i]+BACKGROUND[c]*(1-rgba[3*4096+i]);
  return rgba;
}

function quantizedRgba(latent,tensors,composite) {
  return candidateImage(latent,tensors,composite).map(v=>Math.round(v*255)/255);
}

function attention(query,views,tensors) {
  const width=256,weight=tensors['adapter.attention.in_proj_weight'],bias=tensors['adapter.attention.in_proj_bias'];
  function project(input,part) {
    const out=new Float32Array(width);
    for (let j=0;j<width;j++) {
      const row=part*width+j;
      let sum=bias[row];
      for (let i=0;i<width;i++) sum+=input[i]*weight[row*width+i];
      out[j]=sum;
    }
    return out;
  }
  const q=project(query,0), keys=views.map(v=>project(v,1)), values=views.map(v=>project(v,2));
  const joined=new Float32Array(width),headWidth=64;
  for (let h=0;h<4;h++) {
    const scores=keys.map(k=>{
      let sum=0;
      for (let i=0;i<headWidth;i++) sum+=q[h*headWidth+i]*k[h*headWidth+i];
      return sum/Math.sqrt(headWidth);
    });
    const max=Math.max(...scores),weights=scores.map(s=>Math.exp(s-max)),denom=weights.reduce((a,b)=>a+b,0);
    for (let i=0;i<headWidth;i++) for (let v=0;v<views.length;v++) joined[h*headWidth+i]+=weights[v]/denom*values[v][h*headWidth+i];
  }
  return dense(joined,tensors,'adapter.attention.out_proj');
}

export function fuseCode(code,latents,tensors,config) {
  const mode=config.mode.replace('-direct','').replace('-calibrated','');
  const features=normalize(dense(code,tensors,'adapter.base.0'),tensors,'adapter.base.1').map(silu);
  let combined=features;
  if (mode!=='control') {
    const views=latents.map((latent,index)=>{
      let values=latent;
      if (mode==='rgb') {
        values=quantizedRgba(latent,tensors,config.composite);
        for (const [side,layer] of [[64,0],[32,2],[16,4]]) values=conv(values,side,2,4,2,1,tensors,`adapter.image.${layer}`);
      }
      return normalize(dense(concatenate(values,cameraFeatures(config.cameras[index])),tensors,'adapter.view.0'),tensors,'adapter.view.1').map(silu);
    });
    let summary;
    if (mode==='mean') summary=views[0].map((_,i)=>views.reduce((sum,v)=>sum+v[i],0)/views.length);
    else if (mode==='attention') summary=attention(features,views,tensors);
    else summary=concatenate(...views);
    combined=concatenate(features,summary);
  }
  const hidden=dense(combined,tensors,'adapter.output.0').map(silu);
  const residual=dense(hidden,tensors,'adapter.output.2');
  return code.map((v,i)=>v+(config.strength??1)*residual[i]);
}

function samplePlane(data,side,channel,u,v) {
  const x=(u+1)*side/2-.5,y=(v+1)*side/2-.5,x0=Math.floor(x),y0=Math.floor(y),dx=x-x0,dy=y-y0;
  let value=0;
  for (let a=0;a<=1;a++) for (let b=0;b<=1;b++) {
    const ix=x0+a,iy=y0+b;
    if (ix>=0&&iy>=0&&ix<side&&iy<side) value+=data[channel*side*side+iy*side+ix]*(a?dx:1-dx)*(b?dy:1-dy);
  }
  return value;
}

function renderCandidateReference(field,camera,side=64,steps=48) {
  const [sy,cy,sp,cp]=cameraFeatures(camera);
  const right=[cy,0,-sy],up=[-sy*sp,cp,-cy*sp],forward=[-sy*cp,-sp,-cy*cp];
  const result=new Float32Array(4*side*side),points=side*side;
  function voxel(x,y,z,channel) {
    return field[4*((x*64+y)*64+z)+channel];
  }
  function sample(x,y,z) {
    const px=(x+1)*31.5,py=(y+1)*31.5,pz=(z+1)*31.5;
    const x0=Math.floor(px),y0=Math.floor(py),z0=Math.floor(pz),dx=px-x0,dy=py-y0,dz=pz-z0;
    const value=[0,0,0,0];
    for(let a=0;a<=1;a++) for(let b=0;b<=1;b++) for(let c=0;c<=1;c++) {
      const ix=x0+a,iy=y0+b,iz=z0+c;
      if(ix<0||iy<0||iz<0||ix>=64||iy>=64||iz>=64) continue;
      const w=(a?dx:1-dx)*(b?dy:1-dy)*(c?dz:1-dz);
      for(let channel=0;channel<4;channel++) value[channel]+=w*voxel(ix,iy,iz,channel);
    }
    return value;
  }
  for(let y=0;y<side;y++) for(let x=0;x<side;x++) {
    const u=((x+.5)*2/side-1)*1.08,v=((y+.5)*2/side-1)*1.08;
    const origin=right.map((r,i)=>u*r+v*up[i]-3*forward[i]);
    let lo=-Infinity,hi=Infinity,valid=true;
    for(let axis=0;axis<3;axis++) {
      const d=forward[axis];
      if(Math.abs(d)<1e-6) {if(Math.abs(origin[axis])>1) valid=false;continue;}
      const a=(-1-origin[axis])/d,b=(1-origin[axis])/d;
      lo=Math.max(lo,Math.min(a,b));hi=Math.min(hi,Math.max(a,b));
    }
    let remaining=1;const rgb=[0,0,0];
    if(valid&&hi>lo) for(let step=0;step<steps;step++) {
      const delta=(hi-lo)/steps,t=lo+(step+.5)*delta;
      const value=sample(...origin.map((o,i)=>o+t*forward[i]));
      const sigma=-Math.log1p(-clamp(value[3],0,1-1e-6))*31.5;
      const alpha=-Math.expm1(-sigma*delta),weight=remaining*alpha;
      for(let c=0;c<3;c++) rgb[c]+=weight*value[c];
      remaining*=1-alpha;
    }
    const i=y*side+x;
    for(let c=0;c<3;c++) result[c*points+i]=rgb[c]+remaining*BACKGROUND[c];
    result[3*points+i]=1-remaining;
  }
  return result;
}

export function fuseSpatial(field,latents,tensors,config) {
  const mode=config.mode.replace('spatial-','').replace('-calibrated','');
  const side=32,points=side**3;
  const useAttention=mode==='latent-attention';
  const channels=mode==='rgb-delta'||useAttention?8:4;
  const candidates=mode==='control'?[]:latents.map((latent,index)=>{
    if (!mode.startsWith('rgb')) return conv(latent,8,2,1,1,0,tensors,'adapter.compress',false);
    const image=quantizedRgba(latent,tensors,config.composite);
    if (mode==='rgb-delta') {
      const reference=renderCandidateReference(field,config.cameras[index]);
      return concatenate(image,image.map((value,i)=>value-reference[i]));
    }
    return image;
  });
  const features=new Float32Array((7+(useAttention?16:candidates.length*channels))*points);
  const viewValues=Array.from({length:candidates.length},()=>new Float32Array(channels));
  const attentionScores=new Float32Array(candidates.length), attentionInput=new Float32Array(23);
  const attentionW=tensors['adapter.view_attention.0.weight'], attentionB=tensors['adapter.view_attention.0.bias'];
  const scoreW=tensors['adapter.view_attention.2.weight'],scoreB=tensors['adapter.view_attention.2.bias'];
  const coordinates=config.cameras.map(cameraFeatures);
  for(let x=0;x<side;x++) for(let y=0;y<side;y++) for(let z=0;z<side;z++) {
    const index=(x*side+y)*side+z;
    for(let a=0;a<2;a++) for(let b=0;b<2;b++) for(let c=0;c<2;c++) {
      const i=4*(((2*x+a)*64+2*y+b)*64+2*z+c);
      for(let k=0;k<4;k++) features[k*points+index]+=field[i+k]/8;
    }
    const wx=2*x/(side-1)-1,wy=2*y/(side-1)-1,wz=2*z/(side-1)-1;
    features[4*points+index]=wx;features[5*points+index]=wy;features[6*points+index]=wz;
    for(let v=0;v<candidates.length;v++) {
      const [sy,cy,sp,cp]=coordinates[v];
      const u=(wx*cy-wz*sy)/1.08, vv=(-wx*sy*sp+wy*cp-wz*cy*sp)/1.08;
      for(let c=0;c<channels;c++) {
        const value=samplePlane(candidates[v],mode.startsWith('rgb')?64:8,c,u,vv);
        if(useAttention) viewValues[v][c]=value;
        else features[(7+v*channels+c)*points+index]=value;
      }
      if(useAttention) {
        attentionInput.set(viewValues[v],0);
        for(let c=0;c<7;c++) attentionInput[8+c]=features[c*points+index];
        attentionInput.set(coordinates[v],15);
        let score=scoreB[0];
        for(let c=0;c<16;c++) {
          let total=attentionB[c];
          for(let j=0;j<23;j++) total+=attentionInput[j]*attentionW[c*23+j];
          score+=silu(total)*scoreW[c];
        }
        attentionScores[v]=score;
      }
    }
    if(useAttention) {
      const maxScore=Math.max(...attentionScores);let denom=0;
      for(let v=0;v<candidates.length;v++) denom+=(attentionScores[v]=Math.exp(attentionScores[v]-maxScore));
      for(let c=0;c<channels;c++) {
        let mean=0,max=-Infinity;
        for(let v=0;v<candidates.length;v++) {
          mean+=attentionScores[v]/denom*viewValues[v][c];max=Math.max(max,viewValues[v][c]);
        }
        features[(7+c)*points+index]=mean;
        features[(7+channels+c)*points+index]=max;
      }
    }
  }
  let hidden=features;
  for(const layer of [0,2,4]) hidden=conv(hidden,side,3,3,1,1,tensors,`adapter.network.${layer}`);
  const residual=conv(hidden,side,3,1,1,0,tensors,'adapter.network.6',false);
  const output=new Float32Array(field.length),strength=config.strength??1;
  for(let x=0;x<64;x++) for(let y=0;y<64;y++) for(let z=0;z<64;z++) for(let c=0;c<4;c++) {
    const i=4*((x*64+y)*64+z)+c, value=clamp(field[i],1e-5,1-1e-5);
    output[i]=sigmoid(Math.log(value/(1-value))+strength*sample3d(residual,side,c,x*31/63,y*31/63,z*31/63,false));
  }
  return output;
}

// Share the convolution and pose-conditioned generator with the compact model codec.
export { ISO, sigmoid, silu, cameraFeatures, concatenate, conv, transpose, sourceFeatures, worldGrid, viewLatentsFromParts, samplePlane };
