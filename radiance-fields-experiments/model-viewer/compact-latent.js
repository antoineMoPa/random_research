// Browser executor for the common image/voxel latent, including posed candidate views.
import { dense, normalize } from './latent-field.js';
import { ISO, sigmoid, silu, cameraFeatures, concatenate, conv, transpose, sourceFeatures, worldGrid,
  viewLatentsFromParts, candidateImage, samplePlane } from './novel-view.js';

const WORLD_SIDE = 16;
const WORLD_POINTS = WORLD_SIDE ** 3;
const GLOBAL_SIZE = 2048;

export function offsetCameras([yaw, pitch] = ISO, count = 12, layout = 'rings') {
  const pattern = [];
  if (layout === 'rings') {
    for (const elevation of [-30, 30]) for (let i = 0; i < count / 2; i++) {
      pattern.push([360 * i / (count / 2), elevation]);
    }
  } else if (layout === 'near') {
    const half=count/2;
    for (let i=-half;i<=half;i++) if (i) pattern.push([90*i/half,0]);
  } else {
    for (let i = 0; i < count; i++) {
      const elevation = layout === 'orbit' ? 0 : i % 2 === 0 ? -30 : 30;
      pattern.push([360 * i / count, elevation]);
    }
  }
  const cameras = [];
  for (const [azimuth, elevation] of pattern) {
    let y = yaw + azimuth, p = pitch + elevation;
    if (p > 90) { y += 180; p = 180 - p; }
    else if (p < -90) { y += 180; p = -180 - p; }
    cameras.push([((y % 360) + 360) % 360, p]);
  }
  return cameras;
}

function channelFirst(field, channels, points) {
  const result = new Float32Array(field.length);
  for (let i = 0; i < points; i++) for (let c = 0; c < channels; c++) result[c * points + i] = field[i * channels + c];
  return result;
}

function weights(logits) {
  const max = Math.max(...logits), values = logits.map(x => Math.exp(x - max));
  const sum = values.reduce((a,b) => a+b, 0);
  return values.map(x => x / sum);
}

function weighted(values, confidence) {
  const out = new Float32Array(values[0].length);
  for (let index = 0; index < values.length; index++) {
    for (let i = 0; i < out.length; i++) out[i] += values[index][i] * confidence[index];
  }
  return out;
}

// Per-voxel confidence-weighted and max aggregation, used for real or generated views.
function spatialPooling(features, scores, count = WORLD_POINTS) {
  const out = new Float32Array(32 * count);
  for (let point = 0; point < count; point++) {
    const confidence = weights(scores.map(v => v[point]));
    for (let c = 0; c < 16; c++) {
      const index = c * count + point;
      let mean = 0, max = -Infinity;
      for (let view = 0; view < features.length; view++) {
        const value = features[view][index];
        mean += confidence[view] * value;
        max = Math.max(max, value);
      }
      out[index] = mean;
      out[index + 16 * count] = max;
    }
  }
  return out;
}

function spatialPatch(tensors) {
  const weight=tensors['latent_compress.weight'];
  return weight ? Math.round(Math.cbrt(weight.length/(16*tensors['latent_compress.bias'].length))) : 1;
}

function pack(global, world, tensors) {
  const patch=spatialPatch(tensors);
  const spatial = tensors['latent_compress.weight']
    ? conv(world, WORLD_SIDE, 3, patch, patch, 0, tensors, 'latent_compress', false)
    : world;
  return concatenate(global, spatial);
}

export function imageCode(images, cameras, tensors) {
  if (!images.length || images.length !== cameras.length) throw Error('Specify one camera per source image');
  const sources = images.map((image, i) => sourceFeatures(image, tensors, cameras[i]));
  const worlds = sources.map((source, i) => worldGrid(source.features, tensors, source.local, cameras[i]));
  const coordinates = cameras.map(cameraFeatures);
  const logits = sources.map((source, i) => dense(concatenate(source.features, coordinates[i]), tensors, 'source_weight')[0]);
  const confidence = weights(logits);
  const global = weighted(sources.map(s => s.features), confidence);
  const world = weighted(worlds, confidence);
  if (worlds.length > 1 && tensors['source_confidence.0.weight']) {
    const scores = worlds.map((value, i) => {
      const pose = new Float32Array(8 * WORLD_POINTS);
      for (let c = 0; c < 8; c++) pose.fill(coordinates[i][c], c * WORLD_POINTS, (c+1) * WORLD_POINTS);
      const hidden = conv(concatenate(value, pose),16,3,1,1,0,tensors,'source_confidence.0');
      return conv(hidden,16,3,1,1,0,tensors,'source_confidence.2',false).map(x=>x+logits[i]);
    });
    const pool = spatialPooling(worlds, scores);
    const hidden = conv(pool,16,3,3,1,1,tensors,'source_residual.0');
    const residual = conv(hidden,16,3,1,1,0,tensors,'source_residual.2',false);
    for (let i=0;i<world.length;i++) world[i]+=residual[i];
  }
  return pack(global, world, tensors);
}

export function fieldCode(field, tensors) {
  const input = channelFirst(field,4,64**3);
  let spatial = conv(input,64,3,3,2,1,tensors,'field_stem.0');
  spatial = conv(spatial,32,3,3,2,1,tensors,'field_stem.2');
  spatial = conv(spatial,16,3,3,1,1,tensors,'field_stem.4');
  const pooled = new Float32Array(32*4**3);
  for (let c=0;c<32;c++) for (let x=0;x<16;x++) for (let y=0;y<16;y++) for (let z=0;z<16;z++) {
    const source = c*WORLD_POINTS+(x*16+y)*16+z;
    const destination = c*64+(Math.floor(x/4)*4+Math.floor(y/4))*4+Math.floor(z/4);
    pooled[destination] += spatial[source]/64;
  }
  const global = normalize(dense(pooled,tensors,'field_global.2'),tensors,'field_global.3').map(silu);
  const world = worldGrid(global,tensors);
  const residual = conv(spatial,16,3,1,1,0,tensors,'field_world',false);
  for (let i=0;i<world.length;i++) world[i]+=residual[i];
  if (tensors['field_patch.0.weight']) {
    const patch = conv(input,64,3,4,4,0,tensors,'field_patch.0');
    const detail = conv(patch,16,3,1,1,0,tensors,'field_patch.2',false);
    for (let i=0;i<world.length;i++) world[i]+=detail[i];
  }
  return pack(global, world, tensors);
}

function projectGeneratedViews(values,cameras,tensors,prefix,context,latentInput=false) {
  const side = latentInput ? 8 : 16;
  const features = [], scores = [];
  const query=tensors[`${prefix}.query.weight`] ? conv(context,16,3,1,1,0,tensors,`${prefix}.query`,false) : null;
  for (let view=0;view<values.length;view++) {
    const inputSide=latentInput ? 8 : 64, stride=latentInput ? 1 : 2;
    let image = conv(values[view],inputSide,2,3,stride,1,tensors,`${prefix}.encoder.0`);
    image = conv(image,inputSide/stride,2,3,stride,1,tensors,`${prefix}.encoder.2`);
    const condition = dense(cameraFeatures(cameras[view]),tensors,`${prefix}.camera`);
    for (let c=0;c<16;c++) for(let i=0;i<side*side;i++) image[c*side*side+i]+=condition[c];
    const confidence = conv(image,side,2,1,1,0,tensors,`${prefix}.confidence`,false);
    const featureVolume = new Float32Array(16*WORLD_POINTS), scoreVolume = new Float32Array(WORLD_POINTS);
    const [sy,cy,sp,cp] = cameraFeatures(cameras[view]);
    for(let x=0;x<16;x++) for(let y=0;y<16;y++) for(let z=0;z<16;z++) {
      const p=(x*16+y)*16+z,wx=2*x/15-1,wy=2*y/15-1,wz=2*z/15-1;
      const u=(wx*cy-wz*sy)/1.08, v=(-wx*sy*sp+wy*cp-wz*cy*sp)/1.08;
      let score=samplePlane(confidence,side,0,u,v);
      for(let c=0;c<16;c++) {
        const offset=c*WORLD_POINTS+p;
        const value=samplePlane(image,side,c,u,v);
        featureVolume[offset]=value;
        if (query) score+= .25*query[offset]*value;
      }
      scoreVolume[p]=score;
    }
    features.push(featureVolume); scores.push(scoreVolume);
  }
  const pool=spatialPooling(features,scores);
  return conv(conv(pool,16,3,3,1,1,tensors,`${prefix}.merge.0`),16,3,1,1,0,tensors,`${prefix}.merge.2`,false);
}

export function decodeCode(code,tensors,config,anchor=ISO,onViews) {
  const global=code.subarray(0,GLOBAL_SIZE), spatial=code.subarray(GLOBAL_SIZE);
  const patch=spatialPatch(tensors);
  let world=spatial;
  if (patch>1) world=transpose(spatial,WORLD_SIDE/patch,3,tensors,'latent_expand',patch,0,false,patch);
  else if (tensors['latent_expand.weight']) world=conv(spatial,WORLD_SIDE,3,1,1,0,tensors,'latent_expand',false);
  let seed=dense(global,tensors,'seed.0').map(silu);
  seed=transpose(seed,8,3,tensors,'seed.3');
  let volume=conv(concatenate(seed,world),16,3,3,1,1,tensors,'latent_volume.0');
  volume=conv(volume,16,3,3,1,1,tensors,'latent_volume.2');
  if (config.with_views) {
    const cameras=offsetCameras(anchor,config.view_count,config.view_layout);
    const candidates=viewLatentsFromParts(global,world,tensors,cameras);
    const images=candidates.map(value=>candidateImage(value,tensors,config.composite));
    if (onViews) onViews(images);
    const rgb=projectGeneratedViews(images,cameras,tensors,'view_features',volume);
    const codes=tensors['view_latent_features.encoder.0.weight']
      ? projectGeneratedViews(candidates,cameras,tensors,'view_latent_features',volume,true)
      : null;
    if (tensors['view_gate.0.weight']) {
      const hidden=conv(concatenate(volume,rgb,codes),16,3,1,1,0,tensors,'view_gate.0');
      const gates=conv(hidden,16,3,1,1,0,tensors,'view_gate.2',false);
      for(let i=0;i<volume.length;i++) {
        const p=i%WORLD_POINTS;
        volume[i]+= 2*sigmoid(gates[p])*rgb[i] + 2*sigmoid(gates[WORLD_POINTS+p])*codes[i];
      }
    } else {
      for(let i=0;i<volume.length;i++) volume[i]+=rgb[i];
      if (codes) for(let i=0;i<volume.length;i++) volume[i]+=codes[i];
    }
  }
  let high=transpose(volume,16,3,tensors,'upsample.0');
  high=conv(high,32,3,3,1,1,tensors,'upsample.2');
  high=transpose(high,32,3,tensors,'upsample.4');
  const logits=conv(high,64,3,3,1,1,tensors,'upsample.6',false);
  let patches=null;
  if(tensors['detail_decoder.0.weight']) {
    const local=conv(concatenate(volume,world),16,3,3,1,1,tensors,'detail_decoder.0');
    patches=conv(local,16,3,1,1,0,tensors,'detail_decoder.2',false);
  }
  const field=new Float32Array(4*64**3);
  for(let x=0;x<64;x++) for(let y=0;y<64;y++) for(let z=0;z<64;z++) {
    const point=(x*64+y)*64+z;
    const low=(Math.floor(x/4)*16+Math.floor(y/4))*16+Math.floor(z/4);
    for(let c=0;c<4;c++) {
      const patchChannel=((c*4+x%4)*4+y%4)*4+z%4;
      const detail=patches ? patches[patchChannel*WORLD_POINTS+low] : 0;
      field[4*point+c]=sigmoid(logits[c*64**3+point]+detail);
    }
  }
  return field;
}

export function viewAtlas(images) {
  const result = new Float32Array(384*Math.ceil(images.length/6)*64*3);
  for (let view=0;view<images.length;view++) for(let y=0;y<64;y++) for(let x=0;x<64;x++) {
    const source=y*64+x, target=((Math.floor(view/6)*64+y)*384+(view%6)*64+x)*3;
    for(let c=0;c<3;c++) result[target+c]=images[view][c*4096+source];
  }
  return result;
}
