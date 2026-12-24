import * as classic from './latent-field.js';
import * as funnel from './funnel-field.js';
import * as compact from './compact-latent.js';
import { candidateLatents, fuseCode, fuseSpatial } from './novel-view.js';
let lastField;
import { readExperimentWeights } from './weight-cache.js';
import { denoise } from './denoiser.js';
import { imageConditionedField } from './image-field.js';

let tensors, novelTensors, width, fieldWidth, T, heads, blocks;
let checkpointId;
function readTensor(buffer, {offset, shape, dtype}) {
  const length = shape.reduce((size, dimension) => size * dimension, 1);
  if (dtype !== 'float16') return new Float32Array(buffer, offset, length);
  const words = new Uint16Array(buffer, offset, length);
  const values = new Float32Array(length);
  const scales = Float32Array.from({length: 31}, (_, exponent) => 2 ** (Math.max(1, exponent) - 25));
  for (let i = 0; i < length; i++) {
    const word = words[i];
    const exponent = (word >> 10) & 31;
    const fraction = word & 1023;
    const sign = word & 32768 ? -1 : 1;
    values[i] = exponent === 31 ? (fraction ? NaN : sign * Infinity)
      : sign * (fraction + (exponent ? 1024 : 0)) * scales[exponent];
  }
  return values;
}
async function load(manifest) {
  const id = `${manifest.checkpoint_sha256 ?? 'bundled'}:${manifest.novel_view?.checkpoint_sha256 ?? ''}`;
  if (tensors && checkpointId === id) return;
  const buffer = await readExperimentWeights(manifest);
  if (manifest.weight_bytes && buffer.byteLength !== manifest.weight_bytes) {
    throw Error('Model weight size does not match its manifest');
  }
  ({ width, field_width: fieldWidth, tokens: T, heads, blocks } = manifest.config);
  tensors = Object.fromEntries(Object.entries(manifest.tensors).map(([name, spec]) => [
    name, readTensor(buffer, spec),
  ]));
  novelTensors = null;
  if (manifest.novel_view) {
    const auxiliary = manifest.novel_view;
    const buffer = await readExperimentWeights(auxiliary);
    if (buffer.byteLength !== auxiliary.weight_bytes) throw Error('Novel-view weights do not match the manifest.');
    novelTensors = Object.fromEntries(Object.entries(auxiliary.tensors).map(([name, spec]) => [name, readTensor(buffer, spec)]));
  }
  checkpointId = id;
}
function gelu(x) { // erf approximation, matching PyTorch's exact GELU to within 1e-7
  const a=Math.abs(x)/Math.SQRT2,t=1/(1+0.3275911*a);
  const erf=1-(((((1.061405429*t-1.453152027)*t+1.421413741)*t-0.284496736)*t+0.254829592)*t)*Math.exp(-a*a);
  return .5*x*(1+Math.sign(x)*erf);
}
function linear(x, weight, bias, ni, no) {
 const out=new Float32Array(T*no);
 for(let t=0;t<T;t++) for(let j=0;j<no;j++){let sum=bias[j],off=j*ni,base=t*ni;for(let i=0;i<ni;i++) sum+=x[base+i]*weight[off+i];out[t*no+j]=sum;}
 return out;
}
function stage(input,name,outputSize) {
 const W = name === 'multiview_to_field' ? (fieldWidth ?? width) : width;
 const inchunk = Math.ceil(input.length / T);
 const outchunk = Math.ceil(outputSize / T);
 if (input.length !== T * inchunk) {
  const padded = new Float32Array(T * inchunk);
  padded.set(input);
  input = padded;
 }
 const headWidth = W / heads;
 const p='stages.'+name+'.', get=n=>tensors[p+n];
 let x=linear(input,get('input.weight'),get('input.bias'),inchunk,W), pos=get('position');
 for(let i=0;i<x.length;i++)x[i]=gelu(x[i])+pos[i];
 for(let b=0;b<blocks;b++){
  const a='attention.'+b+'.', d='dense.'+b+'.';
  const qkv=linear(x,get(a+'in_proj_weight'),get(a+'in_proj_bias'),W,3*W), joined=new Float32Array(T*W);
  for(let h=0;h<heads;h++)for(let t=0;t<T;t++){
   const scores=new Float64Array(T);let max=-Infinity;
   for(let s=0;s<T;s++){let v=0;for(let k=0;k<headWidth;k++)v+=qkv[t*3*W+h*headWidth+k]*qkv[s*3*W+W+h*headWidth+k];scores[s]=v/Math.sqrt(headWidth);max=Math.max(max,scores[s]);}
   let sum=0;for(let s=0;s<T;s++)sum+=(scores[s]=Math.exp(scores[s]-max));
   for(let k=0;k<headWidth;k++){let v=0;for(let s=0;s<T;s++)v+=scores[s]/sum*qkv[s*3*W+2*W+h*headWidth+k];joined[t*W+h*headWidth+k]=v;}
  }
  let y=linear(joined,get(a+'out_proj.weight'),get(a+'out_proj.bias'),W,W);for(let i=0;i<x.length;i++)x[i]+=.5*y[i];
  y=linear(x,get(d+'0.weight'),get(d+'0.bias'),W,2*W);for(let i=0;i<y.length;i++)y[i]=gelu(y[i]);
  y=linear(y,get(d+'2.weight'),get(d+'2.bias'),2*W,W);for(let i=0;i<x.length;i++)x[i]+=.5*y[i];
 }
 const mixed=new Float32Array(x.length),mw=get('token_mix.weight'),mb=get('token_mix.bias');
 for(let t=0;t<T;t++)for(let j=0;j<W;j++){let v=mb[t];for(let s=0;s<T;s++)v+=mw[t*T+s]*x[s*W+j];mixed[t*W+j]=x[t*W+j]+v;}
 const y=linear(mixed,get('output.weight'),get('output.bias'),W,outchunk);for(let i=0;i<y.length;i++)y[i]=1/(1+Math.exp(-y[i]));return y.slice(0, outputSize);
}
self.onmessage = async ({ data: { embedding, image, images, cameras, manifest, reencode } }) => {
  try {
    await load(manifest);
    if (images?.length && image === undefined) image = images[0];
    const fromImage = image !== undefined;
    if (!fromImage && manifest.config.image_only) throw Error('Choose an image to reconstruct.');
    if (!fromImage) {
      self.postMessage({ status: 'Running text → image…' });
      image = stage(embedding, 'text_to_image', manifest.config.image_side ** 2 * 3);
    }
    const {image_field: imageField, image_side: imageSide, field_side: fieldSide} = manifest.config;
    if (imageField === 'compact-latent') {
      const poses = cameras ?? [[139, 35.26438968]];
      self.postMessage({status: `Encoding shared latent and generating ${manifest.config.view_count ?? 12} candidate views…`});
      const code = reencode ? compact.fieldCode(lastField, tensors) : compact.imageCode(images ?? [image], poses, tensors);
      let views;
      lastField = compact.decodeCode(code, tensors, manifest.config, reencode ? undefined : poses[0], candidates => { views = compact.viewAtlas(candidates); });
      const field = lastField.slice();
      self.postMessage({image, field, fieldSide, fromImage, code, reencode, views}, [image.buffer, field.buffer, code.buffer, ...(views ? [views.buffer] : [])]);
      return;
    }
    if (imageField === 'latent101' || imageField === 'latent125') {
      const codec = imageField === 'latent125' ? funnel : classic;
      self.postMessage({status: `Decoding ${(manifest.config.latent_dim ?? 1024).toLocaleString()} latent values…`});
      const generatedViews = {};
      let code = reencode ? codec.fieldCode(lastField, tensors) : codec.imageCode(image, tensors, generatedViews);
      const novel = !reencode && manifest.novel_view;
      let candidates;
      if (novel && novelTensors) {
        self.postMessage({status: 'Generating coordinate-conditioned candidate views…'});
        candidates = candidateLatents(image, novelTensors, novel.cameras);
        if (!novel.mode.startsWith('spatial-')) code = fuseCode(code, candidates, novelTensors, novel);
      }
      lastField = codec.decodeCode(code, tensors);
      if (!reencode && imageField === 'latent125') {
        lastField = funnel.preViewVoxelFeedback(lastField, generatedViews.values, tensors);
        lastField = funnel.latentViewFeedback(lastField, code, tensors);
        lastField = funnel.sourceVoxelFeedback(lastField, image, tensors);
        lastField = funnel.spatialDenoise(lastField, tensors);
      }
      if (novel && novelTensors && novel.mode.startsWith('spatial-')) {
        self.postMessage({status: 'Projecting candidate views into voxels…'});
        lastField = fuseSpatial(lastField, candidates, novelTensors, novel);
      }
      const field = lastField.slice();
      self.postMessage({image, field, fieldSide, fromImage, code, reencode}, [image.buffer, field.buffer, code.buffer]);
      return;
    }
    if (imageField === 'direct') {
      self.postMessage({ status: 'Running image → radiance field…' });
      const field = imageConditionedField(image, null, {imageSide, fieldSide}, name => tensors[`image_field.${name}`]);
      self.postMessage({image, field, fieldSide, fromImage}, [image.buffer, field.buffer]);
      return;
    }
    self.postMessage({ status: 'Running image → six views…' });
    const denoiserWidth = manifest.config.denoiser_width;
    const rawViews = stage(image, 'image_to_multiview', 6 * image.length);
    const views = denoise(rawViews, {side: manifest.config.image_side, channels: 3, atlas: true, width: denoiserWidth},
      name => tensors[`denoisers.image_to_multiview.${name}`]);
    self.postMessage({ status: 'Running six views → radiance field…' });
    let rawField = stage(views, 'multiview_to_field', fieldSide ** 3 * 4);
    if (imageField === 'skip') rawField = imageConditionedField(image, rawField, {imageSide, fieldSide}, name => tensors[`image_field.${name}`]);
    const field = denoise(rawField, {side: fieldSide, channels: 4, atlas: false, width: denoiserWidth},
      name => tensors[`denoisers.multiview_to_field.${name}`]);
    self.postMessage({ image, views, field, fieldSide, fromImage }, [image.buffer, views.buffer, field.buffer]);
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
