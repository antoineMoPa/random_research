import { readExperimentWeights } from './weight-cache.js';

let tensors, W, T, heads, blocks;
let checkpointId;
async function load(manifest) {
  const id = manifest.checkpoint_sha256 ?? 'bundled';
  if (tensors && checkpointId === id) return;
  const buffer = await readExperimentWeights(manifest);
  if (manifest.weight_bytes && buffer.byteLength !== manifest.weight_bytes) {
    throw Error('Model weight size does not match its manifest');
  }
  ({ width: W, tokens: T, heads, blocks } = manifest.config);
  tensors = Object.fromEntries(Object.entries(manifest.tensors).map(([name, spec]) => [
    name, new Float32Array(buffer, spec.offset, spec.shape.reduce((a, b) => a * b, 1)),
  ]));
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
self.onmessage = async ({ data: { embedding, manifest } }) => {
  try {
    await load(manifest);
    self.postMessage({ status: 'Running text → image…' });
    const image = stage(embedding, 'text_to_image', 64 * 64 * 3);
    self.postMessage({ status: 'Running image → six views…' });
    const views = stage(image, 'image_to_multiview', 6 * image.length);
    self.postMessage({ status: 'Running six views → radiance field…' });
    const field = stage(views, 'multiview_to_field', 32 ** 3 * 4);
    self.postMessage({ image, views, field }, [image.buffer, views.buffer, field.buffer]);
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
