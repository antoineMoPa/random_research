import { readExperimentWeights } from './weight-cache.js';

let tensors;
const W=164, T=8;
async function load() {
  if (tensors) return;
  const [manifest, buffer] = await Promise.all([
    fetch('weights.json').then(response => {
      if (!response.ok) throw Error('Cannot load weight manifest');
      return response.json();
    }),
    readExperimentWeights(),
  ]);
  tensors={}; for(const [name, spec] of Object.entries(manifest.tensors)) tensors[name]=new Float32Array(buffer,spec.offset,spec.shape.reduce((a,b)=>a*b,1));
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
function stage(input,name,inchunk,outchunk) {
 const p='stages.'+name+'.', get=n=>tensors[p+n];
 let x=linear(input,get('input.weight'),get('input.bias'),inchunk,W), pos=get('position');
 for(let i=0;i<x.length;i++)x[i]=gelu(x[i])+pos[i];
 for(let b=0;b<2;b++){
  const a='attention.'+b+'.', d='dense.'+b+'.';
  const qkv=linear(x,get(a+'in_proj_weight'),get(a+'in_proj_bias'),W,3*W), joined=new Float32Array(T*W);
  for(let h=0;h<4;h++)for(let t=0;t<T;t++){
   const scores=new Float64Array(T);let max=-Infinity;
   for(let s=0;s<T;s++){let v=0;for(let k=0;k<41;k++)v+=qkv[t*3*W+h*41+k]*qkv[s*3*W+W+h*41+k];scores[s]=v/Math.sqrt(41);max=Math.max(max,scores[s]);}
   let sum=0;for(let s=0;s<T;s++)sum+=(scores[s]=Math.exp(scores[s]-max));
   for(let k=0;k<41;k++){let v=0;for(let s=0;s<T;s++)v+=scores[s]/sum*qkv[s*3*W+2*W+h*41+k];joined[t*W+h*41+k]=v;}
  }
  let y=linear(joined,get(a+'out_proj.weight'),get(a+'out_proj.bias'),W,W);for(let i=0;i<x.length;i++)x[i]+=.5*y[i];
  y=linear(x,get(d+'0.weight'),get(d+'0.bias'),W,2*W);for(let i=0;i<y.length;i++)y[i]=gelu(y[i]);
  y=linear(y,get(d+'2.weight'),get(d+'2.bias'),2*W,W);for(let i=0;i<x.length;i++)x[i]+=.5*y[i];
 }
 const mixed=new Float32Array(x.length),mw=get('token_mix.weight'),mb=get('token_mix.bias');
 for(let t=0;t<T;t++)for(let j=0;j<W;j++){let v=mb[t];for(let s=0;s<T;s++)v+=mw[t*T+s]*x[s*W+j];mixed[t*W+j]=x[t*W+j]+v;}
 const y=linear(mixed,get('output.weight'),get('output.bias'),W,outchunk);for(let i=0;i<y.length;i++)y[i]=1/(1+Math.exp(-y[i]));return y;
}
self.onmessage=async e=>{try{await load();self.postMessage({status:'Running text → image…'});const image=stage(e.data,'text_to_image',48,1536);self.postMessage({status:'Running image → six views…'});const views=stage(image,'image_to_multiview',1536,9216);self.postMessage({status:'Running six views → radiance field…'});const field=stage(views,'multiview_to_field',9216,16384);self.postMessage({image,views,field},[image.buffer,views.buffer,field.buffer]);}catch(err){self.postMessage({error:err.message});}};
