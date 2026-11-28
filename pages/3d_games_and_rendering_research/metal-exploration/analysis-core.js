/* Shared numerical contract: browser diagnostics and Node verification. */
(function(root){
  const SIZE=128,BINS=64;
  const srgbToLinear=x=>x<=.04045?x/12.92:Math.pow((x+.055)/1.055,2.4);
  function fft(real,imaginary){
    const n=real.length;
    for(let i=1,j=0;i<n;i++){let bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j){[real[i],real[j]]=[real[j],real[i]];[imaginary[i],imaginary[j]]=[imaginary[j],imaginary[i]];}}
    for(let length=2;length<=n;length<<=1){const angle=-2*Math.PI/length;for(let start=0;start<n;start+=length)for(let j=0;j<length/2;j++){
      const c=Math.cos(angle*j),s=Math.sin(angle*j),a=start+j,b=a+length/2,tr=real[b]*c-imaginary[b]*s,ti=real[b]*s+imaginary[b]*c;
      real[b]=real[a]-tr;imaginary[b]=imaginary[a]-ti;real[a]+=tr;imaginary[a]+=ti;
    }}
  }
  function spectrum(luminance){
    const n=SIZE,real=new Float64Array(n*n),imaginary=new Float64Array(n*n);
    const mean=luminance.reduce((a,b)=>a+b,0)/(n*n);let windowEnergy=0;
    for(let y=0;y<n;y++)for(let x=0;x<n;x++){
      const w=(.5-.5*Math.cos(2*Math.PI*x/(n-1)))*(.5-.5*Math.cos(2*Math.PI*y/(n-1))),i=y*n+x;
      real[i]=(luminance[i]-mean)*w;windowEnergy+=w*w;
    }
    for(let y=0;y<n;y++){const a=real.slice(y*n,(y+1)*n),b=new Float64Array(n);fft(a,b);real.set(a,y*n);imaginary.set(b,y*n);}
    for(let x=0;x<n;x++){const a=new Float64Array(n),b=new Float64Array(n);for(let y=0;y<n;y++){a[y]=real[y*n+x];b[y]=imaginary[y*n+x];}fft(a,b);for(let y=0;y<n;y++){real[y*n+x]=a[y];imaginary[y*n+x]=b[y];}}
    const power=new Array(n*n),radialSum=new Array(n/2+1).fill(0),radialCount=new Array(n/2+1).fill(0),directionalPower=new Array(36).fill(0);
    let totalAC=0;
    for(let y=0;y<n;y++)for(let x=0;x<n;x++){
      const sx=(x+n/2)%n,sy=(y+n/2)%n,k=sy*n+sx,dx=x-n/2,dy=y-n/2;
      const p=(real[k]*real[k]+imaginary[k]*imaginary[k])/(n*n*windowEnergy);power[y*n+x]=p;
      const radius=Math.hypot(dx,dy),band=Math.floor(radius);
      if(band<radialSum.length){radialSum[band]+=p;radialCount[band]++;}
      if(radius>=2&&radius<=n/2){const angle=(Math.atan2(dy,dx)+Math.PI)%Math.PI;directionalPower[Math.min(35,Math.floor(angle/Math.PI*36))]+=p;totalAC+=p;}
    }
    return {size:n,layout:'row-major fftshift; DC at [64,64]',window:'separable Hann, mean removed',powerUnits:'squared linear luminance per bin; divided by N² × sum(window²)',power,
      frequencyCyclesPerPixel:radialSum.map((_,i)=>i/n),radialMeanPower:radialSum.map((v,i)=>v/Math.max(1,radialCount[i])),
      directionDegrees:directionalPower.map((_,i)=>(i+.5)*5),directionPower:directionalPower,directionFraction:directionalPower.map(v=>totalAC?v/totalAC:0)};
  }
  function histogram(values){const counts=new Array(BINS).fill(0);for(const v of values)counts[Math.min(BINS-1,Math.max(0,Math.floor(v*BINS)))]++;return {counts,fraction:counts.map(n=>values.length?n/values.length:0)};}
  function summary(values){
    if(!values.length)return {mean:0,std:0,p05:0,p50:0,p95:0};
    const sorted=[...values].sort((a,b)=>a-b),mean=values.reduce((a,b)=>a+b,0)/values.length;
    return {mean,std:Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/values.length),p05:sorted[Math.floor(.05*(sorted.length-1))],p50:sorted[Math.floor(.5*(sorted.length-1))],p95:sorted[Math.floor(.95*(sorted.length-1))]};
  }
  function analyzeRGBA(data){
    if(data.length!==SIZE*SIZE*4)throw new Error('Expected a 128 × 128 RGBA crop.');
    const channels={r:[],g:[],b:[],saturation:[],intensity:[]},luminance=new Float64Array(SIZE*SIZE),valid=new Uint8Array(SIZE*SIZE);
    for(let i=0;i<SIZE*SIZE;i++){
      if(data[i*4+3]<128)continue;valid[i]=1;
      const r=data[i*4]/255,g=data[i*4+1]/255,b=data[i*4+2]/255,hi=Math.max(r,g,b),lo=Math.min(r,g,b);
      const intensity=.2126*srgbToLinear(r)+.7152*srgbToLinear(g)+.0722*srgbToLinear(b);
      channels.r.push(r);channels.g.push(g);channels.b.push(b);channels.saturation.push(hi?(hi-lo)/hi:0);channels.intensity.push(intensity);luminance[i]=intensity;
    }
    const stats=Object.fromEntries(Object.entries(channels).map(([key,values])=>[key,summary(values)]));
    for(let i=0;i<valid.length;i++)if(!valid[i])luminance[i]=stats.intensity.mean;
    return {sampleSize:SIZE,validPixels:channels.r.length,transparentPixelPolicy:'alpha < 128 excluded from histograms, filled with valid mean for FFT',
      colorSpace:{rgb:'display sRGB [0,1]',intensity:'linear Rec.709 luminance from sRGB',saturation:'HSV S in display sRGB'},
      binEdges:Array.from({length:BINS+1},(_,i)=>i/BINS),histograms:Object.fromEntries(Object.entries(channels).map(([key,values])=>[key,histogram(values)])),stats,fft:spectrum(luminance)};
  }
  const api={SIZE,BINS,srgbToLinear,fft,spectrum,analyzeRGBA};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.MetalAnalysisCore=api;
})(typeof window!=='undefined'?window:globalThis);
