/* HDR equirectangular world map, decoded to linear radiance. No runtime network. */
window.MetalEnvironment = (() => {
  function decodeHDR(bytes) {
    let offset=0;
    function line(){let s='';while(offset<bytes.length){const c=bytes[offset++];if(c===10)break;s+=String.fromCharCode(c);}return s.trim();}
    const magic=line(); if(!magic.startsWith('#?')) throw new Error('Expected a Radiance HDR file.');
    let header; do {header=line();} while(header && offset<bytes.length);
    const dimensions=/^-Y (\d+) \+X (\d+)$/.exec(line());
    if(!dimensions) throw new Error('HDR must use -Y +X scanline orientation.');
    const height=Number(dimensions[1]),width=Number(dimensions[2]);
    if(width*height>16777216)throw new Error('Use an HDR map up to 16 megapixels.');
    const rgba=new Float32Array(width*height*4),scan=new Uint8Array(width*4);
    for(let y=0;y<height;y++){
      if(bytes[offset]!==2||bytes[offset+1]!==2||((bytes[offset+2]<<8)|bytes[offset+3])!==width)throw new Error('Expected RGBE RLE scanlines.');
      offset+=4;
      for(let c=0;c<4;c++){
        let x=0;
        while(x<width){
          const code=bytes[offset++]; if(!code||offset>=bytes.length)throw new Error('Truncated HDR data.');
          const count=code>128?code-128:code;
          if(x+count>width)throw new Error('Invalid HDR run.');
          if(code>128){const value=bytes[offset++];for(let i=0;i<count;i++)scan[c*width+x++]=value;}
          else for(let i=0;i<count;i++)scan[c*width+x++]=bytes[offset++];
        }
      }
      for(let x=0;x<width;x++){
        const e=scan[3*width+x],factor=e?Math.pow(2,e-136):0,k=(y*width+x)*4;
        for(let c=0;c<3;c++)rgba[k+c]=scan[c*width+x]*factor;
        rgba[k+3]=1;
      }
    }
    return {width,height,rgba};
  }
  function fromBase64(text){const raw=atob(text),bytes=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);return decodeHDR(bytes);}
  function mipLevels(map){
    const levels=[map];
    while(levels[levels.length-1].width>1||levels[levels.length-1].height>1){
      const previous=levels[levels.length-1],width=Math.max(1,previous.width>>1),height=Math.max(1,previous.height>>1),rgba=new Float32Array(width*height*4);
      for(let y=0;y<height;y++)for(let x=0;x<width;x++)for(let c=0;c<4;c++){
        let sum=0;for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++)sum+=previous.rgba[(Math.min(previous.height-1,y*2+dy)*previous.width+Math.min(previous.width-1,x*2+dx))*4+c];
        rgba[(y*width+x)*4+c]=sum*0.25;
      }
      levels.push({width,height,rgba});
    }
    return levels;
  }
  function upload(gl,levels){
    const texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,texture);
    levels.forEach((m,level)=>gl.texImage2D(gl.TEXTURE_2D,level,gl.RGBA16F,m.width,m.height,0,gl.RGBA,gl.FLOAT,m.rgba));
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.REPEAT);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    return texture;
  }
  function displayChannel(x){x=Math.max(0,(x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14));return Math.round(Math.min(1,Math.pow(x,1/2.2))*255);}
  function preview(map,canvas){
    canvas.width=512;canvas.height=256;const ctx=canvas.getContext('2d'),image=ctx.createImageData(512,256);
    for(let y=0;y<256;y++)for(let x=0;x<512;x++){
      const k=(Math.floor(y/256*map.height)*map.width+Math.floor(x/512*map.width))*4,j=(y*512+x)*4;
      for(let c=0;c<3;c++)image.data[j+c]=displayChannel(map.rgba[k+c]);image.data[j+3]=255;
    }
    ctx.putImageData(image,0,0);
  }
  async function readImage(file){
    if(/\.hdr$/i.test(file.name))return decodeHDR(new Uint8Array(await file.arrayBuffer()));
    const bitmap=await createImageBitmap(file),canvas=document.createElement('canvas');
    canvas.width=Math.min(2048,bitmap.width);canvas.height=Math.max(1,Math.round(bitmap.height*canvas.width/bitmap.width));
    const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(bitmap,0,0,canvas.width,canvas.height);bitmap.close();
    const pixels=ctx.getImageData(0,0,canvas.width,canvas.height).data,rgba=new Float32Array(pixels.length);
    for(let i=0;i<pixels.length;i++){const v=pixels[i]/255;rgba[i]=i%4===3?1:(v<=0.04045?v/12.92:Math.pow((v+0.055)/1.055,2.4));}
    return {width:canvas.width,height:canvas.height,rgba};
  }
  return {fromBase64,decodeHDR,mipLevels,upload,preview,readImage};
})();
