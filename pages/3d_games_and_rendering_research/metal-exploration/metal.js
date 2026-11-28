/* @typedef {'ingot'|'sheet'|'sphere'|'wire'|'pan'} MetalShape */
/* @typedef {'polished'|'brushed'|'satin'|'hammered'|'cast'} MetalFinish */
(() => {
  const $=id=>document.getElementById(id),P=window.MetalPresets,E=window.MetalEnvironment;
  const rangeIds=['roughness','anisotropy','brush-angle','texture-scale','texture-strength','scratches','corrosion','paint','paint-roughness','world-rotation','exposure'];
  const controlIds=['study','metal','shape','finish','tangent-mode','view-mode','metal-color','paint-color','show-world','samples',...rangeIds];
  const scalarUniforms={roughness:'roughness',anisotropy:'anisotropy',textureScale:'texture-scale',textureStrength:'texture-strength',scratches:'scratches',corrosion:'corrosion',paint:'paint',paintRoughness:'paint-roughness',exposure:'exposure'};
  let orbit=.58,elevation=.49,cameraDistance=3.2,detailName=null,worldName='Studio Small 09 · 1K HDR';
  let defaultMap,currentMap,currentLevels,renderers=[],analysis;
  function options(id,items){for(const [value,item] of Object.entries(items)){const o=document.createElement('option');o.value=value;o.textContent=item.name;$(id).append(o);}}
  options('metal',P.metals);options('shape',P.shapes);options('finish',P.finishes);options('study',P.studies);
  const toLinear=x=>x<=.04045?x/12.92:Math.pow((x+.055)/1.055,2.4);
  const toSrgb=x=>x<=.0031308?x*12.92:1.055*Math.pow(x,1/2.4)-.055;
  function colorToLinear(hex){return [1,3,5].map(i=>toLinear(parseInt(hex.slice(i,i+2),16)/255));}
  function reflectanceToHex(rgb){return '#'+rgb.map(v=>Math.round(Math.max(0,Math.min(1,toSrgb(v)))*255).toString(16).padStart(2,'0')).join('');}
  function getState(){return {controls:Object.fromEntries(controlIds.map(id=>[id,$(id).value])),camera:{orbit,elevation,distance:cameraDistance},world:{name:worldName,width:currentMap.width,height:currentMap.height},detailMap:detailName};}
  function updateLabels(){
    for(const id of rangeIds)$(id+'-value').textContent=$(id).value+(id==='brush-angle'||id==='world-rotation'?'°':'');
    $('render-label').textContent=P.shapes[$('shape').value].name;
  }
  function applyMetal(){const m=P.metals[$('metal').value];$('metal-color').value=reflectanceToHex(m.f0);}
  function applyFinish(){const f=P.finishes[$('finish').value];$('roughness').value=f.roughness;$('anisotropy').value=f.anisotropy;$('texture-strength').value=f.strength;}
  function applyStudy(){
    const s=P.studies[$('study').value];$('metal').value=s.metal;$('shape').value=s.shape;$('finish').value=s.finish;$('tangent-mode').value=s.tangent;
    applyMetal();applyFinish();$('brush-angle').value=0;$('texture-scale').value=2;$('corrosion').value=s.corrosion;$('paint').value=s.paint;$('scratches').value=s.scratches;
    $('paint-color').value='#a83425';$('paint-roughness').value=.35;$('view-mode').value='shaded';$('material-note').textContent=s.note;
    draw();
  }
  function makeRenderer(canvas,isSwatch){
    const gl=canvas.getContext('webgl2',{antialias:false,alpha:false,preserveDrawingBuffer:true});if(!gl)throw new Error('This study requires WebGL 2.');
    const program=gl.createProgram();
    for(const [type,source] of [[gl.VERTEX_SHADER,window.MetalShader.vertex],[gl.FRAGMENT_SHADER,window.MetalShader.fragment]]){
      const shader=gl.createShader(type);gl.shaderSource(shader,source);gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(shader));gl.attachShader(program,shader);gl.deleteShader(shader);
    }
    gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(program));gl.useProgram(program);
    const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
    const attribute=gl.getAttribLocation(program,'position');gl.enableVertexAttribArray(attribute);gl.vertexAttribPointer(attribute,2,gl.FLOAT,false,0,0);
    const names=['resolution','environmentSize','environmentMap','detailMap','metalF0','paintColor','oxideColor','roughness','anisotropy','brushAngle','textureScale','textureStrength','scratches','corrosion','paint','paintRoughness','worldRotation','exposure','orbit','elevation','cameraDistance','useTexture','shape','finish','tangentMode','viewMode','swatch','showWorld','samples'];
    const u=Object.fromEntries(names.map(name=>[name,gl.getUniformLocation(program,name)]));
    let envTexture,hasDetail=false;
    const detail=gl.createTexture();gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,detail);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([128,128,128,255]));
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);gl.generateMipmap(gl.TEXTURE_2D);
    function setWorld(){gl.activeTexture(gl.TEXTURE0);if(envTexture)gl.deleteTexture(envTexture);envTexture=E.upload(gl,currentLevels);}
    function setDetail(image){hasDetail=!!image;if(image){gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,detail);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image);gl.generateMipmap(gl.TEXTURE_2D);}}
    function render(){
      const rect=canvas.getBoundingClientRect(),scale=Math.min(window.devicePixelRatio||1,1.5),width=Math.max(1,Math.round(rect.width*scale)),height=Math.max(1,Math.round(rect.height*scale));
      if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}
      gl.viewport(0,0,width,height);gl.useProgram(program);gl.uniform2f(u.resolution,width,height);gl.uniform2f(u.environmentSize,currentMap.width,currentMap.height);
      gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,envTexture);gl.uniform1i(u.environmentMap,0);
      gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,detail);gl.uniform1i(u.detailMap,1);gl.uniform1f(u.useTexture,hasDetail?1:0);
      gl.uniform3fv(u.metalF0,colorToLinear($('metal-color').value));gl.uniform3fv(u.paintColor,colorToLinear($('paint-color').value));gl.uniform3fv(u.oxideColor,P.metals[$('metal').value].oxide);
      for(const [key,id] of Object.entries(scalarUniforms))gl.uniform1f(u[key],Number($(id).value));
      gl.uniform1f(u.brushAngle,Number($('brush-angle').value)*Math.PI/180);gl.uniform1f(u.worldRotation,Number($('world-rotation').value)*Math.PI/180);
      gl.uniform1f(u.orbit,orbit);gl.uniform1f(u.elevation,elevation);gl.uniform1f(u.cameraDistance,cameraDistance);
      gl.uniform1i(u.shape,P.shapes[$('shape').value].id);gl.uniform1i(u.finish,P.finishes[$('finish').value].id);gl.uniform1i(u.tangentMode,P.tangentModes[$('tangent-mode').value]);gl.uniform1i(u.viewMode,P.viewModes[$('view-mode').value]);gl.uniform1i(u.swatch,isSwatch?1:0);gl.uniform1i(u.showWorld,Number($('show-world').value));gl.uniform1i(u.samples,Number($('samples').value));
      gl.drawArrays(gl.TRIANGLES,0,3);
    }
    setWorld();return {render,setWorld,setDetail,gl};
  }
  function draw(){updateLabels();try{for(const renderer of renderers)renderer.render();if(analysis)analysis.queue();}catch(error){$('status').textContent=error.message;console.error(error);}}
  function setWorld(map,name){currentMap=map;currentLevels=E.mipLevels(map);worldName=name;E.preview(map,$('world-preview'));for(const renderer of renderers)renderer.setWorld();$('world-name').textContent=name;draw();}
  try{
    defaultMap=E.fromBase64(window.MetalWorldData);currentMap=defaultMap;currentLevels=E.mipLevels(defaultMap);E.preview(defaultMap,$('world-preview'));
    renderers=[makeRenderer($('render'),false),makeRenderer($('swatch'),true)];
    analysis=window.MaterialAnalysis.create({render:$('render'),swatch:$('swatch'),reference:$('reference'),getState});
    $('study').value='machined';applyStudy();
    $('status').textContent='HDR world loaded · linear lighting · anisotropic GGX reflections';
  }catch(error){$('status').textContent='Renderer error: '+error.message;console.error(error);return;}
  $('study').addEventListener('change',applyStudy);$('reset').addEventListener('click',applyStudy);
  $('metal').addEventListener('change',()=>{applyMetal();draw();});$('finish').addEventListener('change',()=>{applyFinish();draw();});
  for(const id of ['shape','tangent-mode','view-mode','show-world','samples'])$(id).addEventListener('change',draw);
  for(const id of [...rangeIds,'metal-color','paint-color'])$(id).addEventListener('input',draw);
  const reference = $('reference');
  const referenceSections = [$('reference-preview'), $('findings'), $('analysis')];
  let referenceUrl;
  $('reference-file').addEventListener('change', event => {
    if (referenceUrl) URL.revokeObjectURL(referenceUrl);
    for (const section of referenceSections) section.hidden = true;
    const file = event.target.files[0];
    referenceUrl = file ? URL.createObjectURL(file) : undefined;
    $('reference-name').textContent = file?.name ?? '';
    if (referenceUrl) reference.src = referenceUrl;
    else reference.removeAttribute('src');
  });
  reference.addEventListener('load', () => {
    for (const section of referenceSections) section.hidden = false;
    $('status').textContent = 'Reference image loaded';
  });
  reference.addEventListener('error', () => {
    $('status').textContent = 'Reference image could not be decoded.';
  });
  $('world-file').addEventListener('change',async event=>{const file=event.target.files[0];if(!file)return;try{setWorld(await E.readImage(file),file.name);$('status').textContent='World map loaded: '+file.name;}catch(error){$('status').textContent=error.message;}});
  $('reset-world').addEventListener('click',()=>{setWorld(defaultMap,'Studio Small 09 · 1K HDR');$('world-file').value='';});
  $('texture-file').addEventListener('change',async event=>{
    const file=event.target.files[0];if(!file)return;
    try{const bitmap=await createImageBitmap(file),scratch=document.createElement('canvas');scratch.width=scratch.height=512;const ctx=scratch.getContext('2d');ctx.drawImage(bitmap,0,0,512,512);bitmap.close();
      const pixels=ctx.getImageData(0,0,512,512);for(let i=0;i<pixels.data.length;i+=4){const y=.2126*pixels.data[i]+.7152*pixels.data[i+1]+.0722*pixels.data[i+2];pixels.data[i]=pixels.data[i+1]=pixels.data[i+2]=y;}ctx.putImageData(pixels,0,0);
      detailName=file.name;renderers.forEach(r=>r.setDetail(scratch));draw();
    }catch(error){$('status').textContent='Detail texture: '+error.message;}
  });
  $('clear-texture').addEventListener('click',()=>{detailName=null;renderers.forEach(r=>r.setDetail(null));$('texture-file').value='';draw();});
  $('render-download').addEventListener('click',()=>{const a=document.createElement('a');a.download='metal-'+$('study').value+'.png';a.href=$('render').toDataURL('image/png');a.click();});
  let drag=null;
  $('render').addEventListener('pointerdown',event=>{drag={x:event.clientX,y:event.clientY,orbit,elevation};$('render').setPointerCapture(event.pointerId);});
  $('render').addEventListener('pointermove',event=>{if(!drag)return;orbit=drag.orbit+(event.clientX-drag.x)/$('render').clientWidth*3;elevation=Math.max(.05,Math.min(1.45,drag.elevation+(event.clientY-drag.y)/$('render').clientHeight*1.5));draw();});
  for(const event of ['pointerup','pointercancel'])$('render').addEventListener(event,()=>{drag=null;});
  $('render').addEventListener('wheel',event=>{event.preventDefault();cameraDistance=Math.max(2.1,Math.min(6,cameraDistance+event.deltaY*.003));draw();},{passive:false});
  let resizeFrame;new ResizeObserver(()=>{cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(draw);}).observe($('render'));
  window.MetalLab={getState,draw,analyze:()=>analysis.update(),setStudy:key=>{if(!P.studies[key])throw new Error('Unknown study');$('study').value=key;applyStudy();},gpuErrors:()=>renderers.map(r=>r.gl.getError())};
})();
