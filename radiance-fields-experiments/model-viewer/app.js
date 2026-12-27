import { hasCachedExperimentWeights, loadModelManifest } from './weight-cache.js';

const $=s=>document.querySelector(s), status=$('#status'), button=$('#run');
const worker = new Worker('worker.js', { type: 'module' });
const encoderModel = 'Xenova/all-MiniLM-L6-v2';
let encoder, fieldReady=false;
function paint(canvas, values, tileHeight = canvas.height) {
  const { width, height } = canvas;
  const context = canvas.getContext('2d');
  const image = context.createImageData(width, height);
  for (let y = 0; y < height; y++) {
    // Model images have their origin at the bottom left. Flip each view in place.
    const sourceY = Math.floor(y / tileHeight) * tileHeight + tileHeight - 1 - y % tileHeight;
    for (let x = 0; x < width; x++) {
      const source = (sourceY * width + x) * 3;
      const target = (y * width + x) * 4;
      for (let c = 0; c < 3; c++) image.data[target + c] = Math.round(values[source + c] * 255);
      image.data[target + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
}
const canvas=$('#volume'), gl=canvas.getContext('webgl2'); let yaw=139*Math.PI/180,pitch=35.264*Math.PI/180,zoom=1;
let draw=()=>{};
let lastImage, lastCode, projectedViewer, comparison, poseFree = false;
const version = $('#version');
let showResult;
version.onchange = () => showResult(comparison[version.selectedIndex]);
let latentColumns=64, latentCellWidth=8, latentCellHeight=6;
const roundtrip = $('#latent-roundtrip'), saveCode = $('#latent-save');
roundtrip.onclick = async () => {
  if (button.disabled || !lastImage) return;
  button.disabled = roundtrip.disabled = true;
  worker.postMessage({manifest: await modelManifest, image: lastImage, reencode: true});
};
saveCode.onclick = async () => {
  const { experiment } = await modelManifest;
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(Array.from(lastCode))], {type:'application/json'}));
  link.download = `radiance-${experiment}-latent.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
if(gl){
 const vs=`#version 300 es
 in vec2 p; void main(){gl_Position=vec4(p,0,1);}`;
 const fs=`#version 300 es
 precision highp float; precision highp sampler3D;
 uniform bool premultiplied; uniform sampler3D volume; uniform float yaw,pitch,zoom,fieldSide; out vec4 color;
 void main(){vec2 uv=(gl_FragCoord.xy/vec2(512.)*2.-1.)*1.08*zoom; float a=yaw,b=pitch;
 vec3 right=vec3(cos(a),0.,-sin(a)), up=vec3(-sin(a)*sin(b),cos(b),-cos(a)*sin(b)), forward=vec3(-sin(a)*cos(b),-sin(b),-cos(a)*cos(b));
 vec3 origin = uv.x * right + uv.y * up - 3. * forward;
 float start = -1e6, end = 1e6;
 for (int axis = 0; axis < 3; axis++) {
   if (abs(forward[axis]) < 1e-6) {
     if (abs(origin[axis]) > 1.) end = -1e6;
   } else {
     float t0 = (-1. - origin[axis]) / forward[axis];
     float t1 = (1. - origin[axis]) / forward[axis];
     start = max(start, min(t0, t1));
     end = min(end, max(t0, t1));
   }
 }
 vec3 rgb = vec3(0.);
 float trans = 1.;
 if (end > start) {
   float samples = max(64., fieldSide);
   float stepSize = (end - start) / samples;
   float inverseSpacing = (fieldSide - 1.) * .5;
   for (int i = 0; i < 128; i++) {
     if (float(i) >= samples || trans < .0001) break;
     vec3 xyz = origin + (start + (float(i) + .5) * stepSize) * forward;
     // Map the cube boundary to the outer voxel centers, as in align_corners=True.
     vec4 v = texture(volume, ((xyz.zyx + 1.) * inverseSpacing + .5) / fieldSide);
     float alpha = 1. - pow(max(1. - v.a, .000001), stepSize * inverseSpacing);
     if (premultiplied) v.rgb /= max(v.a, .000001);
     rgb += trans * alpha * v.rgb;
     trans *= 1. - alpha;
   }
 }
 color = vec4(rgb + trans * vec3(.068, .073, .101), 1.);
 }`;
 function shader(type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;}
 const program=gl.createProgram();gl.attachShader(program,shader(gl.VERTEX_SHADER,vs));gl.attachShader(program,shader(gl.FRAGMENT_SHADER,fs));gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));gl.useProgram(program);
 const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);const loc=gl.getAttribLocation(program,'p');gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);
 const texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_3D,texture);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_R,gl.CLAMP_TO_EDGE);
 const fieldSideUniform = gl.getUniformLocation(program, 'fieldSide');
 draw=()=>{if(!fieldReady)return;gl.uniform1f(gl.getUniformLocation(program,'yaw'),yaw);gl.uniform1f(gl.getUniformLocation(program,'pitch'),pitch);gl.uniform1f(gl.getUniformLocation(program,'zoom'),zoom);gl.viewport(0,0,512,512);gl.drawArrays(gl.TRIANGLES,0,3);};
 worker.onmessage = ({data}) => showResult(data);
 showResult = data => {
   if (data.status) {
     status.textContent = data.status;
     return;
   }
   if (data.error) {
     status.textContent = 'Error: ' + data.error;
     button.disabled = false;
     return;
   }
   if (data.code) {
     lastImage = data.image;
     lastCode = data.code;
     roundtrip.disabled = saveCode.disabled = false;
     $('#latent-source').textContent = (data.reencode ? 'Field encoder' : 'Image encoder') +
       ' · Blue is negative, orange is positive. Brighter values have larger magnitude.';
     const ctx = $('#latent-map').getContext('2d');
     lastCode.forEach((v, i) => {
       ctx.fillStyle = 'hsl(' + (v < 0 ? 210 : 30) + ' 90% ' + (10 + Math.min(65, Math.abs(v) * 24)) + '%)';
       ctx.fillRect(i % latentColumns * latentCellWidth, Math.floor(i / latentColumns) * latentCellHeight, latentCellWidth, latentCellHeight);
     });
   }
   if (!data.reencode) $('#result-image-title').textContent = data.fromImage ? 'Image prompt' : 'First impression';
   paint($('#image'), data.image);
   $('#generated-panel').hidden = !data.generated;
   if (data.generated) paint($('#generated-views'), data.generated);
   const views = $('#views');
   views.closest('.panel').hidden = !data.views;
   if (data.views) paint(views, data.views, 64);
   gl.bindTexture(gl.TEXTURE_3D, texture);
   // Half floats preserve the low opacities that round to zero in an 8-bit texture.
   const {fieldSide} = data;
   gl.uniform1f(fieldSideUniform, fieldSide);
   gl.uniform1i(gl.getUniformLocation(program, 'premultiplied'), data.projected ? 1 : 0);
   gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA16F, fieldSide, fieldSide, fieldSide, 0,
     gl.RGBA, data.field instanceof Uint16Array ? gl.HALF_FLOAT : gl.FLOAT, data.field);
   fieldReady = true;
   draw();
   status.textContent = data.label
     ? data.label + ' · ' + data.count + (data.count === 1 ? ' distinct image' : ' distinct images') + ' · drag to rotate.'
     : data.projected
     ? (version.selectedIndex ? 'Stage 19 · drag to rotate.' : 'Atlas-64 · drag to rotate.')
     : 'Generated. Drag the field to explore.';
   button.disabled = false;
 };
 let last;
 canvas.addEventListener('pointerdown', event => {
   last = [event.clientX, event.clientY];
   canvas.setPointerCapture(event.pointerId);
 });
 canvas.addEventListener('pointermove', event => {
   if (!last) return;
   yaw -= (event.clientX - last[0]) * .01;
   pitch = Math.max(-1.55, Math.min(1.55, pitch + (event.clientY - last[1]) * .01));
   last = [event.clientX, event.clientY];
   draw();
 });
 canvas.addEventListener('lostpointercapture', () => { last = null; });
 canvas.addEventListener('wheel', event => {
   event.preventDefault();
   zoom = Math.max(.5, Math.min(2, zoom * Math.exp(event.deltaY * .001)));
   draw();
 }, { passive: false });
}else{status.textContent='This viewer requires WebGL 2.';button.disabled=true;}
const confirmation = $('#download-confirmation');
const promptForm = $('#prompt-form');
const promptInput = $('#prompt');
const promptPicker = $('#experiment-prompts');
const examples = $('#examples');
const imageInput = $('#prompt-image');
const imagePreview = $('#image-preview');
const pasteImage = $('#paste-image');
const clearImage = $('#clear-image');
const imageTypes = new Set(imageInput.accept.split(','));
let promptImage, previewUrl, imageSelection = 0, imageOnly = false, compactModel = false;
let sourceImages = [];
let experimentDownloadApproved = false;
let encoderDownloadApproved = false;
const modelManifest = loadModelManifest().then(async model => {
  poseFree = Boolean(model.atlas);
  imageOnly = Boolean(model.config.image_only);
  compactModel = model.config.image_field === "compact-latent";
  if (compactModel) { latentColumns=256; latentCellWidth=latentCellHeight=2; imageInput.multiple=true; }
  $('#latent-tools').hidden = false;
  const latentDim = model.config.latent_dim ?? 1024;
  $('#latent-title').textContent = `${latentDim.toLocaleString()}-value code`;
  $('#latent-map').height = Math.ceil(latentDim / latentColumns) * latentCellHeight;
  if (imageOnly) {
    $('#text-inputs').hidden = true;
    $('.prompt-fields').dataset.imageOnly = 'true';
    $('#viewer-title').textContent = 'Image to voxels';
    $('#viewer-intro').textContent = 'Choose an example or upload an image, then rotate the reconstructed 3D field.';
    $('#image-hint').textContent = 'Choose a PNG, JPEG or WebP, or paste a copied image.';
    $('#viewer-footer').textContent = 'The reconstructed field is generated from a single view.';
    button.textContent = 'Reconstruct voxels →';
    if (gl) status.textContent = 'Choose an example or upload an image.';
  }
  if (compactModel) {
    const viewCount = model.config.view_count ?? 12;
    const layout = model.config.view_layout ?? 'rings';
    $('#viewer-intro').textContent = `Upload one or more posed images. The shared latent generates ${viewCount} novel views and a rotatable voxel field.`;
    $('#image-hint').textContent = 'Choose one or more images of the same object and enter the camera angles for each image.';
    $('#viewer-footer').textContent = model.config.view_latent_detail ? 'The voxel decoder combines the shared latent, generated images and their projected view codes.' : 'The compact model uses a shared latent and coordinate-conditioned views.';
    const views = $('#views'); views.width=384; views.height=Math.ceil(viewCount/6)*64;
    $('#views-count').textContent = `03 / ${viewCount} VIEWS`;
    views.nextElementSibling.style.display='block';
    views.nextElementSibling.textContent = {
      rings: 'Equally spaced yaw offsets at each of two pitch offsets (−30° and +30°).',
      staggered: 'Equally spaced yaw offsets alternate between −30° and +30° in pitch.',
      orbit: 'Equally spaced yaw offsets at the first image’s pitch.',
      near: 'Symmetric yaw offsets within 90° of the first image, at its pitch.',
    }[layout];
    if (promptImage) setPromptImage(promptImage, examples.value, sourceImages);
  }
  if (!model.projected) setupExamples(model.experiment).catch(() => { $('#example-picker').hidden = true; });
  $('#views').closest('.panel').hidden = true;
  const modelLabel = $('#model-label');
  modelLabel.textContent = compactModel ? `Accepted compact stage ${model.compact_stage} · ${(model.weight_bytes/1e6).toFixed(1)} MB` : model.novel_view ? 'Best accepted · novel-view fusion' : (model.report_url ? 'Live viewer model' : (model.experiment === 'baseline' ? 'Best accepted model' : `Experiment ${model.experiment}`));
  if (model.projected) {
    projectedViewer = await import('./projected.js');
    modelLabel.textContent = 'Atlas-64 · 64³ · local ' + model.device.toUpperCase();
    $('#viewer-intro').textContent = 'Try the jet or choose up to 12 posed images of one object. Compare both reconstructions at the same angle.';
    $('#image-hint').textContent = 'Images stay on this machine. Check yaw and pitch for each source before reconstructing.';
    $('#viewer-footer').textContent = 'Eight aligned predictions share one decoder. The twelve views below the input are rendered from the selected 3D field. ';
    if (poseFree) {
      modelLabel.textContent = 'Atlas · RGB only · local ' + model.device.toUpperCase();
      $('#viewer-title').textContent = 'Reconstruct an object';
      $('#viewer-intro').textContent = 'Choose 1–12 views in any order. Compare the three models from the same angle.';
      $('#image-hint').textContent = 'Center the full upright object on a plain background. Leave a small margin around it. The model checks alignment automatically. Images stay on this computer.';
      $('#viewer-footer').textContent = 'Camera angles are estimated from pixels. Symmetric objects and wide changes in viewpoint can confuse alignment. ';
      $('#image').width = $('#image').height = 256;
      version.replaceChildren(...['Atlas-128 · 128³', 'Atlas-64 · frozen', 'Stage 19 · baseline'].map(label => new Option(label)));
      $('#views').nextElementSibling.textContent = 'Twelve views rendered from the selected volume.';
    }
    const photos = document.createElement('a');
    photos.href = poseFree ? '../data/atlas-photos.html' : '../data/experiment/compact-latent/stage-19-internet-objects.html';
    photos.textContent = 'Photo comparisons →';
    $('#viewer-footer').append(photos);
    if (model.guide) {
      for (const [path, label] of [['projected-cells.pdf', 'Implementation guide'],
                                  ['projected-cells.typ', 'Typst source'], ['projected_demo.py', 'Python demo']]) {
        const link = document.createElement('a');
        link.href = '../guide/' + path;
        link.textContent = label;
        link.download = path;
        $('#viewer-footer').append(link);
      }
    }
    roundtrip.hidden = true;
    $('#latent-title').textContent = 'Shared code · 26,624 values (excludes local cells)';
    $('#source-poses').oninput = () => { imageSelection++; };
    projectedViewer.samples(model.gallery, examples, (files, index) => {
      imageInput.value = '';
      setPromptImage(files[0], index, files);
    });
  }
  if (model.accepted_description) modelLabel.title = model.accepted_description;
  const experimentLink = $('#experiment-link');
  experimentLink.href = model.novel_view ? '../data/baseline/novel-view/index.html' : (model.report_url ?? `../data/${model.experiment}/index.html`);
  experimentLink.textContent = model.report_url && !compactModel ? '← Research log' : '← Report';
  if (model.prompts?.length) {
    promptPicker.replaceChildren(new Option('Choose an object', ''), ...model.prompts.map(
      prompt => new Option(prompt.name, prompt.description)));
  }
  return model;
}).catch(error => {
  status.textContent = error.message;
  button.disabled = true;
  return null;
});

promptPicker.addEventListener('change', () => {
  if (promptPicker.value) promptInput.value = promptPicker.value;
});
promptInput.addEventListener('input', () => {
  promptPicker.value = promptInput.value;
  if (promptPicker.selectedIndex < 0) promptPicker.selectedIndex = 0;
});
async function setupExamples(experiment) {
  const base = `../data/${experiment}/`;
  const rows = await (await fetch(base + 'examples.json')).json();
  rows.forEach(({name, group}, i) => examples.add(new Option(name + ' · ' + group, String(i))));
  $('#example-picker').hidden = false;
  examples.onchange = async () => {
    const index = examples.value;
    if (!index) return;
    const selection = ++imageSelection;
    try {
      const response = await fetch(base + rows[index].file);
      if (!response.ok) throw Error('Missing sample');
      const blob = await response.blob();
      if (selection !== imageSelection) return;
      imageInput.value = '';
      setPromptImage(blob, index);
      status.textContent = 'Sample image ready. Generate to run the image encoder.';
    } catch {
      if (selection === imageSelection) status.textContent = 'Could not load the sample image.';
    }
  };
  const requested = new URLSearchParams(location.search).get('example');
  const selected = requested || (imageOnly ? '0' : '');
  if (selected && rows[selected]?.file && !imageSelection) {
    examples.value = selected;
    await examples.onchange();
  }
}

function setPromptImage(file, example = '', files = file ? [file] : []) {
  examples.value = example;
  imageSelection++;
  promptImage = file;
  sourceImages = files;
  const poseControls = $('#source-poses');
  poseControls.replaceChildren();
  poseControls.hidden = !compactModel || !file;
  if (compactModel && file) files.forEach((source, i) => {
    const row = document.createElement('div'); row.className='source-pose';
    const name = document.createElement('span'); name.textContent=source.name || `Source ${i+1}`; row.append(name);
    if (projectedViewer && files.length > 1) {
      const thumb = document.createElement('img');
      thumb.alt = '';
      thumb.onload = thumb.onerror = () => URL.revokeObjectURL(thumb.src);
      thumb.src = URL.createObjectURL(source);
      name.prepend(thumb);
    }
    if (poseFree) {
      row.style.gridTemplateColumns = '1fr';
      poseControls.append(row);
      return;
    }
    const preset = projectedViewer && files.length === 3 && i > 0;
    for (const [axis, value, min, max] of [['Yaw', preset ? 90*(i-1) : (139+60*i)%360, -360, 360], ['Pitch', preset ? 0 : 35.26438968, -90, 90]]) {
      const label=document.createElement('label'); label.textContent=axis+' (°)';
      const input=document.createElement('input'); input.type='number'; input.step='any'; input.min=min; input.max=max; input.value=value; input.required=true;
      label.append(input); row.append(label);
    }
    poseControls.append(row);
  });
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = file ? URL.createObjectURL(file) : '';
  if (file) imagePreview.src = previewUrl;
  else imagePreview.removeAttribute('src');
  imagePreview.hidden = !file || Boolean(projectedViewer && files.length > 1);
  const fromImage = Boolean(file);
  button.textContent = imageOnly ? 'Reconstruct voxels →' :
    fromImage ? 'Generate from image →' : 'Generate from text →';
  clearImage.hidden = !fromImage;
}
imageInput.addEventListener('change', () => setPromptImage(imageInput.files[0], '', Array.from(imageInput.files)));
clearImage.addEventListener('click', () => {
  imageInput.value = '';
  setPromptImage();
  status.textContent = 'Image removed.';
  imageInput.focus();
});
function usePastedImage(file) {
  imageInput.value = '';
  setPromptImage(file);
  status.textContent = 'Pasted image ready.';
}
document.addEventListener('paste', event => {
  const clipboard = event.clipboardData;
  if (confirmation.open || !clipboard) return;
  const file = Array.from(clipboard.files).find(file => imageTypes.has(file.type))
    ?? Array.from(clipboard.items).find(item => item.kind === 'file' && imageTypes.has(item.type))?.getAsFile();
  if (!file) return;
  event.preventDefault();
  usePastedImage(file);
});
if (navigator.clipboard?.read) {
  pasteImage.hidden = false;
  pasteImage.addEventListener('click', async () => {
    const selection = imageSelection;
    try {
      const items = await navigator.clipboard.read();
      const item = items.find(item => item.types.some(type => imageTypes.has(type)));
      if (item) {
        const image = await item.getType(item.types.find(type => imageTypes.has(type)));
        if (selection === imageSelection) usePastedImage(image);
      } else if (selection === imageSelection) {
        status.textContent = 'Copy a PNG, JPEG, or WebP image first.';
      }
    } catch {
      if (selection === imageSelection) status.textContent = 'Use Ctrl+V or ⌘V to paste the image here.';
    }
  });
}

async function hasCachedEncoderWeights() {
  if (encoder) return true;
  try {
    const cache = await globalThis.caches.open('transformers-cache');
    const url = `https://huggingface.co/${encoderModel}/resolve/main/onnx/model.onnx`;
    return (await cache.keys(url)).length > 0;
  } catch {
    return false;
  }
}

promptForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (button.disabled) return;
  const file = promptImage;
  const prompt = promptInput.value.trim();
  const fromImage = Boolean(file);
  if (!file && (imageOnly || !prompt)) {
    status.textContent = imageOnly ? 'Choose an example or upload an image.' :
      'Enter an object description or choose an image.';
    (imageOnly ? imageInput : promptInput).focus();
    return;
  }
  button.disabled = true;
  const manifest = await modelManifest;
  if (!manifest) return;
  const selection = imageSelection;
  if (manifest.projected && sourceImages.length > 12) {
    status.textContent = 'Choose at most 12 source images.';
    button.disabled = false;
    return;
  }
  let image, images, cameras;
  if (fromImage) {
    try {
      if (compactModel) {
        images = await Promise.all(sourceImages.map(source => readPromptImage(source, manifest.config.image_side)));
        if (!poseFree) cameras = Array.from($('#source-poses').children, row => Array.from(row.querySelectorAll('input'), input => Number(input.value)));
        image=images[0];
      } else image = await readPromptImage(file, manifest.config.image_side);
    } catch {
      status.textContent = 'Could not read that image. Choose a PNG, JPEG, or WebP.';
      button.disabled = false;
      imageInput.focus();
      return;
    }
  }
  if (manifest.projected) {
    if (selection !== imageSelection) {
      status.textContent = 'Input changed. Reconstruct again for the new images.';
      button.disabled = false;
      return;
    }
    status.textContent = poseFree ? 'Estimating cameras and reconstructing three volumes…' : 'Reconstructing eight aligned predictions and the Stage 19 baseline…';
    version.disabled = true;
    try {
      const {results, preferred} = poseFree
        ? await projectedViewer.reconstructAtlas(images)
        : {results: await projectedViewer.reconstruct(images, cameras), preferred: 0};
      if (selection !== imageSelection) {
        status.textContent = 'Input changed. Reconstruct again for the new images.';
        return;
      }
      comparison = results;
      $('#comparison').hidden = false;
      version.selectedIndex = preferred;
      showResult(results[preferred]);
    } catch (error) {
      status.textContent = error.message;
    } finally {
      version.disabled = button.disabled = false;
    }
    return;
  }
  const [encoderReady, experimentReady, auxiliaryReady] = await Promise.all([
    fromImage || encoderDownloadApproved || hasCachedEncoderWeights(),
    experimentDownloadApproved || hasCachedExperimentWeights(manifest),
    !manifest.novel_view || experimentDownloadApproved || hasCachedExperimentWeights(manifest.novel_view),
  ]);
  if (!encoderReady || !experimentReady || !auxiliaryReady) {
    const downloadMB = (encoderReady ? 0 : 90)
      + (experimentReady ? 0 : Math.round((manifest.weight_bytes ?? 30e6) / 1e6))
      + (auxiliaryReady ? 0 : Math.round(manifest.novel_view.weight_bytes / 1e6));
    $('#download-description').textContent = `This will download about ${downloadMB} MB of model weights.`;
    confirmation.returnValue = '';
    const approved = await new Promise(resolve => {
      confirmation.addEventListener('close', () => {
        resolve(confirmation.returnValue === 'download');
      }, { once: true });
      confirmation.showModal();
    });
    if (!approved) {
      button.disabled = false;
      button.focus();
      return;
    }
    experimentDownloadApproved ||= !experimentReady || !auxiliaryReady;
    encoderDownloadApproved ||= !encoderReady;
  }
  status.textContent = 'Preparing the model…';
  if (fromImage) {
    if (compactModel) worker.postMessage({image,images,cameras,manifest}, images.map(value=>value.buffer));
    else worker.postMessage({ image, manifest }, [image.buffer]);
  } else {
    generateFromText(prompt, manifest);
  }
});

async function readPromptImage(file, side) {
  const bitmap = await createImageBitmap(file);
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = side;
  const context = canvas.getContext('2d');
  try {
    // Match the training background for transparent pixels and letterboxing.
    context.fillStyle = '#11131a';
    context.fillRect(0, 0, side, side);
    const scale = side / Math.max(bitmap.width, bitmap.height);
    const width = bitmap.width * scale;
    const height = bitmap.height * scale;
    context.drawImage(bitmap, (side - width) / 2, (side - height) / 2, width, height);
  } finally {
    bitmap.close();
  }
  const { data } = context.getImageData(0, 0, side, side);
  const rgb = new Float32Array(side * side * 3);
  for (let y = 0; y < side; y++) {
    // Canvas pixels start at the top left and the model starts at the bottom left.
    for (let x = 0; x < side; x++) {
      const source = ((side - 1 - y) * side + x) * 4;
      const target = (y * side + x) * 3;
      for (let c = 0; c < 3; c++) rgb[target + c] = data[source + c] / 255;
    }
  }
  return rgb;
}

async function generateFromText(prompt, manifest) {
  try {
    if (!encoder) {
      status.textContent = 'Loading the MiniLM text encoder…';
      const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1');
      encoder = await pipeline('feature-extraction', encoderModel, { dtype: 'fp32' });
    }
    status.textContent = 'Encoding description…';
    const result = await encoder(prompt, { pooling: 'mean', normalize: false, truncation: true, max_length: 128 });
    worker.postMessage({ embedding: result.data, manifest });
  } catch (error) {
    status.textContent = 'Could not load or run the text encoder: ' + error.message;
    button.disabled = false;
  }
}
