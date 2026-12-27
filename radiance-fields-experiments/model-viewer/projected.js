// Local-only inference. The two fields share a camera so the comparison never resets the orbit.
const pixels = 64 * 64 * 3;
const fieldSize = 64 ** 3 * 4;
const codeSize = 26624;
const atlasSize = 12 * pixels;

export async function reconstruct(images, cameras) {
  if (!images.length || images.length > 12 || images.length !== cameras.length)
    throw Error('Choose 1 to 12 images and provide a pose for each.');
  const body = new Float32Array(images.length * (pixels + 2));
  images.forEach((rgb, i) => {
    body.set(cameras[i], i * (pixels + 2));
    body.set(rgb, i * (pixels + 2) + 2);
  });
  const response = await fetch('reconstruct', {
    method: 'POST', headers: {'Content-Type': 'application/octet-stream'}, body,
  });
  if (response.status === 429) throw Error('The local model is busy. Try again in a moment.');
  if (!response.ok) throw Error('Local inference failed (' + response.status + ').');
  const values = new Float32Array(await response.arrayBuffer());
  if (values.length !== codeSize + 2 * (fieldSize + atlasSize)) throw Error('Invalid viewer response.');
  const code = values.subarray(0, codeSize);
  return [0, 1].map(i => {
    const start = codeSize + i * fieldSize;
    const atlas = codeSize + 2 * fieldSize + i * atlasSize;
    return {code, fieldSide: 64, image: images[0], fromImage: true, projected: true,
      field: values.subarray(start, start + fieldSize), views: values.subarray(atlas, atlas + atlasSize)};
  });
}

export function samples(gallery, select, choose) {
  const options = [];
  for (const row of gallery) {
    for (const count of [3, 1]) {
      const label = row.name + ' · ' + row.group.replace('_',' ') + ' · ' + count + (count === 1 ? ' image' : ' images');
      select.add(new Option(label, String(options.length)));
      options.push(row.source.slice(0, count));
    }
  }
  if (!options.length) return;
  select.closest('#example-picker').hidden = false;
  select.onchange = () => {
    const index = select.value;
    if (!index) return;
    const files = options[index].map((src, i) => {
      const bytes = Uint8Array.from(atob(src), c => c.charCodeAt(0));
      return new File([bytes], ['Original.png','Front.png','Side.png'][i], {type:'image/png'});
    });
    choose(files, index);
  };
  select.value = String(Math.max(0, gallery.findIndex(row => row.name === 'jet')) * 2);
  select.onchange();
}

// A local Atlas request contains RGB bytes only. Field textures are little-endian FP16.
export async function reconstructAtlas(images) {
  const size = 256 * 256 * 3;
  if (!images.length || images.length > 12 || images.some(im => im.length !== size))
    throw Error('Choose 1 to 12 images of one object.');
  const body = new Uint8Array(images.length * size);
  images.forEach((im, i) => {
    for (let k = 0; k < size; k++) body[i * size + k] = Math.round(im[k] * 255);
  });
  const res = await fetch('reconstruct', {
    method: 'POST', headers: {'Content-Type': 'application/octet-stream', 'X-Atlas-Views': '3'}, body,
  });
  if (res.status === 429) throw Error('The local model is busy. Try again in a moment.');
  if (!res.ok) throw Error('Local inference failed (' + res.status + ').');
  const buffer = await res.arrayBuffer();
  const sides = [128, 64, 64];
  const length = 8 + 4 * codeSize + sides.reduce((n, s) => n + 8 * s ** 3 + 4 * atlasSize, 0);
  const previews = buffer.byteLength === length + 3 * size;
  if (!previews && buffer.byteLength !== length) throw Error('Invalid Atlas response. Reload the viewer.');
  const [preferred, count] = new Uint32Array(buffer, 0, 2);
  const code = new Float32Array(buffer, 8, codeSize);
  let offset = 8 + codeSize * 4;
  const results = sides.map((fieldSide, index) => {
    const field = new Uint16Array(buffer, offset, fieldSide ** 3 * 4);
    offset += field.byteLength;
    const views = new Float32Array(buffer, offset, atlasSize);
    offset += views.byteLength;
    const label = ['Atlas-128', 'Atlas-64', 'Stage 19'][index];
    return {code, fieldSide, field, views, label, count, projected:true, image:images[0], fromImage:true};
  });
  if (previews && count === 1) {
    results[0].generated = Float32Array.from(new Uint8Array(buffer, length), v => v / 255);
  }
  return {results, preferred};
}
