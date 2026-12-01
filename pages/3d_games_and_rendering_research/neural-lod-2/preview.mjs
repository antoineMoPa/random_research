import { FRAME_RADIUS, orbitView, rayGrid } from './rays.mjs?v=10';
import { trackWebGLContext } from './webgl-context-log.mjs';

export function createPreview(canvas, renderer) {
  const context = canvas.getContext('2d');
  const reference = document.createElement('canvas');
  const referenceContext = reference.getContext('2d', { willReadFrequently: true });
  const neural = document.createElement('canvas');
  const gl = trackWebGLContext(neural.getContext('webgl2', { alpha: true, premultipliedAlpha: false }), 'Neural LOD 2 training and inference');
  if (!gl) throw new Error('WebGL 2 is required for Neural LOD 2.');
  let pass, activeModel;

  function draw(model, learned, view, side, useMesh = false) {
    const camera = orbitView(view.yaw, view.pitch);
    reference.width = reference.height = side;
    renderer.draw(referenceContext, side, camera.direction);
    if (learned && !useMesh) {
      if (neural.width !== side || neural.height !== side) neural.width = neural.height = side;
      if (model !== activeModel) {
        pass = model.compileRayPass({
          uniforms: { gridSize: 'float', rayDirection: 'vec3' },
          inputGLSL: `bool modelInput(out float ray[5]) {
            vec2 offset = (gl_FragCoord.xy * (2.0 / gridSize) - 1.0) * ${FRAME_RADIUS};
            if (dot(offset, offset) > 1.0) return false;
            ray[0] = offset.x; ray[1] = offset.y;
            ray[2] = rayDirection.x; ray[3] = rayDirection.y; ray[4] = rayDirection.z;
            return true;
          }`,
        });
        activeModel = model;
      }
      pass.draw({ gridSize: side, rayDirection: camera.direction }, { viewport: [0, 0, side, side] });
    }
    const half = canvas.width / 2;
    const footprint = view.size / 512;
    const width = half * footprint;
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(reference, (half - width) / 2, (canvas.height - width) / 2, width, width);
    if (learned || useMesh) context.drawImage(useMesh ? reference : neural,
      half + (half - width) / 2, (canvas.height - width) / 2, width, width);
    // Current-view metrics describe the actual neural image, independently of the LOD switch.
    if (!learned || useMesh) return {};
    const copy = document.createElement('canvas');
    copy.width = copy.height = side;
    const copyContext = copy.getContext('2d');
    copyContext.drawImage(neural, 0, 0);
    const expected = referenceContext.getImageData(0, 0, side, side).data;
    const actual = copyContext.getImageData(0, 0, side, side).data;
    let overlap = 0, union = 0, squared = 0;
    const pixels = rayGrid(side).pixels;
    for (const index of pixels) {
      const e = expected[index * 4 + 3] / 255, a = actual[index * 4 + 3] / 255;
      union += e >= .5 || a >= .5;
      overlap += e >= .5 && a >= .5;
      squared += (e - a) ** 2;
      for (let c = 0; c < 3; c++) squared += ((expected[index * 4 + c] * e - actual[index * 4 + c] * a) / 255) ** 2;
    }
    const mse = squared / (pixels.length * 4);
    return { iou: union ? overlap / union : 1, psnr: mse ? -10 * Math.log10(mse) : Infinity };
  }

  return { gl, canvas: neural, draw, invalidate() { pass = activeModel = undefined; } };
}
