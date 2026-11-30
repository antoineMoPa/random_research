import { shapeEquals, type Graph, type Shape, type TensorBatch } from './graph.js';
import { batchSize } from './reference.js';

/** RGBA32F rows: texel x stores features 4*x through 4*x+3. Same-context only. */
export type GpuTensorView = {
  readonly gl: WebGL2RenderingContext;
  readonly texture: WebGLTexture;
  readonly width: number;
  readonly height: number;
  readonly shape: Shape;
};
export type GpuTensor = GpuTensorView & { read(): Float32Array; dispose(): void };
export type TensorInput = TensorBatch | GpuTensorView;

export function tensorBatchSize(graph: Graph, input: TensorInput, node: number, gl: WebGL2RenderingContext) {
  if (!('texture' in input)) return batchSize(graph, input, node);
  const [count, ...shape] = input.shape;
  const expected = graph.nodes[node];
  if (input.gl !== gl || !Number.isSafeInteger(count) || count < 1 || !shapeEquals(shape, expected.shape) ||
      !Number.isSafeInteger(input.width) || input.width < Math.ceil(expected.size / 4) ||
      !Number.isSafeInteger(input.height) || input.height < count) {
    throw new Error('GPU tensor must match the model shape, dimensions, and WebGL context');
  }
  return count;
}

/** Allocate an owned GPU result. Only read() transfers its contents to JavaScript. */
export function createGpuTensor(gl: WebGL2RenderingContext, shape: Shape, onDispose: (dispose: () => void) => void = () => {}) {
  if (shape.length < 2 || shape.some(size => !Number.isSafeInteger(size) || size < 1)) throw new Error('Invalid GPU tensor shape');
  const features = shape.slice(1).reduce((a, b) => a * b, 1);
  const width = Math.ceil(features / 4), height = shape[0];
  const maxSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
  if (!Number.isSafeInteger(features) || width > maxSize || height > maxSize || gl.isContextLost()) throw new Error('GPU tensor exceeds context capacity');
  if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('GPU tensors require EXT_color_buffer_float');
  const texture = gl.createTexture();
  const framebuffer = gl.createFramebuffer();
  if (!texture || !framebuffer) {
    gl.deleteTexture(texture);
    gl.deleteFramebuffer(framebuffer);
    throw new Error('Could not allocate GPU tensor');
  }
  let disposed = false;
  function alive() {
    if (disposed || gl.isContextLost()) throw new Error('GPU tensor is unavailable');
  }
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, width, height);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  const dispose = () => {
    if (disposed) return;
    disposed = true;
    gl.deleteFramebuffer(framebuffer);
    gl.deleteTexture(texture);
    onDispose(dispose);
  };
  return {
    gl, width, height, shape: [...shape],
    get texture() { alive(); return texture; },
    framebuffer,
    read() {
      alive();
      const previous = gl.getParameter(gl.READ_FRAMEBUFFER_BINDING) as WebGLFramebuffer | null;
      const packBuffer = gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING) as WebGLBuffer | null;
      const fields = [gl.PACK_ROW_LENGTH, gl.PACK_SKIP_ROWS, gl.PACK_SKIP_PIXELS, gl.PACK_ALIGNMENT];
      const saved = fields.map(field => gl.getParameter(field) as number);
      const pixels = new Float32Array(width * height * 4);
      try {
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        fields.forEach((field, i) => gl.pixelStorei(field, i === 3 ? 4 : 0));
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, framebuffer);
        gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
        gl.readBuffer(gl.COLOR_ATTACHMENT0);
        gl.readPixels(0, 0, width, height, gl.RGBA, gl.FLOAT, pixels);
      } finally {
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, previous);
        fields.forEach((field, i) => gl.pixelStorei(field, saved[i]));
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, packBuffer);
      }
      const data = new Float32Array(height * features);
      for (let row = 0; row < height; row++) data.set(pixels.subarray(row * width * 4, row * width * 4 + features), row * features);
      return data;
    },
    dispose,
  };
}

/** Upload a CPU batch once for repeated GPU inference, training, or metrics. Caller owns the result. */
export function uploadTensor(gl: WebGL2RenderingContext, input: TensorBatch): GpuTensor {
  const features = input.shape.slice(1).reduce((a, b) => a * b, 1);
  if (!(input.data instanceof Float32Array) || input.data.length !== input.shape[0] * features || !input.data.every(Number.isFinite)) throw new Error('Invalid CPU tensor');
  const tensor = createGpuTensor(gl, input.shape);
  const data = new Float32Array(tensor.width * tensor.height * 4);
  for (let row = 0; row < tensor.height; row++) data.set(input.data.subarray(row * features, (row + 1) * features), row * tensor.width * 4);
  const unpack = gl.getParameter(gl.PIXEL_UNPACK_BUFFER_BINDING) as WebGLBuffer | null;
  const fields = [gl.UNPACK_ROW_LENGTH, gl.UNPACK_SKIP_ROWS, gl.UNPACK_SKIP_PIXELS, gl.UNPACK_ALIGNMENT];
  const saved = fields.map(field => gl.getParameter(field) as number);
  try {
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    fields.forEach((field, i) => gl.pixelStorei(field, i === 3 ? 4 : 0));
    gl.bindTexture(gl.TEXTURE_2D, tensor.texture);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, tensor.width, tensor.height, gl.RGBA, gl.FLOAT, data);
  } finally {
    fields.forEach((field, i) => gl.pixelStorei(field, saved[i]));
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, unpack);
  }
  return tensor;
}
