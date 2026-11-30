import { createFullscreenTriangle, fullscreenVertex } from '../../../lib/shader-neural/dist/screen-triangle.js?v=1';
import { createProgram, frameRadius } from './mesh-rays.mjs?v=5';
import { DISTANCE_BAND } from './field.mjs?v=10';

const poolSize = 24;
const source = `#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2DArray positions, colors;
uniform vec3 rights[${poolSize}], ups[${poolSize}], forwards[${poolSize}];
uniform int captureCount, side;
uniform uint seed;
layout(location = 0) out vec4 inputPoint;
layout(location = 1) out vec4 targetValues;
uint state;
float randomValue() {
  state ^= state << 13u; state ^= state >> 17u; state ^= state << 5u;
  return float(state >> 8u) * (1.0 / 16777216.0);
}
float depthAt(ivec2 p, int view) {
  vec4 hit = texelFetch(positions, ivec3(p, view), 0);
  return hit.w > 0.5 ? dot(hit.xyz, forwards[view]) : 1e6;
}
float gapAt(vec3 point, int view) {
  float scale = float(side) / (2.0 * ${frameRadius});
  ivec2 p = ivec2(floor(vec2(dot(point, rights[view]), dot(point, ups[view])) * scale + float(side - 1) * 0.5));
  if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p + 1, ivec2(side)))) return -1e6;
  float depth = min(min(depthAt(p, view), depthAt(p + ivec2(1, 0), view)),
    min(depthAt(p + ivec2(0, 1), view), depthAt(p + 1, view)));
  return depth - dot(point, forwards[view]);
}
void main() {
  int row = int(gl_FragCoord.y);
  state = seed ^ (uint(row + 1) * 747796405u);
  if (state == 0u) state = 1u;
  vec3 point = vec3(0.0);
  float distance = 0.08;
  vec4 rgba = vec4(0.0);
  bool anchor = false;
  if (row % 16 == 15) {
    point = 2.0 * vec3(randomValue(), randomValue(), randomValue()) - 1.0;
    for (int view = 0; view < ${poolSize}; ++view) {
      if (view >= captureCount) break;
      if (gapAt(point, view) > 0.08) { anchor = true; break; }
    }
  }
  if (!anchor) {
    int view = min(int(randomValue() * float(captureCount)), captureCount - 1);
    ivec2 pixel = ivec2(0);
    vec4 hit = vec4(0.0);
    // Rejection sampling replaces the CPU hit list.
    for (int attempt = 0; attempt < 64; ++attempt) {
      pixel = min(ivec2(randomValue() * float(side), randomValue() * float(side)), ivec2(side - 1));
      hit = texelFetch(positions, ivec3(pixel, view), 0);
      if (hit.w > 0.5) break;
    }
    if (hit.w > 0.5) {
      int kind = row % 8;
      float offset = 0.0;
      if (kind >= 2 && kind <= 3) offset = -0.05 * randomValue();
      if (kind >= 4 && kind <= 6) offset = 0.05 * (0.15 + 0.85 * randomValue());
      if (kind == 7) offset = -(0.05 + randomValue() * 0.65);
      vec3 direction = forwards[view];
      for (int axis = 0; axis < 3; ++axis) {
        float toward = direction[axis] * sign(offset);
        if (toward == 0.0) continue;
        float limit = (sign(toward) - hit[axis]) / toward;
        offset = sign(offset) * min(abs(offset), limit);
      }
      point = hit.xyz + direction * offset;
      distance = min(${DISTANCE_BAND}, -offset);
      if (offset > 0.0) {
        bool seenFree = false;
        for (int other = 0; other < ${poolSize}; ++other) {
          if (other >= captureCount) break;
          if (other != view && gapAt(point, other) > 0.025) { seenFree = true; break; }
        }
        distance = seenFree ? offset : -0.65 * offset;
      }
      rgba = texelFetch(colors, ivec3(pixel, view), 0);
    } else {
      // loadMesh fits the van within [-0.825, 0.825]; this corner is known free space.
      point = vec3(0.95);
    }
  }
  inputPoint = vec4(point, 0.0);
  targetValues = int(gl_FragCoord.x) == 0 ? vec4(distance, rgba.rgb) : vec4(rgba.a, 0.0, 0.0, 0.0);
}`;

export function createGpuSamples(gl, mesh, batchSize, side = 72) {
  const program = createProgram(gl, fullscreenVertex, source);
  const { vao, dispose: disposeTriangle } = createFullscreenTriangle(gl);
  const framebuffer = gl.createFramebuffer();
  const textures = [];
  function texture(target, format, width, height, layers) {
    const handle = gl.createTexture();
    if (!handle) throw new Error('Could not allocate GPU supervision');
    textures.push(handle);
    gl.bindTexture(target, handle);
    if (layers) gl.texStorage3D(target, 1, format, width, height, layers);
    else gl.texStorage2D(target, 1, format, width, height);
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return handle;
  }
  gl.activeTexture(gl.TEXTURE0);
  const positions = texture(gl.TEXTURE_2D_ARRAY, gl.RGBA32F, side, side, poolSize);
  const colors = texture(gl.TEXTURE_2D_ARRAY, gl.RGBA8, side, side, poolSize);
  const inputs = { gl, shape: [batchSize, 3, 1], texture: texture(gl.TEXTURE_2D, gl.RGBA32F, 2, batchSize), width: 2, height: batchSize };
  const targets = { gl, shape: [batchSize, 5], texture: texture(gl.TEXTURE_2D, gl.RGBA32F, 2, batchSize), width: 2, height: batchSize };
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  for (const [i, view] of [inputs, targets].entries()) {
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, view.texture, 0);
  }
  gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('GPU supervision framebuffer is incomplete');
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  const names = ['positions', 'colors', 'rights', 'ups', 'forwards', 'captureCount', 'side', 'seed'];
  const uniforms = Object.fromEntries(names.map(name => [name, gl.getUniformLocation(program, name)]));
  const rights = new Float32Array(poolSize * 3), ups = rights.slice(), forwards = rights.slice();
  let count = 0, cursor = 0;
  return {
    capture(camera) {
      const capture = mesh.captureGpu(camera);
      if (capture.side !== side) throw new Error('GPU capture size mismatch');
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, capture.framebuffer);
      gl.activeTexture(gl.TEXTURE0);
      for (const [attachment, target] of [[gl.COLOR_ATTACHMENT0, colors], [gl.COLOR_ATTACHMENT1, positions]]) {
        gl.readBuffer(attachment);
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, target);
        gl.copyTexSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, cursor, 0, 0, side, side);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      rights.set(camera.right, cursor * 3);
      ups.set(camera.up, cursor * 3);
      forwards.set(camera.forward, cursor * 3);
      count = Math.min(poolSize, count + 1);
      cursor = (cursor + 1) % poolSize;
    },
    sample(seed) {
      if (!count) throw new Error('Capture mesh views before sampling');
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      gl.viewport(0, 0, 2, batchSize);
      for (const flag of [gl.DEPTH_TEST, gl.BLEND, gl.SCISSOR_TEST, gl.CULL_FACE, gl.RASTERIZER_DISCARD]) gl.disable(flag);
      gl.colorMask(true, true, true, true);
      gl.useProgram(program);
      gl.bindVertexArray(vao);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, positions);
      gl.uniform1i(uniforms.positions, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, colors);
      gl.uniform1i(uniforms.colors, 1);
      gl.uniform3fv(uniforms.rights, rights);
      gl.uniform3fv(uniforms.ups, ups);
      gl.uniform3fv(uniforms.forwards, forwards);
      gl.uniform1i(uniforms.captureCount, count);
      gl.uniform1i(uniforms.side, side);
      gl.uniform1ui(uniforms.seed, seed >>> 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return { inputs, targets };
    },
    dispose() {
      textures.forEach(handle => gl.deleteTexture(handle));
      gl.deleteFramebuffer(framebuffer);
      gl.deleteProgram(program);
      disposeTriangle();
    },
  };
}
