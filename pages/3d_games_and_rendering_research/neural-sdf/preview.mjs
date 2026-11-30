import { trackWebGLContext } from '../../../lib/webgl-context-log.mjs?v=3';
import { createFullscreenTriangle, fullscreenVertex } from '../../../lib/shader-neural/dist/fullscreen.js?v=1';
import { DISTANCE_BAND, REFERENCE_SLICE_SIDE } from './field.mjs?v=9';
import { background, createProgram, frameRadius, orbitCamera } from './mesh-rays.mjs?v=4';

const geometrySource = `
void fieldAt(vec3 point, out float result[5]) {
  float inputs[3] = float[](point.x, point.y, point.z);
  surfaceEvaluate(inputs, result);
}

vec2 viewPoint() {
  return ((gl_FragCoord.xy - vec2(left, 0.0)) / viewport * 2.0 - 1.0) * ${frameRadius};
}

// VolSDF: a Laplace CDF of negative distance, scaled to volume density.
float densityAt(float distance) {
  const float beta = 0.02;
  float occupancy = distance >= 0.0
    ? 0.5 * exp(-distance / beta)
    : 1.0 - 0.5 * exp(distance / beta);
  return occupancy / beta;
}`;

const backgroundGLSL = 'vec3(' + background.join(', ') + ')';
const sliceColorGLSL = `
vec4 sliceColor(float distance) {
    vec3 color = distance < 0.0 ? vec3(0.27, 0.63, 0.98) : vec3(0.99, 0.53, 0.29);
    return vec4(mix(vec3(0.97), color, clamp(abs(distance) / ${DISTANCE_BAND}, 0.0, 1.0)), 1.0);
}`;
const fragmentSource = evaluator => `#version 300 es
precision highp float;
precision highp int;
uniform vec2 viewport;
uniform float left;
uniform vec3 right, up, forward;
uniform float sliceDepth;
uniform bool slice, colored;
out vec4 pixel;
${evaluator.source}
${geometrySource}
${sliceColorGLSL}
void main() {
  pixel = vec4(${backgroundGLSL}, 1.0);
  if (slice) {
    vec2 screen = viewPoint();
    if (max(abs(screen.x), abs(screen.y)) > 1.0) return;
    float result[5];
    fieldAt(vec3(screen, sliceDepth), result);
    pixel = sliceColor(result[0]);
    return;
  }

  vec2 screen = viewPoint();
  vec3 origin = screen.x * right + screen.y * up - 3.0 * forward;
  vec3 safeDirection = mix(vec3(1e-6), forward, greaterThan(abs(forward), vec3(1e-6)));
  vec3 a = (-1.0 - origin) / safeDirection;
  vec3 b = (1.0 - origin) / safeDirection;
  vec3 near = min(a, b);
  vec3 far = max(a, b);
  float entry = max(near.x, max(near.y, near.z));
  float end = min(far.x, min(far.y, far.z));
  if (entry >= end) return;

  float stepLength = (end - entry) / 32.0;
  float transmittance = 1.0;
  vec3 accumulated = vec3(0.0);
  for (int i = 0; i < 32; ++i) {
    float t = entry + (float(i) + 0.5) * stepLength;
    if (t >= end || transmittance < 0.01) break;
    float result[5];
    fieldAt(origin + t * forward, result);
    float materialAlpha = clamp(result[4], 0.0, 1.0);
    float density = densityAt(result[0]) * materialAlpha;
    float alpha = 1.0 - exp(-density * stepLength);
    vec3 color = colored ? clamp(vec3(result[1], result[2], result[3]), 0.0, 1.0)
      : vec3(0.66, 0.88, 0.79);
    accumulated += transmittance * alpha * color;
    transmittance *= 1.0 - alpha;
  }
  pixel = vec4(accumulated + transmittance * ${backgroundGLSL}, 1.0);
}`;

export function createFieldPreview(canvas) {
  const gl = trackWebGLContext(canvas.getContext('webgl2', { alpha: false, antialias: true, preserveDrawingBuffer: true }),
    'Neural SDF training and preview');
  if (!gl) throw new Error('WebGL 2 is required to display the distance fields.');
  const { vao } = createFullscreenTriangle(gl);
  function fieldProgram(evaluator) {
    const program = createProgram(gl, fullscreenVertex, fragmentSource(evaluator));
    const uniforms = Object.fromEntries(['viewport', 'left', 'right', 'up', 'forward', 'sliceDepth', 'slice', 'colored']
      .map(name => [name, gl.getUniformLocation(program, name)]));
    const weights = gl.getUniformLocation(program, evaluator.weightsUniform);
    return { program, uniforms, weights };
  }
  let learnedProgram;

  const referenceProgram = createProgram(gl, fullscreenVertex, `#version 300 es
precision highp float;
uniform sampler2D reference;
uniform vec2 viewport;
out vec4 pixel;
${sliceColorGLSL}
void main() {
  vec2 point = (gl_FragCoord.xy / viewport * 2.0 - 1.0) * ${frameRadius};
  pixel = max(abs(point.x), abs(point.y)) <= 1.0
    ? sliceColor(texture(reference, point * 0.5 + 0.5).r)
    : vec4(${backgroundGLSL}, 1.0);
}`);
  const referenceViewport = gl.getUniformLocation(referenceProgram, 'viewport');
  const reference = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, reference);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R16F, REFERENCE_SLICE_SIDE, REFERENCE_SLICE_SIDE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  for (const parameter of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) {
    gl.texParameteri(gl.TEXTURE_2D, parameter, gl.CLAMP_TO_EDGE);
  }

  function drawReference(viewport) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.useProgram(referenceProgram);
    gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, reference);
    gl.uniform2fv(referenceViewport, viewport);
    gl.viewport(0, 0, ...viewport);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function drawField(camera, viewport, left, mode, depth, texture) {
    const { program, uniforms, weights } = learnedProgram;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.useProgram(program);
    gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.uniform1i(weights, 0);
    gl.uniform3fv(uniforms.right, camera.right);
    gl.uniform3fv(uniforms.up, camera.up);
    gl.uniform3fv(uniforms.forward, camera.forward);
    gl.uniform1i(uniforms.slice, mode === 'slice');
    gl.uniform1i(uniforms.colored, mode === 'color');
    gl.uniform1f(uniforms.sliceDepth, depth);
    gl.uniform2fv(uniforms.viewport, viewport);
    gl.uniform1f(uniforms.left, left);
    gl.viewport(left, 0, ...viewport);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  return {
    gl,
    setReferenceSlice(data) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, reference);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, REFERENCE_SLICE_SIDE, REFERENCE_SLICE_SIDE, gl.RED, gl.FLOAT, data);
    },
    setEvaluator(evaluator) {
      if (learnedProgram) gl.deleteProgram(learnedProgram.program);
      learnedProgram = fieldProgram(evaluator);
    },
    draw(yaw, pitch, mode, depth, mesh, weights) {
      const camera = orbitCamera(yaw, pitch);
      const width = canvas.width / 2;
      const height = canvas.height;
      const viewport = [width, height];
      const slice = mode === 'slice';
      if (slice) drawReference(viewport);
      else mesh.draw(camera, width, height, mode === 'color');

      if (!weights) {
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(width, 0, width, height);
        gl.clearColor(...background, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.disable(gl.SCISSOR_TEST);
      }
      if (!weights) return;
      drawField(camera, viewport, width, mode, depth, weights);
    },
  };
}
