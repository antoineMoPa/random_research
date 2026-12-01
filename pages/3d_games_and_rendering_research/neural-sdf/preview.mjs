import { trackWebGLContext } from '../../../lib/webgl-context-log.mjs?v=3';
import { createFullscreenTriangle, fullscreenVertex } from '../../../lib/shader-neural/dist/screen-triangle.js?v=1';
import { DISTANCE_BAND, REFERENCE_SLICE_SIDE } from './field.mjs?v=10';
import { background, createProgram, frameRadius, orbitCamera } from './mesh-rays.mjs?v=5';

const backgroundGLSL = 'vec3(' + background.join(', ') + ')';
const sliceColorGLSL = `
vec4 sliceColor(float distance) {
    vec3 color = distance < 0.0 ? vec3(0.27, 0.63, 0.98) : vec3(0.99, 0.53, 0.29);
    return vec4(mix(vec3(0.97), color, clamp(abs(distance) / ${DISTANCE_BAND}, 0.0, 1.0)), 1.0);
}`;
const fragmentSource = `#version 300 es
precision highp float;
precision highp int;
uniform vec2 viewport;
uniform float left;
uniform vec3 right, up, forward;
uniform float sliceDepth;
uniform bool slice, colored;
uniform int raySteps;
out vec4 pixel;
uniform highp sampler3D fieldVolume, appearanceVolume;
vec2 viewPoint() {
  return ((gl_FragCoord.xy - vec2(left, 0.0)) / viewport * 2.0 - 1.0) * ${frameRadius};
}
float densityAt(float distance) {
  const float beta = 0.02;
  float occupancy = distance >= 0.0 ? 0.5 * exp(-distance / beta) : 1.0 - 0.5 * exp(distance / beta);
  return occupancy / beta;
}
${sliceColorGLSL}
void main() {
  pixel = vec4(${backgroundGLSL}, 1.0);
  if (slice) {
    vec2 screen = viewPoint();
    if (max(abs(screen.x), abs(screen.y)) > 1.0) return;
    float distance = texture(fieldVolume, vec3(screen, sliceDepth) * 0.5 + 0.5).r;
    pixel = sliceColor(distance);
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

  float stepLength = (end - entry) / float(raySteps);
  float transmittance = 1.0;
  vec3 accumulated = vec3(0.0);
  for (int i = 0; i < 128; ++i) {
    if (i >= raySteps) break;
    float t = entry + (float(i) + 0.5) * stepLength;
    if (t >= end || transmittance < 0.01) break;
    vec3 uv = (origin + t * forward) * 0.5 + 0.5;
    float distance = texture(fieldVolume, uv).r;
    vec4 appearance = texture(appearanceVolume, uv);
    float density = densityAt(distance) * appearance.a;
    float alpha = 1.0 - exp(-density * stepLength);
    vec3 color = colored ? appearance.rgb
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
  const { vao, dispose: disposeTriangle } = createFullscreenTriangle(gl);
  const program = createProgram(gl, fullscreenVertex, fragmentSource);
  const uniforms = Object.fromEntries(['viewport', 'left', 'right', 'up', 'forward', 'sliceDepth', 'slice', 'colored', 'raySteps', 'fieldVolume', 'appearanceVolume']
    .map(name => [name, gl.getUniformLocation(program, name)]));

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

  function drawField(camera, viewport, left, mode, depth, volume) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.useProgram(program);
    gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, volume.field.texture);
    gl.uniform1i(uniforms.fieldVolume, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_3D, volume.appearance.texture);
    gl.uniform1i(uniforms.appearanceVolume, 1);
    gl.uniform3fv(uniforms.right, camera.right);
    gl.uniform3fv(uniforms.up, camera.up);
    gl.uniform3fv(uniforms.forward, camera.forward);
    gl.uniform1i(uniforms.slice, mode === 'slice');
    gl.uniform1i(uniforms.colored, mode === 'color');
    gl.uniform1i(uniforms.raySteps, volume.field.side);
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
    draw(yaw, pitch, mode, depth, mesh, volume) {
      const camera = orbitCamera(yaw, pitch);
      const width = canvas.width / 2;
      const height = canvas.height;
      const viewport = [width, height];
      const slice = mode === 'slice';
      if (slice) drawReference(viewport);
      else mesh.draw(camera, width, height, mode === 'color');

      if (!volume) {
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(width, 0, width, height);
        gl.clearColor(...background, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.disable(gl.SCISSOR_TEST);
      }
      if (!volume) return;
      drawField(camera, viewport, width, mode, depth, volume);
    },
    dispose() {
      gl.deleteProgram(program);
      gl.deleteProgram(referenceProgram);
      gl.deleteTexture(reference);
      disposeTriangle();
    },
  };
}
