import { trackWebGLContext } from '../../../lib/webgl-context-log.mjs?v=3';
import { createFullscreenTriangle, fullscreenVertex } from '../../../lib/shader-neural/dist/fullscreen.js?v=1';
import { DISTANCE_BAND, REFERENCE_SLICE_SIDE } from './field.mjs?v=7';
import { background, createProgram, frameRadius, orbitCamera } from './mesh-rays.mjs?v=3';

const geometrySource = `
float distanceAt(vec3 point) {
  float inputs[3] = float[](point.x, point.y, point.z);
  float result[1];
  surfaceEvaluate(inputs, result);
  return result[0];
}

vec2 viewPoint() {
  return ((gl_FragCoord.xy - vec2(left, 0.0)) / viewport * 2.0 - 1.0) * ${frameRadius};
}

bool surfaceHit(out vec3 surface) {
  vec2 screen = viewPoint();
  vec3 origin = screen.x * right + screen.y * up - 3.0 * forward;
  vec3 safeDirection = mix(vec3(1e-6), forward, greaterThan(abs(forward), vec3(1e-6)));
  vec3 a = (-1.0 - origin) / safeDirection;
  vec3 b = (1.0 - origin) / safeDirection;
  vec3 near = min(a, b);
  vec3 far = max(a, b);
  float t = max(near.x, max(near.y, near.z));
  float end = min(far.x, min(far.y, far.z));
  if (t >= end) return false;

  float value = distanceAt(origin + t * forward);
  for (int i = 0; i < 192 && t < end; ++i) {
    // The ray targets only approximate distance. Cap the trace step before checking the sign.
    float next = min(t + clamp(abs(value), 0.018, 0.12), end);
    float nextValue = distanceAt(origin + next * forward);
    if (value > 0.0 && nextValue <= 0.0) {
      for (int j = 0; j < 5; ++j) {
        float middle = 0.5 * (t + next);
        float middleValue = distanceAt(origin + middle * forward);
        if (middleValue > 0.0) {
          t = middle;
          value = middleValue;
        } else {
          next = middle;
          nextValue = middleValue;
        }
      }
      surface = origin + mix(t, next, value / (value - nextValue)) * forward;
      return true;
    }
    t = next;
    value = nextValue;
  }
  return false;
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
uniform bool slice;
out vec4 pixel;
${evaluator.source}
${geometrySource}
${sliceColorGLSL}
void main() {
  pixel = vec4(${backgroundGLSL}, 1.0);
  if (slice) {
    vec2 screen = viewPoint();
    if (max(abs(screen.x), abs(screen.y)) > 1.0) return;
    float distance = distanceAt(vec3(screen, sliceDepth));
    pixel = sliceColor(distance);
    return;
  }

  vec3 q;
  if (!surfaceHit(q)) return;
  vec2 d = vec2(0.002, 0.0);
  vec3 gradient = vec3(distanceAt(q + d.xyy) - distanceAt(q - d.xyy),
    distanceAt(q + d.yxy) - distanceAt(q - d.yxy), distanceAt(q + d.yyx) - distanceAt(q - d.yyx));
  vec3 normal = length(gradient) > 1e-5 ? normalize(gradient) : -forward;
  float light = 0.36 + 0.50 * max(0.0, dot(normal, normalize(vec3(-0.4, 0.8, 0.6))))
    + 0.14 * max(0.0, -dot(normal, forward));
  pixel = vec4(vec3(0.66, 0.88, 0.79) * light, 1.0);
}`;

export function createAppearancePass(model, evaluator) {
  return model.compileRayPass({
    evaluator,
    uniforms: { viewport: 'vec2', left: 'float', right: 'vec3', up: 'vec3', forward: 'vec3' },
    inputGLSL: geometrySource + `
      bool modelInput(out float ray[6]) {
        vec3 point;
        if (!surfaceHit(point)) return false;
        ray[0] = point.x;
        ray[1] = point.y;
        ray[2] = point.z;
        ray[3] = forward.x;
        ray[4] = forward.y;
        ray[5] = forward.z;
        return true;
      }
    `,
  });
}

export function createFieldPreview(canvas) {
  const gl = trackWebGLContext(canvas.getContext('webgl2', { alpha: false, antialias: true, preserveDrawingBuffer: true }),
    'Neural SDF training and preview');
  if (!gl) throw new Error('WebGL 2 is required to display the distance fields.');
  const { vao } = createFullscreenTriangle(gl);
  function fieldProgram(evaluator) {
    const program = createProgram(gl, fullscreenVertex, fragmentSource(evaluator));
    const uniforms = Object.fromEntries(['viewport', 'left', 'right', 'up', 'forward', 'sliceDepth', 'slice']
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

  function drawField(camera, viewport, left, slice, depth, texture) {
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
    gl.uniform1i(uniforms.slice, slice);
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
    draw(yaw, pitch, mode, depth, mesh, weights, appearance) {
      const camera = orbitCamera(yaw, pitch);
      const width = canvas.width / 2;
      const height = canvas.height;
      const viewport = [width, height];
      const slice = mode === 'slice';
      if (slice) drawReference(viewport);
      else mesh.draw(camera, width, height, mode === 'color');

      if (!weights || mode === 'color') {
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(width, 0, width, height);
        gl.clearColor(...background, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.disable(gl.SCISSOR_TEST);
      }
      if (!weights) return;
      if (mode === 'color') {
        appearance.draw({ ...camera, viewport, left: width },
          { viewport: [width, 0, width, height], evaluatorWeights: weights, blend: true });
      } else {
        drawField(camera, viewport, width, slice, depth, weights);
      }
    },
  };
}
