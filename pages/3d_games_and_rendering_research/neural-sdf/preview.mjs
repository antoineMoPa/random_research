import { trackWebGLContext } from '../../../lib/webgl-context-log.mjs?v=3';
import { createFullscreenTriangle, fullscreenVertex } from '../../../lib/shader-neural/dist/fullscreen.js?v=1';
import { DISTANCE_BAND, REFERENCE_SIDE } from './field.mjs?v=5';
import { background, createProgram, frameRadius, orbitCamera } from './mesh-rays.mjs?v=2';

function geometrySource(refine) {
  return `
float distanceAt(vec3 point) {
  return texture(field, point * 0.5 + 0.5).r;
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
  float start = max(near.x, max(near.y, near.z));
  float end = min(far.x, min(far.y, far.z));
  if (start > end) return false;

  float stepSize = 0.5 * cellSize;
  float previous = start;
  float last = distanceAt(origin + forward * previous);
  // The 128³ grid takes at most 444 half-cell steps across the cube diagonal.
  for (int i = 1; i <= 444; ++i) {
    float t = min(start + float(i) * stepSize, end);
    float distance = distanceAt(origin + forward * t);
    if (last > 0.0 && distance <= 0.0) {
      float hit = mix(previous, t, last / (last - distance));
      surface = origin + forward * hit;
      ${refine ? `
      // Use the guide's directional derivative for one bounded Newton step on the network.
      float slope = (distance - last) / (t - previous);
      if (abs(slope) > 0.05) {
        float inputs[3] = float[](surface.x, surface.y, surface.z);
        float result[1];
        surfaceEvaluate(inputs, result);
        hit = clamp(hit - result[0] / slope, max(start, previous - stepSize), min(end, t + stepSize));
        surface = origin + forward * hit;
      }
      ` : ''}
      return true;
    }
    if (t == end) break;
    last = distance;
    previous = t;
  }
  return false;
}`;
}

const backgroundGLSL = 'vec3(' + background.join(', ') + ')';
const fragmentSource = evaluator => `#version 300 es
precision highp float;
precision highp int;
uniform highp sampler3D field;
uniform vec2 viewport;
uniform float left;
uniform vec3 right, up, forward;
uniform float cellSize, sliceDepth;
uniform bool slice, available;
out vec4 pixel;
${evaluator?.source ?? ''}
${geometrySource(Boolean(evaluator))}
void main() {
  pixel = vec4(${backgroundGLSL}, 1.0);
  if (!available) return;
  if (slice) {
    vec2 screen = viewPoint();
    if (max(abs(screen.x), abs(screen.y)) > 1.0) return;
    float distance = distanceAt(vec3(screen, sliceDepth));
    vec3 color = distance < 0.0 ? vec3(0.27, 0.63, 0.98) : vec3(0.99, 0.53, 0.29);
    pixel = vec4(mix(vec3(0.97), color, clamp(abs(distance) / ${DISTANCE_BAND}, 0.0, 1.0)), 1.0);
    return;
  }

  vec3 q;
  if (!surfaceHit(q)) return;
  vec2 d = vec2(cellSize * 0.5, 0.0);
  vec3 gradient = vec3(distanceAt(q + d.xyy) - distanceAt(q - d.xyy),
    distanceAt(q + d.yxy) - distanceAt(q - d.yxy), distanceAt(q + d.yyx) - distanceAt(q - d.yyx));
  vec3 normal = length(gradient) > 1e-5 ? normalize(gradient) : -forward;
  float light = 0.36 + 0.50 * max(0.0, dot(normal, normalize(vec3(-0.4, 0.8, 0.6))))
    + 0.14 * max(0.0, -dot(normal, forward));
  pixel = vec4(vec3(0.66, 0.88, 0.79) * light, 1.0);
}`;

export function createAppearancePass(model, evaluator) {
  return model.compileRayPass({
    volumeSampler: 'field',
    evaluator,
    uniforms: { viewport: 'vec2', left: 'float', right: 'vec3', up: 'vec3', forward: 'vec3', cellSize: 'float' },
    inputGLSL: geometrySource(true) + `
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
    const uniforms = Object.fromEntries(['viewport', 'left', 'right', 'up', 'forward', 'cellSize', 'sliceDepth', 'slice', 'available']
      .map(name => [name, gl.getUniformLocation(program, name)]));
    const weights = evaluator ? gl.getUniformLocation(program, evaluator.weightsUniform) : null;
    return { program, uniforms, weights };
  }
  const guideProgram = fieldProgram();
  let learnedProgram;

  const reference = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_3D, reference);
  gl.texStorage3D(gl.TEXTURE_3D, 1, gl.R16F, REFERENCE_SIDE, REFERENCE_SIDE, REFERENCE_SIDE);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  for (const parameter of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) {
    gl.texParameteri(gl.TEXTURE_3D, parameter, gl.CLAMP_TO_EDGE);
  }
  let referenceReady = false;
  let learned;

  function drawField(camera, viewport, left, slice, depth, volume) {
    const { program, uniforms, weights } = !slice && volume?.weights ? learnedProgram : guideProgram;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.useProgram(program);
    gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, volume?.texture ?? reference);
    if (weights) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, volume.weights);
      gl.uniform1i(weights, 1);
    }
    gl.uniform3fv(uniforms.right, camera.right);
    gl.uniform3fv(uniforms.up, camera.up);
    gl.uniform3fv(uniforms.forward, camera.forward);
    gl.uniform1i(uniforms.slice, slice);
    gl.uniform1f(uniforms.sliceDepth, depth);
    gl.uniform2fv(uniforms.viewport, viewport);
    gl.uniform1i(uniforms.available, Boolean(volume));
    gl.uniform1f(uniforms.cellSize, 2 / (volume?.side ?? REFERENCE_SIDE));
    gl.uniform1f(uniforms.left, left);
    gl.viewport(left, 0, ...viewport);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  return {
    gl,
    setReference(data) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_3D, reference);
      gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, REFERENCE_SIDE, REFERENCE_SIDE, REFERENCE_SIDE,
        gl.RED, gl.FLOAT, data);
      referenceReady = true;
    },
    setEvaluator(evaluator) {
      if (learnedProgram) gl.deleteProgram(learnedProgram.program);
      learnedProgram = fieldProgram(evaluator);
    },
    setLearned(volume) { learned = volume; },
    reset() { learned = undefined; },
    draw(yaw, pitch, mode, depth, mesh, appearance) {
      const camera = orbitCamera(yaw, pitch);
      const width = canvas.width / 2;
      const height = canvas.height;
      const viewport = [width, height];
      const slice = mode === 'slice';
      if (mesh && !slice) mesh.draw(camera, width, height, mode === 'color');
      else drawField(camera, viewport, 0, slice, depth, referenceReady && { texture: reference, side: REFERENCE_SIDE });

      const color = mode === 'color' && appearance && learned;
      drawField(camera, viewport, width, slice, depth, color ? undefined : learned);
      if (color) {
        appearance.draw({ ...camera, viewport, left: width, cellSize: 2 / learned.side },
          { viewport: [width, 0, width, height], volume: learned.texture, evaluatorWeights: learned.weights, blend: true });
      }
    },
  };
}
