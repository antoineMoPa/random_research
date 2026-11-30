export const frameRadius = 1.08;
export const background = [0.068, 0.073, 0.101];

export function orbitCamera(yaw, pitch) {
  const angle = yaw * Math.PI / 180;
  const tilt = pitch * Math.PI / 180;
  const a = Math.sin(angle), b = Math.cos(angle), c = Math.sin(tilt), d = Math.cos(tilt);
  return { right: [b, 0, -a], up: [-a * c, d, -b * c], forward: [-a * d, -c, -b * d] };
}

export function meshCamera(index, count) {
  return orbitCamera((index * 137.50776405 + 16) % 360, Math.asin(1 - 2 * (index + 0.5) / count) * 180 / Math.PI);
}

export function createProgram(gl, vertex, fragment) {
  const program = gl.createProgram();
  if (!program) throw new Error('Could not allocate a preview program.');
  try {
    for (const [kind, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(kind);
      if (!shader) throw new Error('Could not allocate a preview shader.');
      try {
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
        gl.attachShader(program, shader);
      } finally {
        gl.deleteShader(shader);
      }
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  } catch (error) {
    gl.deleteProgram(program);
    throw error;
  }
  return program;
}

const vertex = `#version 300 es
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec4 material;
uniform vec3 right, up, forward;
out vec3 worldPosition, worldNormal;
out vec4 baseColor;
void main() {
  worldPosition = position;
  worldNormal = normal;
  baseColor = material;
  gl_Position = vec4(dot(position, right) / ${frameRadius}, dot(position, up) / ${frameRadius},
    dot(position, forward) * 0.5, 1.0);
}`;

const fragment = `#version 300 es
precision highp float;
in vec3 worldPosition, worldNormal;
in vec4 baseColor;
uniform vec3 forward;
uniform bool capture, colored;
layout(location = 0) out vec4 rgba;
layout(location = 1) out vec4 hit;
void main() {
  const vec3 background = vec3(${background.join(', ')});
  vec3 N = normalize(worldNormal);
  vec3 V = -forward;
  if (dot(N, V) < 0.0) N = -N;
  vec3 L = normalize(vec3(-0.4, 0.8, 0.6));
  float diffuse = 0.42 + 0.58 * max(0.0, dot(N, L));
  float specular = 0.18 * pow(max(0.0, dot(N, normalize(L + V + vec3(0.0001)))), 18.0);
  vec3 color = clamp((colored ? baseColor.rgb : vec3(0.66, 0.88, 0.79)) * diffuse + specular, 0.0, 1.0);
  float alpha = colored ? baseColor.a : 1.0;
  rgba = capture ? vec4(color, alpha) : vec4(mix(background, color, alpha), 1.0);
  hit = vec4(worldPosition, 1.0);
}`;

export function createMeshRays(gl, { triangles, normals, triangleColors }, captureSide = 72) {
  if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('Mesh ray capture requires EXT_color_buffer_float.');
  const program = createProgram(gl, vertex, fragment);
  const uniforms = Object.fromEntries(['right', 'up', 'forward', 'capture', 'colored'].map(name =>
    [name, gl.getUniformLocation(program, name)]));
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const buffers = [];
  const vertexCount = triangles.length / 3;
  const colors = new Uint8Array(vertexCount * 4);
  for (let i = 0; i < vertexCount; i++) {
    const material = Math.floor(i / 3) * 4;
    for (let channel = 0; channel < 4; channel++) colors[i * 4 + channel] = triangleColors[material + channel];
  }
  for (const [index, data] of [triangles, normals, colors].entries()) {
    const size = index === 2 ? 4 : 3;
    const normalized = index === 2;
    const buffer = gl.createBuffer();
    buffers.push(buffer);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(index);
    gl.vertexAttribPointer(index, size, normalized ? gl.UNSIGNED_BYTE : gl.FLOAT, normalized, 0, 0);
  }

  const framebuffer = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.activeTexture(gl.TEXTURE0);
  const captures = [];
  for (const [index, format] of [gl.RGBA8, gl.RGBA32F].entries()) {
    const texture = gl.createTexture();
    captures.push(texture);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, format, captureSide, captureSide);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + index, gl.TEXTURE_2D, texture, 0);
  }
  const depth = gl.createRenderbuffer();
  gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
  gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, captureSide, captureSide);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
  gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
    throw new Error('The WebGL mesh ray framebuffer is incomplete.');
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);

  function render({ right, up, forward }, viewport, capture, colored) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, capture ? framebuffer : null);
    gl.viewport(...viewport);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(...viewport);
    gl.colorMask(true, true, true, true);
    gl.clearColor(...(capture ? [0, 0, 0, 0] : [...background, 1]));
    gl.clearDepth(1);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.SCISSOR_TEST);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.useProgram(program);
    gl.bindVertexArray(vao);
    gl.uniform3fv(uniforms.right, right);
    gl.uniform3fv(uniforms.up, up);
    gl.uniform3fv(uniforms.forward, forward);
    gl.uniform1i(uniforms.capture, capture);
    gl.uniform1i(uniforms.colored, colored);
    gl.drawArrays(gl.TRIANGLES, 0, vertexCount);
    gl.disable(gl.DEPTH_TEST);
  }

  return {
    draw(camera, width, height, colored) {
      render(camera, [0, 0, width, height], false, colored);
    },
    captureGpu(camera) {
      render(camera, [0, 0, captureSide, captureSide], true, true);
      // Borrowed attachments, overwritten by the next capture. Copy on GPU to retain a view.
      return { framebuffer, side: captureSide, colors: captures[0], positions: captures[1] };
    },
    dispose() {
      buffers.forEach(buffer => gl.deleteBuffer(buffer));
      captures.forEach(texture => gl.deleteTexture(texture));
      gl.deleteRenderbuffer(depth);
      gl.deleteFramebuffer(framebuffer);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(program);
    },
    capture(camera) {
      render(camera, [0, 0, captureSide, captureSide], true, true);
      const rgba = new Uint8Array(captureSide ** 2 * 4);
      const positions = new Float32Array(rgba.length);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.readPixels(0, 0, captureSide, captureSide, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
      gl.readBuffer(gl.COLOR_ATTACHMENT1);
      gl.readPixels(0, 0, captureSide, captureSide, gl.RGBA, gl.FLOAT, positions);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      const hits = [];
      const depths = new Float32Array(captureSide ** 2);
      depths.fill(Infinity);
      const [dx, dy, dz] = camera.forward;
      for (let i = 0; i < positions.length; i += 4) {
        if (positions[i + 3] !== 1) continue;
        hits.push(i);
        depths[i / 4] = positions[i] * dx + positions[i + 1] * dy + positions[i + 2] * dz;
      }
      return { side: captureSide, positions, rgba, hits, depths, direction: camera.forward, right: camera.right, up: camera.up };
    },
  };
}
