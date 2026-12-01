export class WebGLPixelReadError extends Error {}

export function checkReadback(gl) {
  const error = gl.getError();
  if (error !== gl.NO_ERROR) throw new WebGLPixelReadError('WebGL pixel read failed (0x' + error.toString(16) + ').');
}

export function createRgbaReadback(gl, maxSide) {
  const buffer = gl.createBuffer();
  if (!buffer) throw new Error('Could not allocate the WebGL pixel buffer.');
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buffer);
  gl.bufferData(gl.PIXEL_PACK_BUFFER, maxSide * maxSide * 4, gl.STREAM_READ);
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);

  return {
    queue(side) {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buffer);
      gl.readPixels(0, 0, side, side, gl.RGBA, gl.UNSIGNED_BYTE, 0);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      checkReadback(gl);
    },
    read(side) {
      if (gl.isContextLost()) throw new Error('The WebGL context was lost.');
      const pixels = new Uint8Array(side * side * 4);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buffer);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, pixels);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      checkReadback(gl);
      return pixels;
    },
    dispose() { gl.deleteBuffer(buffer); },
  };
}

export function displayRgba(context, pixels, side, premultiplied = false) {
  const image = context.createImageData(side, side);
  const rowWidth = side * 4;
  for (let y = 0; y < side; y++) {
    const row = (side - y - 1) * rowWidth;
    image.data.set(pixels.subarray(row, row + rowWidth), y * rowWidth);
  }
  if (premultiplied) {
    for (let i = 0; i < pixels.length; i += 4) {
      const alpha = image.data[i + 3];
      if (alpha === 0 || alpha === 255) continue;
      for (let channel = 0; channel < 3; channel++) image.data[i + channel] *= 255 / alpha;
    }
  }
  const { canvas } = context;
  if (canvas.width !== side) canvas.width = canvas.height = side;
  context.putImageData(image, 0, 0);
}
