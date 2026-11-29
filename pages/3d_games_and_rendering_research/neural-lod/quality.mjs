import { rayGrid } from './rays.mjs?v=10';

export function measureRgba(reference, result, size) {
  const { pixels } = rayGrid(size);
  let union = 0, overlap = 0, squaredError = 0, covered = 0, coveredColorError = 0;
  const absoluteErrors = new Float64Array(4);
  for (const index of pixels) {
    const targetPixel = index * 4;
    // WebGL readPixels starts at the bottom while the training raster starts at the top.
    const renderedPixel = ((size - 1 - Math.floor(index / size)) * size + index % size) * 4;
    const expected = reference[targetPixel + 3], predicted = result[renderedPixel + 3];
    union += expected >= 128 || predicted >= 128;
    overlap += expected >= 128 && predicted >= 128;
    covered += expected >= 128;
    const alphaError = (expected - predicted) / 255;
    squaredError += alphaError ** 2;
    absoluteErrors[3] += Math.abs(alphaError);
    for (let channel = 0; channel < 3; channel++) {
      const referenceColor = reference[targetPixel + channel];
      const predictedColor = result[renderedPixel + channel];
      const error = (referenceColor * expected - predictedColor * predicted) / (255 * 255);
      squaredError += error ** 2;
      absoluteErrors[channel] += Math.abs(error);
      if (expected >= 128) coveredColorError += Math.abs(referenceColor - predictedColor);
    }
  }
  const meanSquare = squaredError / (4 * pixels.length);
  return {
    iou: union ? overlap / union : null,
    psnr: meanSquare > 0 ? -10 * Math.log10(meanSquare) : Infinity,
    rgbaMae: absoluteErrors.map(error => error / pixels.length),
    coveredRgbMae: covered ? coveredColorError / (covered * 3 * 255) : null,
  };
}
