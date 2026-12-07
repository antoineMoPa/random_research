const cacheName = 'radiance-executor-weights';
const defaultWeights = new URL('weights.bin', import.meta.url);

function modelWeightsURL(model) {
  return model.checkpoint_sha256
    ? new URL(`published/${model.checkpoint_sha256}.bin`, import.meta.url)
    : defaultWeights;
}

export async function loadModelManifest() {
  for (const path of ['published/local-weights.json', 'published/weights.json', 'weights.json']) {
    const response = await fetch(new URL(path, import.meta.url), { cache: 'no-store' });
    if (response.ok) return response.json();
  }
  throw Error('Cannot load the model manifest');
}

async function openWeightCache() {
  try {
    return await globalThis.caches.open(cacheName);
  } catch {
    return null;
  }
}

async function cachedHTTPResponse(weightsURL) {
  try {
    // Earlier versions used only the HTTP cache. Probe it without downloading.
    const response = await fetch(weightsURL, { cache: 'only-if-cached', mode: 'same-origin' });
    return response.ok ? response : null;
  } catch {
    return null;
  }
}

async function storedWeights(cache, weightsURL) {
  return cache?.match(weightsURL).catch(() => undefined);
}

export async function hasCachedExperimentWeights(model) {
  const weightsURL = modelWeightsURL(model);
  const response = (await storedWeights(await openWeightCache(), weightsURL)) ?? await cachedHTTPResponse(weightsURL);
  if (response) void response.body?.cancel().catch(() => {});
  return Boolean(response);
}

export async function readExperimentWeights(model) {
  const weightsURL = modelWeightsURL(model);
  const cache = await openWeightCache();
  const existing = await storedWeights(cache, weightsURL);
  if (existing) return existing.arrayBuffer();
  const response = (await cachedHTTPResponse(weightsURL)) ?? await fetch(weightsURL);
  if (!response.ok) throw Error('Cannot load weights');
  const saved = cache?.put(weightsURL, response.clone()).catch(() => {});
  const buffer = await response.arrayBuffer();
  await saved;
  return buffer;
}
