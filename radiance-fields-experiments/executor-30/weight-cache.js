// Keep this cache version tied to the exported checkpoint.
const cacheName = 'experiment-30-weights-2cc7fb053b05';
const weightsURL = new URL('weights.bin', import.meta.url);

async function openWeightCache() {
  try {
    return await globalThis.caches.open(cacheName);
  } catch {
    return null;
  }
}

async function cachedHTTPResponse() {
  try {
    // Earlier versions used only the HTTP cache. Probe it without downloading.
    const response = await fetch(weightsURL, { cache: 'only-if-cached', mode: 'same-origin' });
    return response.ok ? response : null;
  } catch {
    return null;
  }
}

async function storedWeights(cache) {
  return cache?.match(weightsURL).catch(() => undefined);
}

export async function hasCachedExperimentWeights() {
  const response = (await storedWeights(await openWeightCache())) ?? await cachedHTTPResponse();
  if (response) void response.body?.cancel().catch(() => {});
  return Boolean(response);
}

export async function readExperimentWeights() {
  const cache = await openWeightCache();
  const existing = await storedWeights(cache);
  if (existing) return existing.arrayBuffer();
  const response = (await cachedHTTPResponse()) ?? await fetch(weightsURL);
  if (!response.ok) throw Error('Cannot load weights');
  const saved = cache?.put(weightsURL, response.clone()).catch(() => {});
  const buffer = await response.arrayBuffer();
  await saved;
  return buffer;
}
