const cacheName = 'radiance-executor-weights';
function modelWeightsURL(model) {
  if (!/^[a-f0-9]{64}$/.test(model.checkpoint_sha256 ?? '')) throw Error('Invalid model checkpoint.');
  return new URL(`published/${model.checkpoint_sha256}.bin`, import.meta.url);
}

export async function loadModelManifest() {
  // Promote one evaluated checkpoint for all viewer links, including old bookmarks.
  const base = new URL('published/', import.meta.url);
  const choice = await fetch(new URL('recommended.json', base), { cache: 'no-store' });
  if (!choice.ok) throw Error('Cannot load the recommended model.');
  const { experiment } = await choice.json();
  // A quality-gated local auxiliary model is opt-in through an ignored manifest.
  // Published pages retain their tracked baseline manifest and binary.
  if (experiment === 'baseline') {
    const local = await fetch(new URL('local-weights.json', base), { cache: 'no-store' }).catch(() => null);
    if (local?.ok) {
      const manifest = await local.json().catch(() => null);
      if (manifest?.projected && location.hostname === '127.0.0.1') return manifest;
      if (manifest?.experiment === experiment && manifest.quality_accepted && (manifest.novel_view || manifest.config?.image_field === "compact-latent")) return manifest;
    }
  }
  if (!Number.isSafeInteger(experiment) && experiment !== 'baseline') throw Error('Invalid model selection.');
  const response = await fetch(new URL(`latent-${experiment}.json`, base), { cache: 'no-store' });
  if (!response.ok) throw Error(`Experiment ${experiment} weights are unavailable.`);
  const manifest = await response.json();
  if (manifest.experiment !== experiment) throw Error('Model manifest mismatch.');
  return manifest;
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
