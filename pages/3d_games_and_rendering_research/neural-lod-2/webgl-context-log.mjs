const contexts = new WeakMap();
const realm = Math.random().toString(36).slice(2, 8);
let count = 0;

export function reportWebGLContextEvent(message) {
  if (message.type !== 'webgl-context') return false;
  if (message.event === 'resources') {
    const summary = Object.entries(message.resources).map(([kind, { live, created, deleted }]) =>
      `${kind}: ${live} live (+${created}/−${deleted})`).join(', ');
    console.info(`[WebGL] resources ${message.id} (${message.label}) ${message.status}: ${summary}`);
    return true;
  }
  const log = message.event === 'lost' ? console.warn : console.info;
  const status = message.status ? ` (${message.status})` : '';
  log(`[WebGL] context ${message.event} ${message.id} (${message.label}) ${message.width}×${message.height}${status}`);
  return true;
}

export function trackWebGLContext(gl, label) {
  if (!gl || contexts.has(gl)) return gl;
  const id = `${realm}-${++count}`;
  const canvas = gl.canvas;
  const resources = {};
  const reset = [];
  for (const [kind, suffix] of [['textures', 'Texture'], ['framebuffers', 'Framebuffer'], ['renderbuffers', 'Renderbuffer']]) {
    const stats = resources[kind] = { live: 0, created: 0, deleted: 0 };
    let handles = new WeakSet();
    const create = gl['create' + suffix].bind(gl);
    const destroy = gl['delete' + suffix].bind(gl);
    gl['create' + suffix] = (...args) => {
      const handle = create(...args);
      if (handle) {
        handles.add(handle);
        stats.created++;
        stats.live++;
      }
      return handle;
    };
    gl['delete' + suffix] = handle => {
      destroy(handle);
      if (handles.delete(handle)) {
        stats.deleted++;
        stats.live--;
      }
    };
    reset.push(() => {
      handles = new WeakSet();
      stats.live = stats.created = stats.deleted = 0;
    });
  }

  function report(event, status = '') {
    const message = { type: 'webgl-context', event, id, label, width: canvas.width, height: canvas.height, status, resources };
    if (typeof document === 'undefined' && typeof globalThis.postMessage === 'function') globalThis.postMessage(message);
    else reportWebGLContextEvent(message);
  }

  contexts.set(gl, status => report('resources', status));
  report('created');
  canvas.addEventListener('webglcontextlost', event => {
    report('resources', 'before context loss reset');
    report('lost', event.statusMessage);
    for (const clear of reset) clear();
  });
  canvas.addEventListener('webglcontextrestored', () => report('restored'));
  return gl;
}

export function logWebGLResources(gl, status) {
  contexts.get(gl)?.(status);
}
