import { trackWebGLContext } from './webgl-context-log.mjs';
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { FRAME_RADIUS } from './rays.mjs?v=10';
import { checkReadback, displayRgba } from './readback.mjs?v=3';

// The hover van's authored tilt is also corrected in its catalog preview.
const hoverVanRotation = new THREE.Quaternion(
  -0.07358083873987198, 0.08095066249370575, -0.20533037185668945, 0.9725596308708192,
).invert();

function fitModel(model, rotation) {
  if (rotation) model.quaternion.copy(rotation);
  const bounds = new THREE.Box3().setFromObject(model);
  const center = bounds.getCenter(new THREE.Vector3());
  const radius = bounds.getSize(new THREE.Vector3()).length() / 2;
  if (!(radius > 0 && Number.isFinite(radius))) throw new Error('The model has no usable mesh bounds.');
  const wrapper = new THREE.Group();
  wrapper.add(model);
  wrapper.scale.setScalar(0.94 / radius);
  wrapper.position.copy(center).multiplyScalar(-0.94 / radius);
  return wrapper;
}

export function createMeshRenderer(label = 'Neural LOD source mesh', backingSize) {
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, preserveDrawingBuffer: Boolean(backingSize) });
  const gl = trackWebGLContext(renderer.getContext(), label);
  renderer.setClearColor(0, 0);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.25;
  if (backingSize) renderer.setSize(backingSize, backingSize, false);

  const scene = new THREE.Scene();
  const light = new THREE.DirectionalLight(0xffefd8, 3);
  light.position.set(4, 6, -5);
  scene.add(light, new THREE.HemisphereLight(0xd6ecff, 0x655345, 2));

  let environmentTarget;
  function refreshEnvironment() {
    environmentTarget?.dispose();
    const pmrem = new THREE.PMREMGenerator(renderer);
    const room = new RoomEnvironment();
    try {
      environmentTarget = pmrem.fromScene(room, 0.04);
      scene.environment = environmentTarget.texture;
    } finally {
      room.dispose();
      pmrem.dispose();
    }
  }
  refreshEnvironment();

  const camera = new THREE.OrthographicCamera(-FRAME_RADIUS, FRAME_RADIUS, FRAME_RADIUS, -FRAME_RADIUS, 0.01, 8);
  let activeModel;
  const loader = new GLTFLoader();

  async function load({ id, path }) {
    const url = new URL(path, import.meta.url);
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Mesh request returned HTTP ${response.status}.`);
    const bytes = await response.arrayBuffer();
    const { scene: model } = await loader.parseAsync(bytes, new URL('.', url).href);
    return { model: fitModel(model, id === 'hover-van' ? hoverVanRotation : undefined), bytes: bytes.byteLength };
  }

  function activate(model) {
    if (activeModel) {
      activeModel.removeFromParent();
      const materials = new Set();
      const textures = new Set();
      activeModel.traverse(node => {
        if (!node.isMesh) return;
        node.geometry.dispose();
        node.skeleton?.dispose();
        for (const material of [node.material].flat()) materials.add(material);
      });
      for (const material of materials) {
        for (const value of Object.values(material)) {
          if (value?.isTexture) textures.add(value);
        }
        material.dispose();
      }
      for (const texture of textures) texture.dispose();
    }
    scene.add(model);
    activeModel = model;
  }

  function draw(context, size, direction) {
    if (gl.isContextLost()) throw new Error('The WebGL context was lost.');
    // The shared context also runs shader-neural passes outside Three.js.
    renderer.resetState();
    renderer.setRenderTarget(null);
    if (backingSize) renderer.setViewport(0, 0, size, size);
    else if (renderer.domElement.width !== size) renderer.setSize(size, size, false);
    camera.position.fromArray(direction).multiplyScalar(-3);
    camera.lookAt(0, 0, 0);
    renderer.render(scene, camera);
    if (backingSize) {
      // Keep the mesh copy independent of Firefox's WebGL canvas compositor.
      const pixels = new Uint8Array(size * size * 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      checkReadback(gl);
      if (gl.isContextLost()) throw new Error('The WebGL context was lost.');
      displayRgba(context, pixels, size, true);
      return;
    }
    context.clearRect(0, 0, size, size);
    context.drawImage(renderer.domElement, 0, 0);
  }

  function dispose() {
    activate(new THREE.Group());
    environmentTarget?.dispose();
    renderer.dispose();
  }
  return { gl, canvas: renderer.domElement, load, activate, draw, refreshEnvironment, dispose };
}
