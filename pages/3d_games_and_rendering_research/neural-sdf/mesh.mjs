import { Box3, Color, Matrix3, Quaternion, Vector3 } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const meshURL = new URL('../models/flying-cars/hover-van.glb', import.meta.url);

export async function loadMesh() {
  const response = await fetch(meshURL);
  if (!response.ok) throw new Error(`Hover van mesh request returned HTTP ${response.status}.`);
  const file = await response.arrayBuffer();
  const { scene } = await new GLTFLoader().parseAsync(file, new URL('.', meshURL).href);
  const upright = new Quaternion(-0.07358083873987198, 0.08095066249370575, -0.20533037185668945, 0.9725596308708192).invert();
  scene.quaternion.premultiply(upright);
  scene.updateMatrixWorld(true);
  const bounds = new Box3().setFromObject(scene, true);
  const center = bounds.getCenter(new Vector3());
  const extent = bounds.getSize(new Vector3());
  const worldScale = 1.65 / Math.max(extent.x, extent.y, extent.z);
  if (!Number.isFinite(worldScale)) throw new Error('The hover van has no usable mesh bounds.');

  const meshes = [];
  let coordinateCount = 0;
  scene.traverse(node => {
    if (!node.isMesh || !node.geometry.attributes.position) return;
    const { attributes: { position }, index } = node.geometry;
    coordinateCount += 3 * (index?.count ?? position.count);
    meshes.push(node);
  });
  if (!meshes.length) throw new Error('The hover van has no triangles.');
  const triangles = new Float32Array(coordinateCount);
  const normals = new Float32Array(coordinateCount);
  const triangleColors = new Uint8Array(coordinateCount / 9 * 4);
  const point = new Vector3();
  const color = new Color();
  const normalMatrix = new Matrix3();
  let offset = 0;
  for (const { geometry, matrixWorld, material } of meshes) {
    const { attributes: { position, normal }, index } = geometry;
    const count = index?.count ?? position.count;
    color.copy(material.color).convertLinearToSRGB();
    normalMatrix.getNormalMatrix(matrixWorld);
    for (let i = 0; i < count; i++) {
      if (i % 3 === 0) {
        const triangle = offset / 9 * 4;
        triangleColors[triangle] = Math.round(color.r * 255);
        triangleColors[triangle + 1] = Math.round(color.g * 255);
        triangleColors[triangle + 2] = Math.round(color.b * 255);
        triangleColors[triangle + 3] = Math.round(material.opacity * 255);
      }
      const vertex = index ? index.getX(i) : i;
      point.fromBufferAttribute(position, vertex);
      point.applyMatrix4(matrixWorld).sub(center).multiplyScalar(worldScale).toArray(triangles, offset);
      point.fromBufferAttribute(normal, vertex).applyNormalMatrix(normalMatrix).toArray(normals, offset);
      offset += 3;
    }
  }
  return { triangles, normals, triangleColors, sourceBytes: file.byteLength };
}
