// Real lidar terrain: Mount Pisgah on the Haywood/Buncombe county line, NC.
// Heights come from the USGS 3DEP bare-earth DEM of the 2017 NC Phase 5 lidar
// survey (OpenTopography NC_Phase5_Buncombe_2017); canopy depth comes from the
// 2005 NC Floodplain Mapping Program Phase 3 point cloud (OpenTopography NOAA
// 5011). Both are baked by tools/lidar-bake.py into
// public/data/pisgah-lidar.png and pisgah-canopy.png. The strip is 8.35 km wide
// and 20.9 km long, sampled at 10.43 m/px.

import * as THREE from 'three';

export const WORLD = {
  xMin: -800,
  xMax: 800,
  step: 2.5, // point-grid spacing, world units (13 m)
  chunkLen: 140, // z-length of one point-cloud chunk (multiple of step)
  lookBehind: 2, // chunks kept behind the drone
  lookAhead: 12, // chunks kept ahead of the drone
  // Baked lidar field: 800 x 2000 cells, 2 world units per cell.
  cell: 2,
  cols: 800,
  rows: 2000,
  northZ: 60, // world z of the field's north edge (row 0)
  metresPerUnit: 5.2158, // 1 world unit = one native 5.22 m DEM pixel
  elevMin: 600, // metres encoded as 0 in the height PNG
  elevMax: 1800, // metres encoded as 65535
  canopyMax: 25.5, // metres encoded as 255 in the canopy PNG
} as const;

// World z of the field's south edge.
export const WORLD_END_Z = WORLD.northZ - WORLD.rows * WORLD.cell;

// The drone flies this stretch of the strip: the Mount Pisgah massif, where
// the ridge climbs from 900 m to the 1742 m summit and drops back to the
// Davidson River. The low country at either end of the strip is left out.
export const FLIGHT_START_Z = -800;
export const FLIGHT_END_Z = -2900;

/** World-space height sampler over the baked lidar field. */
export interface HeightField {
  /** World y at world (x, z). */
  (x: number, z: number): number;
  /** Canopy depth in world units at world (x, z); 0 where there are no returns above ground. */
  canopyAt(x: number, z: number): number;
  /** Local-relief tone 0..1 at world (x, z): baked lidar B channel, 0 valley floor to 1 crest. */
  toneAt(x: number, z: number): number;
}

export interface Chunk {
  geometry: THREE.BufferGeometry;
  count: number;
  zLow: number;
  zHigh: number;
}

const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);

// Decode a baked grayscale/RGB PNG into flat RGBA bytes via a canvas.
async function readPng(url: string): Promise<ImageData> {
  const img = new Image();
  img.src = url;
  await img.decode();
  const c = document.createElement('canvas');
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('2D canvas context unavailable');
  ctx.drawImage(img, 0, 0);
  return ctx.getImageData(0, 0, c.width, c.height);
}

// Load the baked lidar field and return the height function the chunk builder
// samples.
export async function loadTerrain(base = './data/'): Promise<HeightField> {
  const { cols, rows, cell, xMin, northZ, metresPerUnit, elevMin, elevMax, canopyMax } = WORLD;
  const [hpx, cpx] = await Promise.all([
    readPng(`${base}pisgah-lidar.png`),
    readPng(`${base}pisgah-canopy.png`),
  ]);
  if (hpx.width !== cols || hpx.height !== rows) {
    throw new Error(`lidar height PNG is ${hpx.width}x${hpx.height}, expected ${cols}x${rows}`);
  }
  const n = cols * rows;
  const heights = new Float32Array(n);
  const canopy = new Float32Array(n);
  const tones = new Float32Array(n);
  const h = hpx.data;
  for (let i = 0; i < n; i++) {
    const v = (h[i * 4] << 8) | h[i * 4 + 1];
    heights[i] = (elevMin + (v / 65535) * (elevMax - elevMin)) / metresPerUnit;
    canopy[i] = (cpx.data[i * 4] / 255) * (canopyMax / metresPerUnit);
    // B channel: local-relief tone, 0 valley floor to 255 crest (tools/lidar-bake.py).
    tones[i] = h[i * 4 + 2] / 255;
  }

  // Bilinear sample of a cell grid at world (x, z).
  function sample(grid: Float32Array, x: number, z: number): number {
    const fx = clamp((x - xMin) / cell, 0, cols - 1.0001);
    const fz = clamp((northZ - z) / cell, 0, rows - 1.0001);
    const ix = Math.floor(fx);
    const iz = Math.floor(fz);
    const tx = fx - ix;
    const tz = fz - iz;
    const i = iz * cols + ix;
    const j = i + cols;
    const a = grid[i] + (grid[i + 1] - grid[i]) * tx;
    const b = grid[j] + (grid[j + 1] - grid[j]) * tx;
    return a + (b - a) * tz;
  }

  const heightAt = ((x: number, z: number) => sample(heights, x, z)) as HeightField;
  heightAt.canopyAt = (x, z) => Math.max(0, sample(canopy, x, z));
  heightAt.toneAt = (x, z) => clamp(sample(tones, x, z), 0, 1);

  return heightAt;
}

// Chunk k spans z in [startZ - (k+1)*chunkLen, startZ - k*chunkLen).
// Rows sit on the global z lattice, so adjacent chunks continue each other.
export function buildChunk(heightAt: HeightField, seed: number, k: number, startZ: number): Chunk {
  const { xMin, xMax, step, chunkLen, elevMin, elevMax, metresPerUnit } = WORLD;
  const hMin = elevMin / metresPerUnit;
  const hMax = elevMax / metresPerUnit;
  const zHigh = startZ - k * chunkLen;
  const zLow = zHigh - chunkLen;

  const nx = Math.floor((xMax - xMin) / step) + 1;
  const nz = Math.round(chunkLen / step);
  const total = nx * nz;

  const positions = new Float32Array(total * 3);
  const sizes = new Float32Array(total);
  const elevs = new Float32Array(total);
  const rands = new Float32Array(total);

  const span = hMax - hMin;
  let count = 0;
  let rng = (seed ^ Math.imul(k + 1, 0x9e3779b1)) >>> 0 || 1;
  const rand = (): number => {
    rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
    return rng / 4294967296;
  };

  for (let iz = 0; iz < nz; iz++) {
    for (let ix = 0; ix < nx; ix++) {
      // Jittered grid: lidar samples land in loose rows, never a visible lattice.
      const jx = (rand() - 0.5) * step * 0.95;
      const jz = (rand() - 0.5) * step * 0.95;
      const x = xMin + ix * step + jx;
      const z = zLow + iz * step + jz;
      const h = heightAt(x, z);
      // Forest returns: part of the cloud sits in the canopy, not on the
      // ground. The canopy depth comes from the 2005 point cloud's first
      // returns; a fraction of the points ride a tree top above the ground.
      const canopy = heightAt.canopyAt(x, z);
      const tree = canopy > 0.15 && rand() < 0.42 ? Math.pow(rand(), 0.6) * canopy : 0;
      const y = h + tree;
      const elev = Math.min(1, Math.max(0, (y - hMin) / span));

      positions[count * 3] = x;
      positions[count * 3 + 1] = y;
      positions[count * 3 + 2] = z;
      sizes[count] = 1.0 + elev * 0.95 + rand() * 0.4;
      elevs[count] = elev;
      rands[count] = rand();
      count++;
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions.subarray(0, count * 3), 3));
  geometry.setAttribute('aSize', new THREE.BufferAttribute(sizes.subarray(0, count), 1));
  geometry.setAttribute('aElev', new THREE.BufferAttribute(elevs.subarray(0, count), 1));
  geometry.setAttribute('aRand', new THREE.BufferAttribute(rands.subarray(0, count), 1));
  geometry.boundingSphere = new THREE.Sphere(
    new THREE.Vector3(0, 100, (zLow + zHigh) / 2),
    Math.hypot(xMax - xMin, chunkLen) + 400,
  );

  return { geometry, count, zLow, zHigh };
}

// Regular-lattice mesh over the same heightfield, used by the alternate
// surface styles (solid, wireframe, contour). Coarser than the point grid
// (stepMult point-grid steps per quad edge) so the mesh stays cheap to build
// and to shade. The wireframe view passes a larger stepMult for a sparser cage.
export function buildSurfaceMesh(
  heightAt: HeightField,
  k: number,
  startZ: number,
  stepMult = 2,
): Chunk {
  const { xMin, xMax, step, chunkLen, elevMin, elevMax, metresPerUnit } = WORLD;
  const hMin = elevMin / metresPerUnit;
  const hMax = elevMax / metresPerUnit;
  const mStep = step * stepMult;
  const zHigh = startZ - k * chunkLen;
  const zLow = zHigh - chunkLen;

  const nx = Math.floor((xMax - xMin) / mStep) + 1;
  // +1 row so the grid reaches zHigh and meets the next chunk with no seam gap.
  const nz = Math.round(chunkLen / mStep) + 1;
  const total = nx * nz;
  const span = hMax - hMin;

  const positions = new Float32Array(total * 3);
  const normals = new Float32Array(total * 3);
  const elevs = new Float32Array(total);
  const tones = new Float32Array(total);
  const e = step; // sample distance for the analytic slope
  let i = 0;
  for (let iz = 0; iz < nz; iz++) {
    for (let ix = 0; ix < nx; ix++) {
      const x = xMin + ix * mStep;
      const z = zLow + iz * mStep;
      const h = heightAt(x, z);
      positions[i * 3] = x;
      positions[i * 3 + 1] = h;
      positions[i * 3 + 2] = z;
      elevs[i] = Math.min(1, Math.max(0, (h - hMin) / span));
      tones[i] = heightAt.toneAt(x, z);
      // Slope from the heightfield itself (not the grid), so boundary rows
      // get the same normal in both neighbours and chunk seams stay invisible.
      const dx = (heightAt(x + e, z) - heightAt(x - e, z)) / (2 * e);
      const dz = (heightAt(x, z + e) - heightAt(x, z - e)) / (2 * e);
      const len = Math.hypot(dx, 1, dz);
      normals[i * 3] = -dx / len;
      normals[i * 3 + 1] = 1 / len;
      normals[i * 3 + 2] = -dz / len;
      i++;
    }
  }

  const indices = new Uint32Array((nx - 1) * (nz - 1) * 6);
  let j = 0;
  for (let iz = 0; iz < nz - 1; iz++) {
    for (let ix = 0; ix < nx - 1; ix++) {
      const a = iz * nx + ix;
      const b = a + 1;
      const c = a + nx;
      const d = c + 1;
      indices[j++] = a;
      indices[j++] = c;
      indices[j++] = b;
      indices[j++] = b;
      indices[j++] = c;
      indices[j++] = d;
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geometry.setAttribute('aElev', new THREE.BufferAttribute(elevs, 1));
  geometry.setAttribute('aTone', new THREE.BufferAttribute(tones, 1));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.boundingSphere = new THREE.Sphere(
    new THREE.Vector3(0, 100, (zLow + zHigh) / 2),
    Math.hypot(xMax - xMin, chunkLen) + 400,
  );

  return { geometry, count: total, zLow, zHigh };
}
