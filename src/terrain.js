// Endless procedural Appalachian ridge-and-valley heightfield, streamed into
// lidar point-cloud chunks ahead of the drone. A fresh seed per visit means the
// mountains are new on every load and never repeat along the flight.

import * as THREE from 'three';
import { makeNoise2D } from './noise.js';

export const WORLD = {
  xMin: -800,
  xMax: 800,
  step: 2.5,
  hMin: -36,
  hMax: 212,
  chunkLen: 420, // z-length of one point-cloud chunk (multiple of step)
  lookBehind: 1, // chunks kept behind the drone
  lookAhead: 4, // chunks kept ahead of the drone
};

const RIDGE_ANGLE = 0.95; // radians; ridges cross the flight view obliquely, receding in layers
const COS_A = Math.cos(RIDGE_ANGLE);
const SIN_A = Math.sin(RIDGE_ANGLE);

// One fold of the ridge-and-valley province: parallel ridges are long crests
// separated by V-shaped hollows. `t` runs 0 at the valley floor to 1 at the
// crest line; the exponent keeps the hollows linear (V) and gives the crest a
// narrow rounded top rather than a broad dome.
function ridgeFold(t) {
  const u = 1 - t;
  return 1 - Math.pow(u, 1.15);
}

// Triangle wave over a phase: 1 on integer crest lines, 0 in the hollows
// between them.
function foldPhase(phase) {
  const f = phase - Math.floor(phase);
  return 1 - Math.abs(2 * f - 1);
}

// Build the height function for one seed. Every chunk samples the same
// function, so heights are continuous across chunk seams.
export function makeHeightField(seed = 1735) {
  const noise = makeNoise2D(seed);
  const warpNoise = makeNoise2D((seed ^ 0x9e3779b1) >>> 0);
  const macroNoise = makeNoise2D((seed ^ 0x51ed270b) >>> 0);
  const detailNoise = makeNoise2D((seed ^ 0x27d4eb2f) >>> 0);

  // Primary folds run along the main (RIDGE_ANGLE) axis, about 470 units
  // apart: wide enough that the slopes read as long mountain sides rather
  // than steep cones.
  const PRIMARY_SPACING = 410;
  // A second set of spurs branches off at a shallower angle, wider and lower.
  const SPUR_ANGLE = RIDGE_ANGLE + 0.78;
  const SPUR_COS = Math.cos(SPUR_ANGLE);
  const SPUR_SIN = Math.sin(SPUR_ANGLE);
  const SPUR_SPACING = 880;

  return function heightAt(x, z) {
    // Rotated coordinates: p runs across the ridges, q runs along them.
    let p = x * COS_A - z * SIN_A;
    const q = x * SIN_A + z * COS_A;

    // The fold axis meanders slowly along its length, so crests sweep as long
    // curves instead of ruling straight lines.
    p += warpNoise(q * 0.0009 + 3.7, p * 0.00028 - 1.9) * 70;
    p += warpNoise(q * 0.00042 - 5.1, p * 0.00018 + 2.4) * 130;

    // Ridge spacing breathes a little along the chain.
    const spacing = PRIMARY_SPACING * (1 + 0.13 * macroNoise(q * 0.0010 + 9.3, p * 0.0005 + 1.1));
    const primary = ridgeFold(foldPhase(p / spacing));

    // Spurs: the same fold shape on a wider, shallow-angle lattice.
    let p2 = x * SPUR_COS - z * SPUR_SIN;
    const q2 = x * SPUR_SIN + z * SPUR_COS;
    p2 += warpNoise(q2 * 0.0008 - 2.2, p2 * 0.00035 + 6.6) * 120;
    const spur = ridgeFold(foldPhase(p2 / SPUR_SPACING));

    // Rounded ridged noise for the irregular side spurs and interlocking
    // hollows that keep the fold lattice from reading as a plowed field.
    let ridges = 0;
    let amp = 1;
    let norm = 0;
    let fp = 0.0016;
    let fq = 0.00075;
    for (let i = 0; i < 4; i++) {
      const rot = i * 0.42;
      const cp = p * Math.cos(rot) - q * Math.sin(rot) * 0.7;
      const cq = p * Math.sin(rot) * 0.7 + q * Math.cos(rot);
      const n = noise(cp * fp + i * 13.7, cq * fq - i * 7.3);
      // Smooth |n| blunts the zero-crossing cusps into rounded crests.
      let r = 1.06 - Math.sqrt(n * n + 0.012);
      r = Math.max(0, r);
      r *= r;
      ridges += r * amp;
      norm += amp;
      amp *= 0.46;
      fp *= 2.05;
      fq *= 1.98;
    }
    ridges /= norm;

    // Hollows stay low and crests stack where the sets cross.
    let h = primary * 0.68 + spur * 0.10 + ridges * 0.22;
    h = Math.pow(h, 1.28); // deepen the hollows, keep the crests defined

    // Broad saddles: crests dip and rise gently along their own length.
    const saddle = 0.78 + 0.22 * (0.5 + 0.5 * macroNoise(q * 0.0011 + 11.0, p * 0.0007 - 4.0));
    h *= saddle;

    // Some massifs stand taller than others.
    const macro = 0.66 + 0.34 * (0.5 + 0.5 * macroNoise(x * 0.00042 + 17.3, z * 0.00031 - 9.1));

    // Soft mid-scale roughness so slopes are not glass-smooth; no fine teeth.
    const detail = noise(x * 0.0052 + 3.1, z * 0.0052 - 7.7) * 10 + detailNoise(x * 0.013, z * 0.013) * 3;

    return h * 300 * macro - 28 + detail;
  };
}

// Chunk k spans z in [startZ - (k+1)*chunkLen, startZ - k*chunkLen).
// Rows sit on the global z lattice, so adjacent chunks continue each other.
export function buildChunk(heightAt, seed, k, startZ) {
  const { xMin, xMax, step, hMin, hMax, chunkLen } = WORLD;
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
  const rand = () => {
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
      const elev = Math.min(1, Math.max(0, (h - hMin) / span));

      // Slightly thin the valley floors so the ridges carry the picture.
      const keep = elev < 0.1 ? 0.8 : 1;
      if (rand() > keep) continue;

      positions[count * 3] = x;
      positions[count * 3 + 1] = h;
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
export function buildSurfaceMesh(heightAt, k, startZ, stepMult = 2) {
  const { xMin, xMax, step, hMin, hMax, chunkLen } = WORLD;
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
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.boundingSphere = new THREE.Sphere(
    new THREE.Vector3(0, 100, (zLow + zHigh) / 2),
    Math.hypot(xMax - xMin, chunkLen) + 400,
  );

  return { geometry, count: total, zLow, zHigh };
}
