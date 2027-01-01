// Procedural Appalachian ridge-and-valley heightfield, sampled into a lidar point cloud.
// The drone flies toward -Z; ridges run roughly along the flight path with a slight
// diagonal so they lean across the frame.

import * as THREE from 'three';
import { makeNoise2D } from './noise.js';

export const WORLD = {
  xMin: -760,
  xMax: 760,
  zMin: -2400,
  zMax: 120,
  step: 2.5,
  hMin: -30,
  hMax: 280,
};

const noise = makeNoise2D(1735);
const warpNoise = makeNoise2D(911);
const macroNoise = makeNoise2D(407);

const RIDGE_ANGLE = 0.36; // radians; ridges lean to the right of the flight path
const COS_A = Math.cos(RIDGE_ANGLE);
const SIN_A = Math.sin(RIDGE_ANGLE);

export function heightAt(x, z) {
  // Rotated coordinates: p runs across the ridges, q runs along them.
  let p = x * COS_A - z * SIN_A;
  let q = x * SIN_A + z * COS_A;

  // Gentle domain warp so ridge lines bend like folded rock instead of ruling straight.
  p += warpNoise(p * 0.0013 + 4.1, q * 0.0007 - 2.3) * 150;
  q += warpNoise(p * 0.0006 - 8.7, q * 0.0011 + 5.2) * 130;

  // Ridged multifractal: zero crossings of the noise become sharp crests.
  // Each octave is rotated a little so crests wander instead of stacking into needles.
  let sum = 0;
  let amp = 1;
  let norm = 0;
  let fp = 0.00175;
  let fq = 0.0005;
  for (let i = 0; i < 6; i++) {
    const rot = i * 0.62;
    const cp = p * Math.cos(rot) - q * Math.sin(rot) * 0.55;
    const cq = p * Math.sin(rot) * 0.55 + q * Math.cos(rot);
    const n = noise(cp * fp + i * 13.7, cq * fq - i * 7.3);
    let r = 1 - Math.abs(n);
    r *= r;
    sum += r * amp;
    norm += amp;
    amp *= 0.46;
    fp *= 2.05;
    fq *= 2.03;
  }
  let h = sum / norm; // 0..1, crests high

  // Deepen the valleys and keep the crests sharp.
  h = Math.pow(h, 1.55);

  // Some massifs stand taller than others.
  const macro = 0.66 + 0.34 * (0.5 + 0.5 * macroNoise(x * 0.00042 + 17.3, z * 0.00031 - 9.1));

  return h * 290 * macro - 28;
}

export function buildTerrain() {
  const { xMin, xMax, zMin, zMax, step, hMin, hMax } = WORLD;
  const nx = Math.floor((xMax - xMin) / step) + 1;
  const nz = Math.floor((zMax - zMin) / step) + 1;
  const total = nx * nz;

  const positions = new Float32Array(total * 3);
  const sizes = new Float32Array(total);
  const elevs = new Float32Array(total);
  const rands = new Float32Array(total);

  const span = hMax - hMin;
  let count = 0;
  let seed = 20270101;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  for (let iz = 0; iz < nz; iz++) {
    for (let ix = 0; ix < nx; ix++) {
      // Jittered grid: lidar samples land in loose rows, never a visible lattice.
      const jx = (rand() - 0.5) * step * 0.95;
      const jz = (rand() - 0.5) * step * 0.95;
      const x = xMin + ix * step + jx;
      const z = zMin + iz * step + jz;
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
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 100, (zMin + zMax) / 2), 5000);

  return { geometry, count };
}
