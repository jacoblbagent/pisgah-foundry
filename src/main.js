// Pisgah Foundry landing hero: a lidar point cloud of the Mount Pisgah ridge in
// North Carolina, flown by a drone at a slow, steady cruise. Heights and
// canopy are baked from real USGS lidar (see src/terrain.js and
// tools/lidar-bake.py); chunks are built ahead of the drone and dropped behind
// it, and the flight turns around at the south end of the strip.

import * as THREE from 'three';
import './style.css';
import { buildChunk, buildSurfaceMesh, loadTerrain, WORLD, WORLD_END_Z, FLIGHT_START_Z, FLIGHT_END_Z } from './terrain.js';

const canvas = document.getElementById('scene');
const stage = document.getElementById('stage');

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// The terrain is fixed real lidar; the seed only jitters the point lattice,
// so ?seed=<n> gives a different scatter over the same mountains.
const seedParam = parseInt(new URLSearchParams(location.search).get('seed'), 10);
const SEED = Number.isFinite(seedParam) ? seedParam >>> 0 : 1735;
let heightAt = null;

let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
} catch (err) {
  window.__errors.push('webgl: ' + err.message);
  stage.classList.add('no-webgl');
}

const scene = new THREE.Scene();
const INK = new THREE.Color('#0b1310');
scene.background = INK;

const camera = new THREE.PerspectiveCamera(52, window.innerWidth / window.innerHeight, 1, 6000);
camera.rotation.order = 'YXZ';

// ---------------------------------------------------------------- flight state
const FLIGHT = {
  speed: 6.2, // world units per second
  startZ: FLIGHT_START_Z,
  baseX: 40,
  xWander: 26,
  xWanderRate: 0.046,
  altitude: 94,
  lookAhead: [0, 70, 150, 240, 340, 450],
};

const state = {
  t: 0,
  camZ: FLIGHT.startZ,
  camX: FLIGHT.baseX,
  camY: 400,
  altReady: false,
  wrapping: false, // true while the hero dips to ink at the south end
  wrapT: 0,
};

// ---------------------------------------------------------------- point cloud
// Points read the depth buffer (written by the chunk's occluder mesh below)
// so near ridges hide the terrain behind them instead of stacking additively.
const material = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  depthTest: true,
  blending: THREE.NormalBlending,
  uniforms: {
    uTime: { value: 0 },
    uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 1.75) },
    uViewport: { value: new THREE.Vector2(1, 1) },
    uStep: { value: WORLD.step },
    uScanZ: { value: state.camZ - 235 },
    uPointMode: { value: 0 }, // 0 elevation dots, 1 canopy depth, 2 raw echo
    uColLow: { value: new THREE.Color('#2d6b57') },
    uColMid: { value: new THREE.Color('#558a68') },
    uColHigh: { value: new THREE.Color('#9cb987') },
    uColPeak: { value: new THREE.Color('#e2e8c9') },
    uColScan: { value: new THREE.Color('#f6e8ba') },
    uColEcho: { value: new THREE.Color('#d9dfcb') },
  },
  vertexShader: /* glsl */ `
    uniform float uTime;
    uniform float uPixelRatio;
    uniform vec2 uViewport;
    uniform float uStep;
    uniform float uScanZ;
    uniform float uPointMode;
    uniform vec3 uColLow;
    uniform vec3 uColMid;
    uniform vec3 uColHigh;
    uniform vec3 uColPeak;
    uniform vec3 uColScan;
    uniform vec3 uColEcho;

    attribute float aSize;
    attribute float aElev;
    attribute float aTone;
    attribute float aRand;
    attribute float aCanopy;

    varying vec3 vColor;
    varying float vAlpha;

    void main() {
      vec4 world = modelMatrix * vec4(position, 1.0);
      vec4 mv = viewMatrix * world;
      float dist = -mv.z;
      vec4 proj = projectionMatrix * mv;

      // Moire guard: at grazing angles the grid rows compress under a pixel
      // and beat against the pixel grid. Measure the screen footprint of one
      // grid cell and stochastically thin points wherever it falls below
      // ~2 px^2, so far ridges become random scatter instead of bands.
      vec4 wx = viewMatrix * vec4(world.xyz + vec3(uStep, 0.0, 0.0), 1.0);
      vec4 wx2 = projectionMatrix * wx;
      vec2 ax = (wx2.xy / wx2.w - proj.xy / proj.w) * 0.5 * uViewport;
      vec4 wz = viewMatrix * vec4(world.xyz + vec3(0.0, 0.0, uStep), 1.0);
      vec4 wz2 = projectionMatrix * wz;
      vec2 az = (wz2.xy / wz2.w - proj.xy / proj.w) * 0.5 * uViewport;
      float cellPx = abs(ax.x * az.y - ax.y * az.x);
      // Floor the thinning at 0.45: a ridge seen edge-on projects its grid to
      // near-zero area, and letting keep fall toward zero strips the crests
      // bare, leaving empty space along the tops of the mountains.
      float keep = clamp(cellPx / 2.4, 0.45, 1.0);
      float hash = fract(sin(dot(position.xz, vec2(12.9898, 78.233))) * 43758.5453);
      if (hash > keep) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }

      // LiDAR returns are small: a couple of pixels far out, soft discs up close.
      // Raw echo mode shrinks them to pinpoint returns.
      float size = aSize * uPixelRatio * (330.0 / max(dist, 34.0));
      if (uPointMode > 1.5) size *= 0.72;
      gl_PointSize = clamp(size, 1.6 * uPixelRatio, 9.0 * uPixelRatio);

      // Colour ramp depends on the lidar style: local relief (deep pine in
      // the hollows, lichen on the crests), canopy depth (dark ground to pale
      // treetops), or a flat bone tone for raw echoes.
      vec3 c;
      if (uPointMode > 1.5) {
        c = uColEcho;
      } else if (uPointMode > 0.5) {
        c = mix(uColLow, uColMid, smoothstep(0.02, 0.30, aCanopy));
        c = mix(c, uColHigh, smoothstep(0.25, 0.65, aCanopy));
        c = mix(c, uColPeak, smoothstep(0.60, 0.95, aCanopy));
      } else {
        c = mix(uColLow, uColMid, smoothstep(0.02, 0.34, aTone));
        c = mix(c, uColHigh, smoothstep(0.32, 0.70, aTone));
        c = mix(c, uColPeak, smoothstep(0.68, 0.95, aTone));
      }

      // Sweep: a soft band with a bright leading edge running ahead of the drone.
      // Raw echoes stay unlit by the sweep.
      float dz = world.z - uScanZ;
      float band = exp(-(dz * dz) / 62000.0);
      float front = exp(-(dz * dz) / 1200.0);
      float scan = clamp(band * 0.55 + front * 0.9, 0.0, 1.0);
      if (uPointMode > 1.5) scan = 0.0;
      c = mix(c, uColScan, scan * 0.85);

      // Calm shimmer, never a flicker.
      float tw = 0.9 + 0.1 * sin(uTime * 0.55 + aRand * 6.2831);

      float farFade = 1.0 - smoothstep(1100.0, 2500.0, dist);
      float nearFade = smoothstep(8.0, 42.0, dist);
      vAlpha = farFade * nearFade * tw * (0.72 + 0.28 * aTone);
      vColor = c * (1.0 + scan * 0.7);
      // Thinned points carry the weight of the ones they stand in for.
      float comp = clamp(1.0 / max(keep, 0.125), 1.0, 8.0);
      vAlpha = clamp((vAlpha + scan * 0.22) * comp, 0.0, 1.0);

      gl_Position = projectionMatrix * mv;
    }
  `,
  fragmentShader: /* glsl */ `
    varying vec3 vColor;
    varying float vAlpha;

    void main() {
      vec2 p = gl_PointCoord - 0.5;
      float a = smoothstep(0.5, 0.14, length(p));
      if (a < 0.012) discard;
      gl_FragColor = vec4(vColor, vAlpha * a);
    }
  `,
});

// ---------------------------------------------------------------- surfaces (temporary menu)
// Alternate looks for the same terrain, picked from the bottom-right menu.
// 'dots' is the lidar point cloud; the rest reuse one chunk mesh built from
// the same heightfield. Remove this block, the menu markup and .surfaces CSS
// to drop the picker.
const surfaceUniforms = {
  uMode: { value: 0 }, // 0 solid fill, 1 contour, 2 elevation bands, 3 slope shading
  uScanZ: { value: state.camZ - 235 },
  uColLow: { value: new THREE.Color('#2d6b57') },
  uColMid: { value: new THREE.Color('#558a68') },
  uColHigh: { value: new THREE.Color('#9cb987') },
  uColPeak: { value: new THREE.Color('#e2e8c9') },
  uColScan: { value: new THREE.Color('#f6e8ba') },
};

const surfaceVertexShader = /* glsl */ `
  uniform float uScanZ;
  uniform vec3 uColLow;
  uniform vec3 uColMid;
  uniform vec3 uColHigh;
  uniform vec3 uColPeak;
  uniform vec3 uColScan;

  attribute float aElev;
  attribute float aTone;

  varying vec3 vColor;
  varying float vAlpha;
  varying float vElev;
  varying float vLit;
  varying float vSlope;

  void main() {
    vec4 world = modelMatrix * vec4(position, 1.0);
    vec4 mv = viewMatrix * world;
    float dist = -mv.z;

    // Same local-relief ramp as the lidar dots; elevation itself drives the
    // contour lines and elevation bands below.
    vec3 c = mix(uColLow, uColMid, smoothstep(0.02, 0.34, aTone));
    c = mix(c, uColHigh, smoothstep(0.32, 0.70, aTone));
    c = mix(c, uColPeak, smoothstep(0.68, 0.95, aTone));

    // Same sweep band ahead of the drone.
    float dz = world.z - uScanZ;
    float band = exp(-(dz * dz) / 62000.0);
    float front = exp(-(dz * dz) / 1200.0);
    float scan = clamp(band * 0.55 + front * 0.9, 0.0, 1.0);
    c = mix(c, uColScan, scan * 0.85);

    // Soft key light from the upper left.
    vec3 n = normalize(mat3(modelMatrix) * normal);
    float lit = 0.38 + 0.62 * clamp(dot(n, normalize(vec3(-0.45, 0.82, 0.36))), 0.0, 1.0);

    // Lighting and sweep as one scalar so the topology modes can rebuild the
    // base colour (bands, slope) without losing the scan highlight.
    vLit = lit * (1.0 + scan * 0.7) * 0.82;
    vColor = c * vLit;
    vElev = aElev;
    // Steepness from the shading normal: 0 on flat ground, rising with slope.
    vSlope = 1.0 - clamp(n.y, 0.0, 1.0);
    vAlpha = (1.0 - smoothstep(1100.0, 2500.0, dist)) * smoothstep(8.0, 42.0, dist);
    gl_Position = projectionMatrix * mv;
  }
`;

const surfaceFragmentShader = /* glsl */ `
  uniform float uMode;
  uniform vec3 uColLow;
  uniform vec3 uColMid;
  uniform vec3 uColHigh;
  uniform vec3 uColPeak;

  varying vec3 vColor;
  varying float vAlpha;
  varying float vElev;
  varying float vLit;
  varying float vSlope;

  void main() {
    if (uMode > 2.5) {
      // Slope shading: dark flats, pale steep faces. Terrain gradients are
      // gentle (steepness tops out near 0.27), so the ramp is tuned to that.
      vec3 c = mix(vec3(0.09, 0.14, 0.11), vec3(0.86, 0.90, 0.78), smoothstep(0.012, 0.20, vSlope));
      gl_FragColor = vec4(c * vLit, vAlpha);
    } else if (uMode > 1.5) {
      // Elevation bands: the lidar ramp posterised into 26 stepped tone bands,
      // alternating tone slightly per band, with a hairline at each step.
      float e = vElev * 26.0;
      float bi = floor(e);
      float q = (bi + 0.5) / 26.0;
      vec3 c = mix(uColLow, uColMid, smoothstep(0.02, 0.34, q));
      c = mix(c, uColHigh, smoothstep(0.32, 0.70, q));
      c = mix(c, uColPeak, smoothstep(0.68, 0.95, q));
      c *= 0.80 + 0.20 * mod(bi, 2.0);
      float g = min(fract(e), 1.0 - fract(e));
      float w = fwidth(e);
      float line = 1.0 - smoothstep(w * 0.6, w * 2.2, g);
      // Solid fill with only a faint seam at each step (no bright hairlines,
      // so bands read as stepped tones rather than contours).
      gl_FragColor = vec4(c * vLit * (0.86 + 0.14 * line), vAlpha);
    } else if (uMode > 0.5) {
      // Contour lines at fixed elevation steps, faint fill between.
      float e = vElev * 26.0;
      float g = min(fract(e), 1.0 - fract(e));
      float w = fwidth(e);
      float line = 1.0 - smoothstep(w * 0.6, w * 2.2, g);
      gl_FragColor = vec4(vColor * (0.35 + 0.65 * line), vAlpha * (0.16 + 0.84 * line));
    } else {
      gl_FragColor = vec4(vColor, vAlpha);
    }
  }
`;

const solidMaterial = new THREE.ShaderMaterial({
  transparent: true,
  side: THREE.DoubleSide,
  uniforms: surfaceUniforms,
  vertexShader: surfaceVertexShader,
  fragmentShader: surfaceFragmentShader,
});

// Depth-only fill of the same heightfield, drawn under the lidar dots so the
// point cloud reads as solid mountains: the mesh writes depth and no colour,
// and the points discard wherever a nearer ridge has already been filled.
// Shifted a touch below the ground so ground returns sitting on the surface
// still pass the depth test.
const occluderMaterial = new THREE.MeshBasicMaterial({
  colorWrite: false,
  depthWrite: true,
  depthTest: true,
  side: THREE.FrontSide,
});

const wireMaterial = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  wireframe: true,
  side: THREE.DoubleSide,
  uniforms: surfaceUniforms,
  vertexShader: surfaceVertexShader,
  fragmentShader: surfaceFragmentShader,
});

let surface = 'dots';

// Chosen surface survives reloads (localStorage); anything unknown falls back to dots.
const SURFACE_KEY = 'pf-surface';
const SURFACE_NAMES = ['solid', 'wire', 'facet', 'dots', 'canopy', 'echo', 'contour', 'bands', 'slope'];

// How each surface draws. `kind` selects what geometry is shown: 'dots' is the
// lidar point cloud, 'fine' the filled mesh, 'wire' the sparse cage, 'facet'
// the flat-shaded triangle mesh. `mode` is the mesh shader mode, `pointMode`
// the point shader mode.
const SURFACE_KIND = {
  solid: 'fine',
  wire: 'wire',
  facet: 'facet',
  dots: 'dots',
  canopy: 'dots',
  echo: 'dots',
  contour: 'fine',
  bands: 'fine',
  slope: 'fine',
};
const SURFACE_MODE = { solid: 0, wire: 0, facet: 0, contour: 1, bands: 2, slope: 3 };
const POINT_MODE = { dots: 0, canopy: 1, echo: 2 };

function savedSurface() {
  try {
    const s = localStorage.getItem(SURFACE_KEY);
    return SURFACE_NAMES.includes(s) ? s : 'dots';
  } catch {
    return 'dots';
  }
}

// Point-grid steps per quad edge for each mesh kind: the solid/contour/bands
// fill uses the finer grid, the wireframe view a sparser one (half the rows
// and columns) so its cage reads as structure instead of a solid hatch, and
// facets one step coarser still to keep the triangle count down.
const SURFACE_GRID = { fine: 2, wire: 4, facet: 3 };

// Streamed chunks: each entry is one THREE.Points spanning chunkLen in z,
// plus lazily built THREE.Mesh objects (one per mesh kind) used by the
// non-dot surface styles.
// Chunk k covers z in [startZ - (k+1)*chunkLen, startZ - k*chunkLen).
const chunks = new Map();
let totalPoints = 0;

// Flat-shaded copy of a surface mesh: drop the index and give every triangle
// its own face normal so the shader lights each facet as a plane.
function facetGeometry(geometry) {
  const flat = geometry.toNonIndexed();
  flat.computeVertexNormals();
  geometry.dispose();
  return flat;
}

function applySurface(ch) {
  if (!ch.meshes) ch.meshes = {};
  const kind = SURFACE_KIND[surface];
  if (kind === 'dots') {
    if (!ch.occluder) {
      const { geometry } = buildSurfaceMesh(heightAt, ch.k, FLIGHT.startZ, SURFACE_GRID.fine);
      const mesh = new THREE.Mesh(geometry, occluderMaterial);
      mesh.frustumCulled = false;
      mesh.position.y = -0.6;
      mesh.renderOrder = -1;
      scene.add(mesh);
      ch.occluder = mesh;
    }
    ch.occluder.visible = true;
    ch.points.visible = true;
    for (const mesh of Object.values(ch.meshes)) mesh.visible = false;
    return;
  }
  if (ch.occluder) ch.occluder.visible = false;
  if (!ch.meshes[kind]) {
    let { geometry } = buildSurfaceMesh(heightAt, ch.k, FLIGHT.startZ, SURFACE_GRID[kind]);
    if (kind === 'facet') geometry = facetGeometry(geometry);
    const mesh = new THREE.Mesh(geometry, kind === 'wire' ? wireMaterial : solidMaterial);
    mesh.frustumCulled = false;
    mesh.visible = false;
    scene.add(mesh);
    ch.meshes[kind] = mesh;
  }
  for (const [key, mesh] of Object.entries(ch.meshes)) {
    mesh.material = key === 'wire' ? wireMaterial : solidMaterial;
    mesh.visible = key === kind;
  }
  ch.points.visible = false;
}

function setSurface(name) {
  if (!SURFACE_NAMES.includes(name)) name = 'dots';
  surface = name;
  try {
    localStorage.setItem(SURFACE_KEY, name);
  } catch {
    // private mode or storage disabled: selection just won't persist
  }
  surfaceUniforms.uMode.value = SURFACE_MODE[name] ?? 0;
  material.uniforms.uPointMode.value = POINT_MODE[name] ?? 0;
  for (const ch of chunks.values()) applySurface(ch);
  for (const btn of document.querySelectorAll('[data-surface]')) {
    const on = btn.dataset.surface === name;
    btn.classList.toggle('on', on);
    btn.setAttribute('aria-pressed', String(on));
  }
}

// Per-point canopy depth as a 0..1 fraction of the tallest tree, for the
// 'lidar canopy' colour ramp. A point above the bare-earth heightfield is a
// return off a tree top; ground returns sit at zero.
const CANOPY_SPAN = WORLD.canopyMax / WORLD.metresPerUnit;
function addCanopyAttribute(geometry) {
  const pos = geometry.getAttribute('position');
  const canopy = new Float32Array(pos.count);
  for (let i = 0; i < pos.count; i++) {
    const above = pos.getY(i) - heightAt(pos.getX(i), pos.getZ(i));
    canopy[i] = Math.min(1, Math.max(0, above / CANOPY_SPAN));
  }
  geometry.setAttribute('aCanopy', new THREE.BufferAttribute(canopy, 1));
}

function addChunk(k) {
  const { geometry, count } = buildChunk(heightAt, SEED, k, FLIGHT.startZ);
  addCanopyAttribute(geometry);
  const points = new THREE.Points(geometry, material);
  points.frustumCulled = false;
  scene.add(points);
  const ch = { k, points, geometry, count, meshes: {}, occluder: null };
  chunks.set(k, ch);
  totalPoints += count;
  applySurface(ch);
}

function removeChunk(k) {
  const ch = chunks.get(k);
  if (!ch) return;
  scene.remove(ch.points);
  ch.geometry.dispose();
  if (ch.occluder) {
    scene.remove(ch.occluder);
    ch.occluder.geometry.dispose();
  }
  for (const mesh of Object.values(ch.meshes)) {
    scene.remove(mesh);
    mesh.geometry.dispose();
  }
  totalPoints -= ch.count;
  chunks.delete(k);
}

function ensureChunks() {
  if (!renderer) return;
  const travelled = FLIGHT.startZ - state.camZ;
  const k0 = Math.max(0, Math.floor(travelled / WORLD.chunkLen));
  const lo = Math.max(0, k0 - WORLD.lookBehind);
  const hi = k0 + WORLD.lookAhead;
  for (let k = lo; k <= hi; k++) {
    if (!chunks.has(k)) addChunk(k);
  }
  // Build the next chunk early, halfway through the current one, so the
  // generation cost never lands in the same frame as a chunk swap.
  const frac = (travelled % WORLD.chunkLen) / WORLD.chunkLen;
  if (frac > 0.5 && !chunks.has(hi + 1)) addChunk(hi + 1);
  for (const k of [...chunks.keys()]) {
    if (k < lo || k > hi + 1) removeChunk(k);
  }
}

// ---------------------------------------------------------------- sizing
function resize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  if (renderer) {
    const pr = Math.min(window.devicePixelRatio || 1, 1.75);
    renderer.setPixelRatio(pr);
    renderer.setSize(w, h, false);
    material.uniforms.uPixelRatio.value = pr;
    material.uniforms.uViewport.value.set(w * pr, h * pr);
  }
  const aspect = w / h;
  camera.aspect = aspect;
  // Portrait screens get a wider lens so the ridges still fill the frame.
  camera.fov = aspect < 0.85 ? 70 : aspect < 1.25 ? 60 : 52;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();

// ---------------------------------------------------------------- camera flight
function terrainAlong(x, z) {
  let max = -Infinity;
  let sum = 0;
  for (const d of FLIGHT.lookAhead) {
    // lookAhead steps travel along the flight heading (toward -Z, slightly -X)
    const h = heightAt(x - d * 0.18, z - d);
    if (h > max) max = h;
    sum += h;
  }
  return max * 0.72 + (sum / FLIGHT.lookAhead.length) * 0.28;
}

function flightPose(t, z) {
  const x = FLIGHT.baseX + Math.sin(t * FLIGHT.xWanderRate) * FLIGHT.xWander;
  return { x, ground: terrainAlong(x, z) };
}

function applyCamera(dt) {
  const t = state.t;

  // advance down the ridge, slower when the tab is throttled; at the south
  // end of the strip dip to ink, jump back to the north end and carry on.
  if (state.wrapping) {
    state.wrapT += dt;
    if (state.wrapT > 1.25) {
      state.camZ = FLIGHT.startZ;
      state.altReady = false;
      for (const k of [...chunks.keys()]) removeChunk(k);
      stage.classList.remove('loop-fade');
      state.wrapping = false;
    }
  } else {
    state.camZ -= FLIGHT.speed * dt;
    if (state.camZ <= FLIGHT_END_Z + 60) {
      state.wrapping = true;
      state.wrapT = 0;
      stage.classList.add('loop-fade');
    }
  }
  ensureChunks();

  const pose = flightPose(t, state.camZ);
  state.camX = pose.x;
  const targetY = pose.ground + FLIGHT.altitude;

  if (!state.altReady) {
    state.camY = targetY;
    state.altReady = true;
  } else {
    state.camY += (targetY - state.camY) * Math.min(1, dt * 1.1);
  }

  // slow drone bob
  const bob = Math.sin(t * 0.55) * 1.4 + Math.sin(t * 0.23 + 1.2) * 1.0;

  camera.position.set(state.camX, state.camY + bob, state.camZ);

  // Tilted right and toward the viewer: the deck leans off to the right,
  // the nose is pushed down so the surface rises up at the camera.
  const yaw = 0.19 + Math.sin(t * 0.052) * 0.05;
  const pitch = -0.34 + Math.sin(t * 0.041 + 1.1) * 0.018;
  const roll = 0.062 + Math.sin(t * 0.047 + 2.4) * 0.012;

  camera.rotation.set(pitch, yaw, roll);

  material.uniforms.uTime.value = t;
  material.uniforms.uScanZ.value = state.camZ - 235;
  surfaceUniforms.uScanZ.value = state.camZ - 235;
}

// ---------------------------------------------------------------- loop
const clock = new THREE.Clock();

function frame() {
  const dt = Math.min(clock.getDelta(), 0.05);
  if (!reduceMotion) state.t += dt;
  applyCamera(dt);
  if (renderer) renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

// place the camera at a good altitude and generate the first chunks before
// the loop starts; the lidar field loads first
async function init() {
  try {
    heightAt = await loadTerrain('./data/');
  } catch (err) {
    window.__errors.push('lidar: ' + err.message);
    stage.classList.add('no-webgl');
    return;
  }
  const pose = flightPose(0, state.camZ);
  state.camX = pose.x;
  state.camY = pose.ground + FLIGHT.altitude;
  state.altReady = true;
  ensureChunks();
  document.body.classList.add('ready');
  requestAnimationFrame(frame);
}
init();

// ---------------------------------------------------------------- placeholders
for (const el of document.querySelectorAll('[data-placeholder]')) {
  el.addEventListener('click', (e) => e.preventDefault());
}

// ---------------------------------------------------------------- surface menu (temporary)
const surfacesEl = document.querySelector('.surfaces');
const surfacesToggle = document.querySelector('.surfaces-toggle');
function setSurfacesOpen(open) {
  surfacesEl.classList.toggle('open', open);
  surfacesToggle.setAttribute('aria-expanded', String(open));
}
surfacesToggle.addEventListener('click', () => {
  setSurfacesOpen(!surfacesEl.classList.contains('open'));
});
for (const btn of document.querySelectorAll('[data-surface]')) {
  btn.addEventListener('click', () => setSurface(btn.dataset.surface));
}
// The menu stays open across picks; only the toggle or a click outside closes it.
document.addEventListener('pointerdown', (e) => {
  if (!surfacesEl.classList.contains('open')) return;
  if (surfacesEl.contains(e.target)) return;
  setSurfacesOpen(false);
});
setSurface(savedSurface());

// ---------------------------------------------------------------- debug hooks
window.__pf = {
  state,
  camera,
  renderer,
  setSurface,
  seed: SEED,
  get heightAt() {
    return heightAt;
  },
  chunks,
  counts() {
    return {
      seed: SEED,
      chunks: chunks.size,
      chunkKeys: [...chunks.keys()].sort((a, b) => a - b),
      points: totalPoints,
      calls: renderer ? renderer.info.render.calls : 0,
      triangles: renderer ? renderer.info.render.triangles : 0,
      errors: window.__errors,
    };
  },
  telemetry() {
    return {
      x: state.camX,
      y: state.camY,
      z: state.camZ,
      fov: camera.fov,
      yaw: camera.rotation.y,
      pitch: camera.rotation.x,
      roll: camera.rotation.z,
    };
  },
};
