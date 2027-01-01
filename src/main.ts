// Pisgah Foundry landing hero: a lidar point cloud of the Mount Pisgah ridge in
// North Carolina, flown by a drone at a slow, steady cruise. Heights and
// canopy are baked from real USGS lidar (see src/terrain.ts and
// tools/lidar-bake.py); chunks are built ahead of the drone and dropped behind
// it, and the flight turns around at the south end of the strip.

import * as THREE from 'three';
import './style.css';
import {
  buildChunk,
  buildSurfaceMesh,
  loadTerrain,
  WORLD,
  FLIGHT_START_Z,
  FLIGHT_END_Z,
  type HeightField,
} from './terrain';

type MeshKind = 'fine' | 'wire' | 'facet';
type SurfaceKind = MeshKind | 'dots';
const SURFACE_NAMES = ['solid', 'wire', 'facet', 'dots', 'canopy', 'echo', 'contour', 'bands', 'slope'] as const;
type SurfaceName = (typeof SURFACE_NAMES)[number];

interface Chunk {
  k: number;
  points: THREE.Points;
  geometry: THREE.BufferGeometry;
  count: number;
  meshes: Partial<Record<MeshKind, THREE.Mesh>>;
  occluder: THREE.Mesh | null;
  bornAt: number; // performance.now() in seconds when the chunk streamed in; drives its fade-in
}

// A streamed-in chunk fades up over this long instead of popping in whole. The
// fade runs in the shaders from a per-vertex aBirth attribute and the shared
// uNow clock: all chunks share one material, and three.js only uploads
// material uniforms when the material changes, so a per-chunk uniform (set in
// onBeforeRender) would apply the first-drawn chunk's value to every chunk.
const CHUNK_FADE_S = 2.2;

interface PfCounts {
  seed: number;
  chunks: number;
  chunkKeys: number[];
  points: number;
  calls: number;
  triangles: number;
  errors: string[];
}

interface PfTelemetry {
  x: number;
  y: number;
  z: number;
  fov: number;
  yaw: number;
  pitch: number;
  roll: number;
}

interface PfDebug {
  state: typeof state;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer | undefined;
  setSurface: (name: string | undefined) => void;
  seed: number;
  readonly heightAt: HeightField | null;
  readonly sizeScale: number;
  readonly scrollProgress: number;
  readonly rush: number;
  readonly sun: number;
  chunks: Map<number, Chunk>;
  counts(): PfCounts;
  telemetry(): PfTelemetry;
}

declare global {
  interface Window {
    __errors: string[];
    __pf: PfDebug;
  }
}

function required<T extends Element>(selector: string): T {
  const node = document.querySelector<T>(selector);
  if (!node) throw new Error(`missing required element: ${selector}`);
  return node;
}

const canvas = required<HTMLCanvasElement>('#scene');
const stage = required<HTMLElement>('#stage');

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// The terrain is fixed real lidar; the seed only jitters the point lattice,
// so ?seed=<n> gives a different scatter over the same mountains.
const seedParam = parseInt(new URLSearchParams(location.search).get('seed') ?? '', 10);
const SEED = Number.isFinite(seedParam) ? seedParam >>> 0 : 1735;
let heightAt: HeightField | null = null;

let renderer: THREE.WebGLRenderer | undefined;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
} catch (err) {
  window.__errors.push('webgl: ' + (err instanceof Error ? err.message : String(err)));
  stage.classList.add('no-webgl');
}

const scene = new THREE.Scene();
const INK = new THREE.Color('#0b1310');
// Sun-warmed backdrop the ink shifts toward as the scroll suns the ridge.
const SUN_INK = new THREE.Color('#1a1509');
// Own colour instance: readScroll lerps scene.background between INK and
// SUN_INK, and scene.background must not alias INK or the base colour drifts.
scene.background = INK.clone();

const camera = new THREE.PerspectiveCamera(52, window.innerWidth / window.innerHeight, 1, 6000);
camera.rotation.order = 'YXZ';

// ---------------------------------------------------------------- flight state
const FLIGHT = {
  startZ: FLIGHT_START_Z,
  baseX: 40,
  xWanderRate: 0.046,
  lookAhead: [0, 70, 150, 240, 340, 450],
};

// Camera dials (temporary): the base pose the flight adds its gentle wobble
// to, plus lens, altitude, cruise speed, lateral wander and bob amount. The
// menu to the left of depth edits these; the flight reads them every frame.
type CameraKey = 'yaw' | 'pitch' | 'roll' | 'fov' | 'altitude' | 'speed' | 'wander' | 'bob' | 'whoosh' | 'ramp';
const CAMERA_DEFAULTS: Record<CameraKey, number> = {
  yaw: 0.19, pitch: -0.34, roll: 0.062, fov: 52,
  altitude: 94, speed: 6.2, wander: 26, bob: 1,
  whoosh: 14, ramp: 1.7,
};
const cam: Record<CameraKey, number> = { ...CAMERA_DEFAULTS };

const state = {
  t: 0,
  camZ: FLIGHT.startZ,
  camX: FLIGHT.baseX,
  camY: 400,
  altReady: false,
  wrapping: false, // true while the hero dips to ink at the south end
  wrapT: 0,
};

// Scroll whoosh: scrolling down adds to a target (0..1) that eases up over
// about half a second and then decays away, so the flight swells into a
// faster surge and settles back to the cruise instead of jumping to speed.
const RUSH = {
  impulse: 0, // eased output, follows target; multiplies speed and lens
  target: 0, // set by scroll steps, decays on its own
  // The whoosh and whoosh ramp sliders in the camera panel write these.
  maxBoost: CAMERA_DEFAULTS.whoosh, // speed multiplier at full impulse, on top of the cruise
  gain: 2.2, // target added per unit of scroll progress
  rise: CAMERA_DEFAULTS.ramp, // per-second ease toward the target (the whoosh ramp)
  decay: 0.9, // per-second exponential decay of the target
  fovKick: 8, // degrees added at full impulse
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
    // 1080p screens run at DPR 1, where a 2 px point lattice sits at the pixel
    // grid's Nyquist limit and beats into moire. Rendering at 1.5x and letting
    // the browser downsample the canvas removes that beat; hi-DPI displays
    // already have the samples and stay capped at 1.75.
    uPixelRatio: { value: Math.min(Math.max(window.devicePixelRatio || 1, 1.5), 1.75) },
    uViewport: { value: new THREE.Vector2(1, 1) },
    uStep: { value: WORLD.step },
    uScanZ: { value: state.camZ - 235 },
    uPointMode: { value: 0 }, // 0 elevation dots, 1 canopy depth, 2 raw echo
    uNearFade: { value: new THREE.Vector2(93, 429) }, // x..y world units, alpha ramps in
    uFarFade: { value: new THREE.Vector2(2460, 4170) }, // x..y world units, alpha ramps out
    uSizeGain: { value: 980 }, // dot size at distance: aSize * gain / dist
    uSizeMin: { value: 2.5 }, // smallest dot, px before pixel ratio
    uSizeMax: { value: 10.5 }, // largest dot, px before pixel ratio
    uSizeNear: { value: 237.0 }, // closest distance the perspective size ramps to
    // Final size multiplier by screen size: dots are constant in CSS pixels, so
    // the tuned desktop sizes read chunky on a phone. resize() sets it.
    uSizeScale: { value: 1 },
    uColLow: { value: new THREE.Color('#2d6b57') },
    uColMid: { value: new THREE.Color('#558a68') },
    uColHigh: { value: new THREE.Color('#9cb987') },
    uColPeak: { value: new THREE.Color('#e2e8c9') },
    uColScan: { value: new THREE.Color('#f6e8ba') },
    uColEcho: { value: new THREE.Color('#d9dfcb') },
    // Sun cast 0..1, driven by page scroll: warms and saturates the dots.
    uSun: { value: 0 },
    // Wall-clock seconds for the per-chunk fade-in (aBirth attribute), so it
    // keeps running even when the flight is frozen (prefers-reduced-motion).
    uNow: { value: 0 },
  },
  vertexShader: /* glsl */ `
    uniform float uTime;
    uniform float uPixelRatio;
    uniform vec2 uViewport;
    uniform float uStep;
    uniform float uScanZ;
    uniform float uPointMode;
    uniform vec2 uNearFade;
    uniform vec2 uFarFade;
    uniform float uSizeGain;
    uniform float uSizeMin;
    uniform float uSizeMax;
    uniform float uSizeNear;
    uniform float uSizeScale;
    uniform vec3 uColLow;
    uniform vec3 uColMid;
    uniform vec3 uColHigh;
    uniform vec3 uColPeak;
    uniform vec3 uColScan;
    uniform vec3 uColEcho;
    uniform float uSun;
    uniform float uNow;

    attribute float aSize;
    attribute float aBirth;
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
      // 0.95 trims overall density by 5%.
      float keep = clamp(cellPx / 2.4, 0.45, 1.0) * 0.95;
      float hash = fract(sin(dot(position.xz, vec2(12.9898, 78.233))) * 43758.5453);
      if (hash > keep) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }

      // LiDAR returns are small: a couple of pixels far out, soft discs up close.
      // Raw echo mode shrinks them to pinpoint returns.
      float size = aSize * uPixelRatio * (uSizeGain / max(dist, uSizeNear));
      if (uPointMode > 1.5) size *= 0.72;
      gl_PointSize = clamp(size, uSizeMin * uPixelRatio, uSizeMax * uPixelRatio) * uSizeScale;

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

      // Sun cast (uSun 0..1, driven by page scroll): the ridge walks into
      // late-day mountain light. Base colour first gains saturation and
      // exposure, then shifts toward a real-ridge palette keyed on local
      // relief (aTone) and height (aElev): cool blue in the hollows, pine
      // green on the flanks, sunlit meadow lime on the benches, golden amber
      // on the crests and alpenglow rose on the highest summits.
      float sunLit = smoothstep(0.18, 0.92, aTone);
      float summit = smoothstep(0.52, 0.95, aElev);
      vec3 cBlue = vec3(0.12, 0.30, 0.52);
      vec3 cPine = vec3(0.10, 0.46, 0.20);
      vec3 cLime = vec3(0.58, 0.74, 0.18);
      vec3 cAmber = vec3(1.00, 0.68, 0.20);
      vec3 cRose = vec3(1.00, 0.40, 0.42);
      vec3 mtn = mix(cBlue, cPine, smoothstep(0.0, 0.30, aTone));
      mtn = mix(mtn, cLime, smoothstep(0.25, 0.62, aTone) * (1.0 - 0.6 * summit));
      mtn = mix(mtn, cAmber, smoothstep(0.55, 0.88, aTone));
      mtn = mix(mtn, cRose, summit * sunLit * 0.85);
      float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
      vec3 vivid = mix(vec3(lum), c, 1.0 + 1.15 * uSun);
      vivid *= 1.0 + 0.35 * uSun;
      c = mix(vivid, mtn, uSun * 0.82) + cAmber * uSun * 0.10 * sunLit;

      // Calm shimmer, never a flicker.
      float tw = 0.9 + 0.1 * sin(uTime * 0.55 + aRand * 6.2831);

      float farFade = 1.0 - smoothstep(uFarFade.x, uFarFade.y, dist);
      float nearFade = smoothstep(uNearFade.x, uNearFade.y, dist);
      vAlpha = farFade * nearFade * tw * (0.72 + 0.28 * aTone);
      vColor = c * (1.0 + scan * 0.7) * mix(0.75, 1.0, uSun);
      // Thinned points carry the weight of the ones they stand in for.
      float comp = clamp(1.0 / max(keep, 0.125), 1.0, 8.0);
      // Fade a freshly streamed chunk up over CHUNK_FADE_S instead of popping in.
      float born = smoothstep(0.0, ${CHUNK_FADE_S.toFixed(1)}, uNow - aBirth);
      // Sunlit dots read a little stronger alongside their brighter colour.
      vAlpha = clamp((vAlpha + scan * 0.22) * comp * (1.0 + 0.25 * uSun), 0.0, 1.0) * born;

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
  uSun: { value: 0 },
  uNow: { value: 0 },
};

const surfaceVertexShader = /* glsl */ `
  uniform float uScanZ;
  uniform vec3 uColLow;
  uniform vec3 uColMid;
  uniform vec3 uColHigh;
  uniform vec3 uColPeak;
  uniform vec3 uColScan;
  uniform float uSun;
  uniform float uNow;

  attribute float aElev;
  attribute float aTone;
  attribute float aBirth;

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
    // Sun cast (uSun): the same real-ridge palette as the lidar dots — blue
    // hollows, pine flanks, meadow lime, amber crests, rose summits — mixed
    // in over the lit colour and shaded by a warm sun key from upper right.
    float sunLit = smoothstep(0.18, 0.92, aTone);
    float summit = smoothstep(0.52, 0.95, aElev);
    vec3 mBlue = vec3(0.12, 0.30, 0.52);
    vec3 mPine = vec3(0.10, 0.46, 0.20);
    vec3 mLime = vec3(0.58, 0.74, 0.18);
    vec3 mAmber = vec3(1.00, 0.68, 0.20);
    vec3 mRose = vec3(1.00, 0.40, 0.42);
    vec3 mtn = mix(mBlue, mPine, smoothstep(0.0, 0.30, aTone));
    mtn = mix(mtn, mLime, smoothstep(0.25, 0.62, aTone) * (1.0 - 0.6 * summit));
    mtn = mix(mtn, mAmber, smoothstep(0.55, 0.88, aTone));
    mtn = mix(mtn, mRose, summit * sunLit * 0.85);
    float sunSide = clamp(dot(n, normalize(vec3(0.42, 0.58, -0.70))), 0.0, 1.0);
    mtn *= 0.50 + 0.85 * sunSide;
    vColor = mix(c * vLit, mtn, uSun * 0.80) + mAmber * uSun * 0.06;
    vElev = aElev;
    // Steepness from the shading normal: 0 on flat ground, rising with slope.
    vSlope = 1.0 - clamp(n.y, 0.0, 1.0);
    vAlpha = (1.0 - smoothstep(1100.0, 2500.0, dist)) * smoothstep(8.0, 42.0, dist) * smoothstep(0.0, ${CHUNK_FADE_S.toFixed(1)}, uNow - aBirth);
    gl_Position = projectionMatrix * mv;
  }
`;

const surfaceFragmentShader = /* glsl */ `
  uniform float uMode;
  uniform vec3 uColLow;
  uniform vec3 uColMid;
  uniform vec3 uColHigh;
  uniform vec3 uColPeak;
  uniform float uSun;

  varying vec3 vColor;
  varying float vAlpha;
  varying float vElev;
  varying float vLit;
  varying float vSlope;

  // Sun grade for the mesh views: the ridge palette is mixed in per vertex
  // over in the vertex shader; this only lifts saturation and exposure and
  // adds a faint golden cast (not a heavy tint, which would flatten the
  // palette back to one colour).
  vec3 sunGrade(vec3 c, float sun) {
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    vec3 vivid = mix(vec3(lum), c, 1.0 + 0.9 * sun);
    vivid *= 1.0 + 0.22 * sun;
    return vivid + vec3(1.0, 0.72, 0.30) * sun * 0.05;
  }

  void main() {
    if (uMode > 2.5) {
      // Slope shading: dark flats, pale steep faces. Terrain gradients are
      // gentle (steepness tops out near 0.27), so the ramp is tuned to that.
      vec3 c = mix(vec3(0.09, 0.14, 0.11), vec3(0.86, 0.90, 0.78), smoothstep(0.012, 0.20, vSlope));
      gl_FragColor = vec4(sunGrade(c * vLit, uSun), vAlpha);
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
      gl_FragColor = vec4(sunGrade(c * vLit * (0.86 + 0.14 * line), uSun), vAlpha);
    } else if (uMode > 0.5) {
      // Contour lines at fixed elevation steps, faint fill between.
      float e = vElev * 26.0;
      float g = min(fract(e), 1.0 - fract(e));
      float w = fwidth(e);
      float line = 1.0 - smoothstep(w * 0.6, w * 2.2, g);
      gl_FragColor = vec4(sunGrade(vColor * (0.35 + 0.65 * line), uSun), vAlpha * (0.16 + 0.84 * line));
    } else {
      gl_FragColor = vec4(sunGrade(vColor, uSun), vAlpha);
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

const SURFACE_DEFAULT: SurfaceName = 'echo';
let surface: SurfaceName = SURFACE_DEFAULT;

// Chosen surface survives reloads (localStorage); anything unknown falls back to the default.
const SURFACE_KEY = 'pf-surface';

// How each surface draws. `kind` selects what geometry is shown: 'dots' is the
// lidar point cloud, 'fine' the filled mesh, 'wire' the sparse cage, 'facet'
// the flat-shaded triangle mesh. `mode` is the mesh shader mode, `pointMode`
// the point shader mode.
const SURFACE_KIND: Record<SurfaceName, SurfaceKind> = {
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
const SURFACE_MODE: Partial<Record<SurfaceName, number>> = {
  solid: 0,
  wire: 0,
  facet: 0,
  contour: 1,
  bands: 2,
  slope: 3,
};
const POINT_MODE: Partial<Record<SurfaceName, number>> = { dots: 0, canopy: 1, echo: 2 };

function isSurfaceName(value: string | null | undefined): value is SurfaceName {
  return value != null && (SURFACE_NAMES as readonly string[]).includes(value);
}

function savedSurface(): SurfaceName {
  try {
    const s = localStorage.getItem(SURFACE_KEY);
    return isSurfaceName(s) ? s : SURFACE_DEFAULT;
  } catch {
    return SURFACE_DEFAULT;
  }
}

// Point-grid steps per quad edge for each mesh kind: the solid/contour/bands
// fill uses the finer grid, the wireframe view a sparser one (half the rows
// and columns) so its cage reads as structure instead of a solid hatch, and
// facets one step coarser still to keep the triangle count down.
const SURFACE_GRID: Record<MeshKind, number> = { fine: 2, wire: 4, facet: 3 };

// Streamed chunks: each entry is one THREE.Points spanning chunkLen in z,
// plus lazily built THREE.Mesh objects (one per mesh kind) used by the
// non-dot surface styles.
// Chunk k covers z in [startZ - (k+1)*chunkLen, startZ - k*chunkLen).
const chunks = new Map<number, Chunk>();
let totalPoints = 0;

// Flat-shaded copy of a surface mesh: drop the index and give every triangle
// its own face normal so the shader lights each facet as a plane.
function facetGeometry(geometry: THREE.BufferGeometry): THREE.BufferGeometry {
  const flat = geometry.toNonIndexed();
  flat.computeVertexNormals();
  geometry.dispose();
  return flat;
}

function applySurface(ch: Chunk): void {
  const h = heightAt;
  if (!h) return;
  const kind = SURFACE_KIND[surface];
  if (kind === 'dots') {
    if (!ch.occluder) {
      const { geometry } = buildSurfaceMesh(h, ch.k, FLIGHT.startZ, SURFACE_GRID.fine);
      const mesh = new THREE.Mesh(geometry, occluderMaterial);
      mesh.frustumCulled = false;
      mesh.position.y = -0.6;
      mesh.renderOrder = -1;
      scene.add(mesh);
      ch.occluder = mesh;
    }
    ch.occluder.visible = true;
    ch.points.visible = true;
    for (const key of Object.keys(ch.meshes) as MeshKind[]) {
      const mesh = ch.meshes[key];
      if (mesh) mesh.visible = false;
    }
    return;
  }
  if (ch.occluder) ch.occluder.visible = false;
  if (!ch.meshes[kind]) {
    let { geometry } = buildSurfaceMesh(h, ch.k, FLIGHT.startZ, SURFACE_GRID[kind]);
    if (kind === 'facet') geometry = facetGeometry(geometry);
    const mesh = new THREE.Mesh(geometry, kind === 'wire' ? wireMaterial : solidMaterial);
    mesh.frustumCulled = false;
    mesh.visible = false;
    // Same fade-in as the chunk's dots: the shared surface material reads
    // aBirth per vertex against the uNow clock.
    const vertexCount = geometry.getAttribute('position').count;
    geometry.setAttribute('aBirth', new THREE.BufferAttribute(new Float32Array(vertexCount).fill(ch.bornAt), 1));
    scene.add(mesh);
    ch.meshes[kind] = mesh;
  }
  for (const key of Object.keys(ch.meshes) as MeshKind[]) {
    const mesh = ch.meshes[key];
    if (!mesh) continue;
    mesh.material = key === 'wire' ? wireMaterial : solidMaterial;
    mesh.visible = key === kind;
  }
  ch.points.visible = false;
}

function setSurface(name: string | undefined): void {
  const next: SurfaceName = isSurfaceName(name) ? name : SURFACE_DEFAULT;
  surface = next;
  try {
    localStorage.setItem(SURFACE_KEY, next);
  } catch {
    // private mode or storage disabled: selection just won't persist
  }
  surfaceUniforms.uMode.value = SURFACE_MODE[next] ?? 0;
  material.uniforms.uPointMode.value = POINT_MODE[next] ?? 0;
  for (const ch of chunks.values()) applySurface(ch);
  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-surface]')) {
    const on = btn.dataset.surface === next;
    btn.classList.toggle('on', on);
    btn.setAttribute('aria-pressed', String(on));
  }
}

// Per-point canopy depth as a 0..1 fraction of the tallest tree, for the
// 'lidar canopy' colour ramp. A point above the bare-earth heightfield is a
// return off a tree top; ground returns sit at zero.
const CANOPY_SPAN = WORLD.canopyMax / WORLD.metresPerUnit;
function addCanopyAttribute(geometry: THREE.BufferGeometry, h: HeightField): void {
  const pos = geometry.getAttribute('position');
  const canopy = new Float32Array(pos.count);
  for (let i = 0; i < pos.count; i++) {
    const above = pos.getY(i) - h(pos.getX(i), pos.getZ(i));
    canopy[i] = Math.min(1, Math.max(0, above / CANOPY_SPAN));
  }
  geometry.setAttribute('aCanopy', new THREE.BufferAttribute(canopy, 1));
}

// Local-relief tone 0..1 per point, from the baked lidar B channel: the
// elevation ramp, the sun palette and the crest highlight all key on aTone.
function addToneAttribute(geometry: THREE.BufferGeometry, h: HeightField): void {
  const pos = geometry.getAttribute('position');
  const tone = new Float32Array(pos.count);
  for (let i = 0; i < pos.count; i++) {
    tone[i] = h.toneAt(pos.getX(i), pos.getZ(i));
  }
  geometry.setAttribute('aTone', new THREE.BufferAttribute(tone, 1));
}

function addChunk(k: number): void {
  const h = heightAt;
  if (!h) return;
  const { geometry, count } = buildChunk(h, SEED, k, FLIGHT.startZ);
  addCanopyAttribute(geometry, h);
  addToneAttribute(geometry, h);
  // Stream in gradually: the chunk fades up over CHUNK_FADE_S from its aBirth
  // timestamp instead of popping in whole (see CHUNK_FADE_S for why this is an
  // attribute and not a per-chunk uniform).
  const bornAt = performance.now() / 1000;
  geometry.setAttribute('aBirth', new THREE.BufferAttribute(new Float32Array(count).fill(bornAt), 1));
  const points = new THREE.Points(geometry, material);
  points.frustumCulled = false;
  scene.add(points);
  const ch: Chunk = { k, points, geometry, count, meshes: {}, occluder: null, bornAt };
  chunks.set(k, ch);
  totalPoints += count;
  applySurface(ch);
}

function removeChunk(k: number): void {
  const ch = chunks.get(k);
  if (!ch) return;
  scene.remove(ch.points);
  ch.geometry.dispose();
  if (ch.occluder) {
    scene.remove(ch.occluder);
    ch.occluder.geometry.dispose();
  }
  for (const key of Object.keys(ch.meshes) as MeshKind[]) {
    const mesh = ch.meshes[key];
    if (!mesh) continue;
    scene.remove(mesh);
    mesh.geometry.dispose();
  }
  totalPoints -= ch.count;
  chunks.delete(k);
}

function ensureChunks(): void {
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
// Size from the fixed #stage box (pinned to 100lvh in CSS), not from
// window.innerHeight: mobile browsers collapse their bottom bar on scroll and
// report a taller innerHeight mid-gesture, which would resize the canvas and
// slide the whole scene up the screen. The stage box only changes on a real
// layout change (rotation, desktop window resize).
let sizedW = 0;
let sizedH = 0;
function resize(): void {
  const w = stage.clientWidth;
  const h = stage.clientHeight;
  // Re-setting the canvas to the same size clears the drawing buffer for a
  // frame, so ignore no-op resizes (mobile chrome fires resize on every bar
  // collapse).
  if (w === sizedW && h === sizedH) return;
  sizedW = w;
  sizedH = h;
  if (renderer) {
    // Same 1.5x floor as the material uniform: supersample DPR-1 screens.
    const pr = Math.min(Math.max(window.devicePixelRatio || 1, 1.5), 1.75);
    renderer.setPixelRatio(pr);
    renderer.setSize(w, h, false);
    material.uniforms.uPixelRatio.value = pr;
    material.uniforms.uViewport.value.set(w * pr, h * pr);
    material.uniforms.uSizeScale.value = deviceDotScale(w, h);
  }
  camera.aspect = w / h;
  camera.fov = responsiveFov();
  camera.updateProjectionMatrix();
}

// Dot size multiplier keyed on the short side of the window, so orientation
// does not matter: 0.7 on phones (<=480), ramping to 1 by tablet width (768).
// Only phone-sized viewports shrink; laptops and desktops keep the tuned sizes.
// Sized by viewport, not user agent, and applied as a multiplier so the depth
// sliders keep their tuned proportions on every device.
const PHONE_DOT_SCALE = 0.7;

function deviceDotScale(w: number, h: number): number {
  const short = Math.min(w, h);
  if (short <= 480) return PHONE_DOT_SCALE;
  if (short >= 768) return 1;
  return PHONE_DOT_SCALE + ((short - 480) / (768 - 480)) * (1 - PHONE_DOT_SCALE);
}

// Portrait screens get a wider lens so the ridges still fill the frame; the
// camera menu's fov sets the landscape lens, the aspect adds the rest.
function responsiveFov(): number {
  const aspect = camera.aspect;
  return cam.fov + (aspect < 0.85 ? 18 : aspect < 1.25 ? 8 : 0);
}
window.addEventListener('resize', resize);
resize();

// ---------------------------------------------------------------- camera flight
function terrainAlong(x: number, z: number): number {
  const h = heightAt;
  if (!h) return 0;
  let max = -Infinity;
  let sum = 0;
  for (const d of FLIGHT.lookAhead) {
    // lookAhead steps travel along the flight heading (toward -Z, slightly -X)
    const y = h(x - d * 0.18, z - d);
    if (y > max) max = y;
    sum += y;
  }
  return max * 0.72 + (sum / FLIGHT.lookAhead.length) * 0.28;
}

function flightPose(t: number, z: number): { x: number; ground: number } {
  const x = FLIGHT.baseX + Math.sin(t * FLIGHT.xWanderRate) * cam.wander;
  return { x, ground: terrainAlong(x, z) };
}

function applyCamera(dt: number): void {
  const t = state.t;

  // Whoosh: the target decays on its own, the impulse eases toward it so the
  // speed swells in smoothly and fades back out to the cruise.
  RUSH.target *= Math.exp(-dt * RUSH.decay);
  RUSH.impulse += (RUSH.target - RUSH.impulse) * Math.min(1, dt * RUSH.rise);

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
    state.camZ -= cam.speed * dt * (1 + RUSH.maxBoost * RUSH.impulse);
    if (state.camZ <= FLIGHT_END_Z + 60) {
      state.wrapping = true;
      state.wrapT = 0;
      stage.classList.add('loop-fade');
    }
  }
  ensureChunks();

  const pose = flightPose(t, state.camZ);
  state.camX = pose.x;
  const targetY = pose.ground + cam.altitude;

  if (!state.altReady) {
    state.camY = targetY;
    state.altReady = true;
  } else {
    state.camY += (targetY - state.camY) * Math.min(1, dt * 1.1);
  }

  // slow drone bob
  const bob = (Math.sin(t * 0.55) * 1.4 + Math.sin(t * 0.23 + 1.2) * 1.0) * cam.bob;

  camera.position.set(state.camX, state.camY + bob, state.camZ);

  // Tilted right and toward the viewer: the deck leans off to the right,
  // the nose is pushed down so the surface rises up at the camera.
  const yaw = cam.yaw + Math.sin(t * 0.052) * 0.05;
  const pitch = cam.pitch + Math.sin(t * 0.041 + 1.1) * 0.018;
  const roll = cam.roll + Math.sin(t * 0.047 + 2.4) * 0.012;

  camera.rotation.set(pitch, yaw, roll);

  // Lens kick while rushing: the wider frame makes the surge read as speed.
  const fov = responsiveFov() + RUSH.fovKick * RUSH.impulse;
  if (Math.abs(camera.fov - fov) > 0.01) {
    camera.fov = fov;
    camera.updateProjectionMatrix();
  }

  material.uniforms.uTime.value = t;
  material.uniforms.uScanZ.value = state.camZ - 235;
  surfaceUniforms.uScanZ.value = state.camZ - 235;
}

// ---------------------------------------------------------------- scroll rush + sun cast
// The page scrolls through one transparent viewport over the fixed stage and
// then the contact panel. Scrolling down fires the camera rush impulse, walks
// the ridge into golden sunlight (uSun, locked to scroll progress), and the
// contact panel fades in over the second half.
const contactPanel = required<HTMLElement>('.contact-panel');
const sunGlow = required<HTMLElement>('.sun-glow');
let scrollP = 0;
let lastSun = -1;
function readScroll(): void {
  const max = Math.max(1, stage.clientHeight || window.innerHeight);
  const p = Math.min(1, Math.max(0, window.scrollY / max));
  if (p > scrollP && !reduceMotion) {
    RUSH.target = Math.min(1, RUSH.target + (p - scrollP) * RUSH.gain);
  }
  scrollP = p;
  // Sun cast: point and surface shaders grade toward golden sunlight, the
  // baked sun glow overlay fades in, and the backdrop warms with them.
  const sun = Math.round(p * 1000) / 1000;
  if (sun !== lastSun) {
    material.uniforms.uSun.value = sun;
    surfaceUniforms.uSun.value = sun;
    // Opacity set on the glow layer itself rather than a custom property on
    // #stage: a --sun change there invalidates the style of the whole stage
    // subtree (canvas, veil, header, dock) on every scroll event.
    sunGlow.style.opacity = String(sun);
    (scene.background as THREE.Color).copy(INK).lerp(SUN_INK, sun);
    lastSun = sun;
  }
  contactPanel.style.opacity = String(Math.min(1, Math.max(0, (p - 0.45) / 0.45)));
}
window.addEventListener('scroll', readScroll, { passive: true });
window.addEventListener('resize', readScroll);
readScroll();

// ---------------------------------------------------------------- loop
const clock = new THREE.Clock();

function frame(): void {
  const dt = Math.min(clock.getDelta(), 0.05);
  if (!reduceMotion) state.t += dt;
  // Wall clock for the per-chunk fade-in; same value for every chunk, so the
  // once-per-material uniform upload still covers all of them.
  const now = performance.now() / 1000;
  material.uniforms.uNow.value = now;
  surfaceUniforms.uNow.value = now;
  applyCamera(dt);
  if (renderer) renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

// place the camera at a good altitude and generate the first chunks before
// the loop starts; the lidar field loads first
async function init(): Promise<void> {
  try {
    heightAt = await loadTerrain('./data/');
  } catch (err) {
    window.__errors.push('lidar: ' + (err instanceof Error ? err.message : String(err)));
    stage.classList.add('no-webgl');
    return;
  }
  const pose = flightPose(0, state.camZ);
  state.camX = pose.x;
  state.camY = pose.ground + cam.altitude;
  state.altReady = true;
  ensureChunks();
  document.body.classList.add('ready');
  requestAnimationFrame(frame);
}
void init();

// ---------------------------------------------------------------- placeholders
for (const el of document.querySelectorAll<HTMLElement>('[data-placeholder]')) {
  el.addEventListener('click', (e) => e.preventDefault());
}

// ---------------------------------------------------------------- contact popovers
const contactEls = [...document.querySelectorAll<HTMLElement>('.contact')];

function setPopoverOpen(el: HTMLElement, open: boolean): void {
  const toggle = el.querySelector<HTMLButtonElement>('.icon-btn');
  const popover = el.querySelector<HTMLElement>('.popover');
  if (!toggle || !popover) return;
  popover.hidden = !open;
  toggle.setAttribute('aria-expanded', String(open));
}

for (const el of contactEls) {
  const toggle = el.querySelector<HTMLButtonElement>('.icon-btn');
  toggle?.addEventListener('click', () => {
    const open = toggle.getAttribute('aria-expanded') !== 'true';
    for (const other of contactEls) if (other !== el) setPopoverOpen(other, false);
    setPopoverOpen(el, open);
  });
}

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // fallback for non-secure contexts
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return ok;
  }
}

for (const btn of document.querySelectorAll<HTMLButtonElement>('.copy-btn')) {
  let resetTimer = 0;
  btn.addEventListener('click', async () => {
    const ok = await copyText(btn.dataset.copy ?? '');
    if (!ok) return;
    btn.classList.add('copied');
    window.clearTimeout(resetTimer);
    resetTimer = window.setTimeout(() => btn.classList.remove('copied'), 1200);
  });
}

// Close open popovers on outside click or Escape.
document.addEventListener('pointerdown', (e) => {
  const target = e.target as Node | null;
  for (const el of contactEls) {
    if (!el.contains(target)) setPopoverOpen(el, false);
  }
});
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Escape') return;
  for (const el of contactEls) setPopoverOpen(el, false);
});

// ---------------------------------------------------------------- camera menu (temporary)
// Sliders for the flight's base pose and motion, in the panel to the left of
// depth. Values are not persisted (reload returns to the flight defaults);
// reset returns to the flight defaults.
const CAMERA_KEYS: CameraKey[] = ['yaw', 'pitch', 'roll', 'fov', 'altitude', 'speed', 'wander', 'bob', 'whoosh', 'ramp'];
const CAMERA_RANGE: Record<CameraKey, [number, number]> = {
  yaw: [-1.2, 1.2],
  pitch: [-1.2, 0.4],
  roll: [-0.6, 0.6],
  fov: [25, 90],
  altitude: [10, 400],
  speed: [0, 30],
  wander: [0, 60],
  bob: [0, 3],
  whoosh: [0, 40],
  ramp: [0.3, 6],
};
const CAMERA_STEP: Record<CameraKey, number> = {
  yaw: 0.002, pitch: 0.002, roll: 0.002, fov: 1,
  altitude: 1, speed: 0.1, wander: 1, bob: 0.1,
  whoosh: 1, ramp: 0.1,
};

function applyCameraSettings(): void {
  for (const k of CAMERA_KEYS) {
    const [lo, hi] = CAMERA_RANGE[k];
    const step = CAMERA_STEP[k];
    const clamped = Math.min(hi, Math.max(lo, cam[k]));
    // snap to the slider step and trim float noise (0.19000000000000003).
    cam[k] = Number((Math.round(clamped / step) * step).toFixed(3));
  }
  // The whoosh sliders drive the scroll surge: peak speed boost and how fast
  // the impulse eases toward the scroll target (the whoosh ramp).
  RUSH.maxBoost = cam.whoosh;
  RUSH.rise = cam.ramp;
  camera.fov = responsiveFov();
  camera.updateProjectionMatrix();
  for (const input of document.querySelectorAll<HTMLInputElement>('[data-camera]')) {
    const k = input.dataset.camera as CameraKey;
    if (input.value !== String(cam[k])) input.value = String(cam[k]);
  }
  for (const out of document.querySelectorAll<HTMLElement>('[data-camera-val]')) {
    const k = out.dataset.cameraVal as CameraKey;
    out.textContent = String(cam[k]);
  }
}

const cameraEl = required<HTMLElement>('.camera');
const cameraToggle = required<HTMLButtonElement>('.camera-toggle');
const CAMERA_OPEN_KEY = 'pf-camera-open';
function setCameraOpen(open: boolean): void {
  cameraEl.classList.toggle('open', open);
  cameraToggle.setAttribute('aria-expanded', String(open));
  saveOpen(CAMERA_OPEN_KEY, open);
}
cameraToggle.addEventListener('click', () => setCameraOpen(!cameraEl.classList.contains('open')));
// Undo stack: one snapshot per slider gesture or button press, capped at 50.
const CAMERA_HISTORY_MAX = 50;
const cameraHistory: Record<CameraKey, number>[] = [];
const cameraUndo = required<HTMLButtonElement>('.camera-undo');
function syncCameraUndo(): void {
  cameraUndo.disabled = cameraHistory.length === 0;
}
function pushCameraHistory(snapshot: Record<CameraKey, number>): void {
  cameraHistory.push(snapshot);
  if (cameraHistory.length > CAMERA_HISTORY_MAX) cameraHistory.shift();
  syncCameraUndo();
}
// A drag fires many input events; only the first one of a gesture pushes.
let cameraGesture = false;
for (const input of document.querySelectorAll<HTMLInputElement>('[data-camera]')) {
  input.addEventListener('pointerdown', () => {
    cameraGesture = false;
  });
  input.addEventListener('keydown', () => {
    cameraGesture = false;
  });
  input.addEventListener('input', () => {
    if (!cameraGesture) {
      pushCameraHistory({ ...cam });
      cameraGesture = true;
    }
    cam[input.dataset.camera as CameraKey] = Number(input.value);
    applyCameraSettings();
  });
}
window.addEventListener('pointerup', () => {
  cameraGesture = false;
});
window.addEventListener('keyup', () => {
  cameraGesture = false;
});
cameraUndo.addEventListener('click', () => {
  const prev = cameraHistory.pop();
  if (!prev) return;
  Object.assign(cam, prev);
  cameraGesture = false;
  applyCameraSettings();
  syncCameraUndo();
});
const cameraReset = required<HTMLButtonElement>('.camera-reset');
cameraReset.addEventListener('click', () => {
  pushCameraHistory({ ...cam });
  Object.assign(cam, CAMERA_DEFAULTS);
  cameraGesture = false;
  applyCameraSettings();
});
document.addEventListener('pointerdown', (e) => {
  if (!cameraEl.classList.contains('open')) return;
  if (cameraEl.contains(e.target as Node | null)) return;
  setCameraOpen(false);
});
// Warm top-right glow layer (glow.png); shown by default, persisted separately
// from the camera values since it is a layer toggle, not a slider.
const GLOW_KEY = 'pf-glow';
const glowInput = required<HTMLInputElement>('[data-glow]');
function setGlow(on: boolean): void {
  document.body.classList.toggle('glow-off', !on);
  glowInput.checked = on;
  localStorage.setItem(GLOW_KEY, on ? '1' : '0');
}
glowInput.addEventListener('change', () => setGlow(glowInput.checked));
setGlow(localStorage.getItem(GLOW_KEY) !== '0');
applyCameraSettings();
setCameraOpen(loadOpen(CAMERA_OPEN_KEY));

// ---------------------------------------------------------------- depth controls (temporary)
// Sliders for the point shader's distance fades and dot size, in the panel to
// the left of the surfaces menu. Values persist in localStorage; the defaults
// are the constants the shader used before these controls existed.
const DEPTH_KEY = 'pf-depth';
type DepthKey = 'near0' | 'near1' | 'far0' | 'far1' | 'gain' | 'sizeMin' | 'sizeMax' | 'nearDist';
const DEPTH_KEYS: DepthKey[] = ['near0', 'near1', 'far0', 'far1', 'gain', 'sizeMin', 'sizeMax', 'nearDist'];
const DEPTH_DEFAULTS: Record<DepthKey, number> = {
  near0: 93, near1: 429, far0: 2460, far1: 4170, gain: 980,
  sizeMin: 2.5, sizeMax: 10.5, nearDist: 237,
};
const DEPTH_RANGE: Record<DepthKey, [number, number]> = {
  near0: [0, 400],
  near1: [0, 600],
  far0: [200, 5000],
  far1: [200, 5000],
  gain: [60, 1200],
  sizeMin: [0.5, 4],
  sizeMax: [2, 16],
  nearDist: [1, 300],
};
const DEPTH_STEP: Record<DepthKey, number> = {
  near0: 1, near1: 1, far0: 10, far1: 10, gain: 10,
  sizeMin: 0.1, sizeMax: 0.5, nearDist: 1,
};

function loadDepth(): Record<DepthKey, number> {
  const out = { ...DEPTH_DEFAULTS };
  try {
    const raw = JSON.parse(localStorage.getItem(DEPTH_KEY) ?? 'null') as Partial<Record<DepthKey, unknown>> | null;
    if (raw && typeof raw === 'object') {
      for (const k of DEPTH_KEYS) {
        const v = Number(raw[k]);
        if (Number.isFinite(v)) out[k] = v;
      }
    }
  } catch {
    // private mode or storage disabled: use the defaults
  }
  return out;
}

const depth = loadDepth();

function applyDepth(): void {
  for (const k of DEPTH_KEYS) {
    const [lo, hi] = DEPTH_RANGE[k];
    const step = DEPTH_STEP[k];
    const clamped = Math.min(hi, Math.max(lo, depth[k]));
    // snap to the slider step and trim float noise (0.30000000000000004).
    depth[k] = Number((Math.round(clamped / step) * step).toFixed(2));
  }
  // smoothstep is undefined when edge0 >= edge1: keep each fade pair ordered.
  if (depth.near0 >= depth.near1) depth.near1 = Math.min(DEPTH_RANGE.near1[1], depth.near0 + 1);
  if (depth.far0 >= depth.far1) depth.far1 = Math.min(DEPTH_RANGE.far1[1], depth.far0 + 1);
  // clamp() needs min < max: keep at least one step between the size bounds.
  if (depth.sizeMin > depth.sizeMax - DEPTH_STEP.sizeMax) {
    depth.sizeMin = Math.max(DEPTH_RANGE.sizeMin[0], depth.sizeMax - DEPTH_STEP.sizeMax);
  }
  material.uniforms.uNearFade.value.set(depth.near0, depth.near1);
  material.uniforms.uFarFade.value.set(depth.far0, depth.far1);
  material.uniforms.uSizeGain.value = depth.gain;
  material.uniforms.uSizeMin.value = depth.sizeMin;
  material.uniforms.uSizeMax.value = depth.sizeMax;
  material.uniforms.uSizeNear.value = depth.nearDist;
  for (const input of document.querySelectorAll<HTMLInputElement>('[data-depth]')) {
    const k = input.dataset.depth as DepthKey;
    if (input.value !== String(depth[k])) input.value = String(depth[k]);
  }
  for (const out of document.querySelectorAll<HTMLElement>('[data-depth-val]')) {
    const k = out.dataset.depthVal as DepthKey;
    out.textContent = String(depth[k]);
  }
  try {
    localStorage.setItem(DEPTH_KEY, JSON.stringify(depth));
  } catch {
    // storage disabled: changes just won't persist
  }
}

const depthEl = required<HTMLElement>('.depth');
const depthToggle = required<HTMLButtonElement>('.depth-toggle');
// Open/closed state persists like the slider values; default closed.
const DEPTH_OPEN_KEY = 'pf-depth-open';
function loadOpen(key: string): boolean {
  try {
    return localStorage.getItem(key) === 'true';
  } catch {
    return false;
  }
}
function saveOpen(key: string, open: boolean): void {
  try {
    localStorage.setItem(key, String(open));
  } catch {
    // storage disabled: state just won't persist
  }
}
function setDepthOpen(open: boolean): void {
  depthEl.classList.toggle('open', open);
  depthToggle.setAttribute('aria-expanded', String(open));
  saveOpen(DEPTH_OPEN_KEY, open);
}
depthToggle.addEventListener('click', () => setDepthOpen(!depthEl.classList.contains('open')));
// Undo stack: one snapshot per slider gesture or button press, capped at 50.
const DEPTH_HISTORY_MAX = 50;
const depthHistory: Record<DepthKey, number>[] = [];
const depthUndo = required<HTMLButtonElement>('.depth-undo');
function syncDepthUndo(): void {
  depthUndo.disabled = depthHistory.length === 0;
}
function pushDepthHistory(snapshot: Record<DepthKey, number>): void {
  depthHistory.push(snapshot);
  if (depthHistory.length > DEPTH_HISTORY_MAX) depthHistory.shift();
  syncDepthUndo();
}
// A drag fires many input events; only the first one of a gesture pushes.
let depthGesture = false;
for (const input of document.querySelectorAll<HTMLInputElement>('[data-depth]')) {
  input.addEventListener('pointerdown', () => {
    depthGesture = false;
  });
  input.addEventListener('keydown', () => {
    depthGesture = false;
  });
  input.addEventListener('input', () => {
    if (!depthGesture) {
      pushDepthHistory({ ...depth });
      depthGesture = true;
    }
    depth[input.dataset.depth as DepthKey] = Number(input.value);
    applyDepth();
  });
}
window.addEventListener('pointerup', () => {
  depthGesture = false;
});
window.addEventListener('keyup', () => {
  depthGesture = false;
});
depthUndo.addEventListener('click', () => {
  const prev = depthHistory.pop();
  if (!prev) return;
  Object.assign(depth, prev);
  depthGesture = false;
  applyDepth();
  syncDepthUndo();
});
// Randomize all five sliders across most of each slider's range; the fades
// stay ordered (each end is drawn after its start) and the caps keep the
// second value inside the range.
const depthRandomize = required<HTMLButtonElement>('.depth-randomize');
depthRandomize.addEventListener('click', () => {
  pushDepthHistory({ ...depth });
  depthGesture = false;
  const rnd = (lo: number, hi: number): number => lo + Math.random() * (hi - lo);
  depth.near0 = Math.round(rnd(0, 300));
  depth.near1 = Math.round(Math.min(DEPTH_RANGE.near1[1], depth.near0 + rnd(20, 500)));
  depth.far0 = Math.round(rnd(200, 4000) / 10) * 10;
  depth.far1 = Math.round(Math.min(DEPTH_RANGE.far1[1], depth.far0 + rnd(200, 2500)) / 10) * 10;
  depth.gain = Math.round(rnd(80, 1100) / 10) * 10;
  depth.sizeMin = Math.round(rnd(0.5, 4) * 10) / 10;
  depth.sizeMax = Math.round(rnd(2, 16) * 2) / 2;
  depth.nearDist = Math.round(rnd(1, 300));
  applyDepth();
});
document.addEventListener('pointerdown', (e) => {
  if (!depthEl.classList.contains('open')) return;
  if (depthEl.contains(e.target as Node | null)) return;
  setDepthOpen(false);
});
setDepthOpen(loadOpen(DEPTH_OPEN_KEY));
applyDepth();

// ---------------------------------------------------------------- surface menu (temporary)
const surfacesEl = required<HTMLElement>('.surfaces');
const surfacesToggle = required<HTMLButtonElement>('.surfaces-toggle');
const SURFACES_OPEN_KEY = 'pf-surfaces-open';
function setSurfacesOpen(open: boolean): void {
  surfacesEl.classList.toggle('open', open);
  surfacesToggle.setAttribute('aria-expanded', String(open));
  saveOpen(SURFACES_OPEN_KEY, open);
}
surfacesToggle.addEventListener('click', () => {
  setSurfacesOpen(!surfacesEl.classList.contains('open'));
});
for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-surface]')) {
  btn.addEventListener('click', () => setSurface(btn.dataset.surface));
}
// The menu stays open across picks; only the toggle or a click outside closes it.
document.addEventListener('pointerdown', (e) => {
  if (!surfacesEl.classList.contains('open')) return;
  if (surfacesEl.contains(e.target as Node | null)) return;
  setSurfacesOpen(false);
});
setSurfacesOpen(loadOpen(SURFACES_OPEN_KEY));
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
  get sizeScale() {
    return material.uniforms.uSizeScale.value;
  },
  get scrollProgress() {
    return scrollP;
  },
  get rush() {
    return RUSH.impulse;
  },
  get sun() {
    return material.uniforms.uSun.value;
  },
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
