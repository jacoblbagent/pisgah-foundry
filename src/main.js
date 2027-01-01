// Pisgah Foundry landing hero: a procedural lidar point cloud of Appalachian ridges,
// flown by a drone at a slow, steady cruise.

import * as THREE from 'three';
import './style.css';
import { buildTerrain, heightAt, WORLD } from './terrain.js';

const canvas = document.getElementById('scene');
const stage = document.getElementById('stage');
const teleCoords = document.getElementById('tele-coords');
const teleAlt = document.getElementById('tele-alt');
const fadeEl = document.getElementById('fade');

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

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
  startZ: 60,
  baseX: 40,
  xWander: 26,
  xWanderRate: 0.046,
  altitude: 104,
  lookAhead: [0, 70, 150, 240, 340, 450],
};

const state = {
  t: 0,
  camZ: FLIGHT.startZ,
  camX: FLIGHT.baseX,
  camY: 240,
  altReady: false,
  wrap: 0, // 0..1 fade multiplier around the loop seam
  wrapping: 0, // 0 idle, 1 fading out, 2 fading in
};

// ---------------------------------------------------------------- point cloud
let points = null;
let pointCount = 0;

if (renderer) {
  const { geometry, count } = buildTerrain();
  pointCount = count;

  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    depthTest: false,
    blending: THREE.NormalBlending,
    uniforms: {
      uTime: { value: 0 },
      uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 1.75) },
      uScanZ: { value: state.camZ - 230 },
      uColLow: { value: new THREE.Color('#2d6b57') },
      uColMid: { value: new THREE.Color('#558a68') },
      uColHigh: { value: new THREE.Color('#9cb987') },
      uColPeak: { value: new THREE.Color('#e2e8c9') },
      uColScan: { value: new THREE.Color('#f6e8ba') },
    },
    vertexShader: /* glsl */ `
      uniform float uTime;
      uniform float uPixelRatio;
      uniform float uScanZ;
      uniform vec3 uColLow;
      uniform vec3 uColMid;
      uniform vec3 uColHigh;
      uniform vec3 uColPeak;
      uniform vec3 uColScan;

      attribute float aSize;
      attribute float aElev;
      attribute float aRand;

      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        vec4 world = modelMatrix * vec4(position, 1.0);
        vec4 mv = viewMatrix * world;
        float dist = -mv.z;

        // LiDAR returns are small: a couple of pixels far out, soft discs up close.
        float size = aSize * uPixelRatio * (330.0 / max(dist, 34.0));
        gl_PointSize = clamp(size, 1.35 * uPixelRatio, 9.0 * uPixelRatio);

        // Elevation ramp: deep pine in the hollows, lichen on the crests.
        vec3 c = mix(uColLow, uColMid, smoothstep(0.02, 0.34, aElev));
        c = mix(c, uColHigh, smoothstep(0.32, 0.70, aElev));
        c = mix(c, uColPeak, smoothstep(0.68, 0.95, aElev));

        // Sweep: a soft band with a bright leading edge running ahead of the drone.
        float dz = world.z - uScanZ;
        float band = exp(-(dz * dz) / 62000.0);
        float front = exp(-(dz * dz) / 1200.0);
        float scan = clamp(band * 0.55 + front * 0.9, 0.0, 1.0);
        c = mix(c, uColScan, scan * 0.85);

        // Calm shimmer, never a flicker.
        float tw = 0.9 + 0.1 * sin(uTime * 0.55 + aRand * 6.2831);

        float farFade = 1.0 - smoothstep(1100.0, 2500.0, dist);
        float nearFade = smoothstep(8.0, 42.0, dist);
        vAlpha = farFade * nearFade * tw * (0.72 + 0.28 * aElev);
        vColor = c * (1.0 + scan * 0.7);
        vAlpha = clamp(vAlpha + scan * 0.22, 0.0, 1.0);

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

  points = new THREE.Points(geometry, material);
  points.frustumCulled = false;
  scene.add(points);
}

// ---------------------------------------------------------------- sizing
function resize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  if (renderer) {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.setSize(w, h, false);
    if (points) points.material.uniforms.uPixelRatio.value = Math.min(window.devicePixelRatio || 1, 1.75);
  }
  const aspect = w / h;
  camera.aspect = aspect;
  // Portrait screens get a wider lens so the ridges still fill the frame.
  camera.fov = aspect < 0.85 ? 70 : aspect < 1.25 ? 60 : 52;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();

// ---------------------------------------------------------------- pointer parallax
const pointer = { x: 0, y: 0, sx: 0, sy: 0 };
window.addEventListener('pointermove', (e) => {
  if (e.pointerType === 'touch') return;
  pointer.x = (e.clientX / window.innerWidth - 0.5) * 2;
  pointer.y = (e.clientY / window.innerHeight - 0.5) * 2;
});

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

  // advance along the valley, slower when the tab is throttled
  state.camZ -= FLIGHT.speed * dt;

  // loop seam: fade out, snap back to the trailhead, fade in
  const seam = WORLD.zMin + 140;
  if (state.wrapping === 0 && state.camZ < seam) state.wrapping = 1;
  if (state.wrapping === 1) {
    state.wrap = Math.min(1, state.wrap + dt / 0.55);
    if (state.wrap >= 1) {
      state.camZ = FLIGHT.startZ;
      state.altReady = false;
      state.wrapping = 2;
    }
  } else if (state.wrapping === 2) {
    state.wrap = Math.max(0, state.wrap - dt / 0.8);
    if (state.wrap <= 0) state.wrapping = 0;
  }
  fadeEl.style.opacity = state.wrap.toFixed(3);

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

  // pointer parallax, eased
  pointer.sx += (pointer.x - pointer.sx) * Math.min(1, dt * 2.2);
  pointer.sy += (pointer.y - pointer.sy) * Math.min(1, dt * 2.2);

  camera.position.set(state.camX, state.camY + bob, state.camZ);

  // Tilted right and toward the viewer: the deck leans off to the right,
  // the nose is pushed down so the surface rises up at the camera.
  const yaw = 0.19 + Math.sin(t * 0.052) * 0.05 - pointer.sx * 0.045;
  const pitch = -0.31 + Math.sin(t * 0.041 + 1.1) * 0.018 + pointer.sy * 0.022;
  const roll = 0.062 + Math.sin(t * 0.047 + 2.4) * 0.012;

  camera.rotation.set(pitch, yaw, roll);

  if (points) {
    points.material.uniforms.uTime.value = t;
    points.material.uniforms.uScanZ.value = state.camZ - 235;
  }
}

// ---------------------------------------------------------------- telemetry
let teleClock = 0;
function updateTelemetry(dt) {
  teleClock += dt;
  if (teleClock < 0.12) return;
  teleClock = 0;
  const travel = FLIGHT.startZ - state.camZ; // world units flown
  const lat = 35.6205 + travel / 111320;
  const lon = -82.7604 + state.camX / 88000;
  const alt = Math.round(state.camY + 640);
  teleCoords.textContent = `${Math.abs(lat).toFixed(4)}° n  ${Math.abs(lon).toFixed(4)}° w`;
  teleAlt.textContent = `${alt.toLocaleString('en-US')} m`;
}

// ---------------------------------------------------------------- loop
const clock = new THREE.Clock();

function frame() {
  const dt = Math.min(clock.getDelta(), 0.05);
  if (!reduceMotion) state.t += dt;
  applyCamera(dt);
  updateTelemetry(dt);
  if (renderer) renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

// first frame placed at a good altitude before the loop starts
{
  const pose = flightPose(0, state.camZ);
  state.camX = pose.x;
  state.camY = pose.ground + FLIGHT.altitude;
  state.altReady = true;
}

document.body.classList.add('ready');
requestAnimationFrame(frame);

// ---------------------------------------------------------------- placeholders
for (const el of document.querySelectorAll('[data-placeholder]')) {
  el.addEventListener('click', (e) => e.preventDefault());
}

// ---------------------------------------------------------------- debug hooks
window.__pf = {
  state,
  camera,
  renderer,
  get points() {
    return points;
  },
  counts() {
    return {
      points: pointCount,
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
